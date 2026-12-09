//! Non-stalling async PBO `ReadbackRing` for raw RGBA8 (`h264`) and RGBA16 (`prores_ks 4444` alpha)
//! frame streaming straight into `ffmpeg` stdin at 4K 60fps.
//! Supports both:
//! - GPU-side `2W x H GL_RGBA8` quantization + Y-flip shader (`pushTextureAndPop`), verified by an
//!   exhaustive `EXACT_65536` self-test at init (zero CPU conversion + universal `GL_UNSIGNED_BYTE` readback).
//! - High-throughput persistent-pool CPU conversion (`convertHalfFloatToRgba16Le`) with SSE2 non-temporal
//!   streaming stores (`movntdq`) on x86_64 and hardware FP16 SIMD on ARM64/F16C.
const std = @import("std");
const builtin = @import("builtin");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;
const shaders = @import("../gfx/shaders.zig");
const pool = @import("../pool.zig");

pub const PixelFormat = enum {
    /// 4 bytes/pixel (`rgba` for ffmpeg h264/yuv420p).
    rgba8,
    /// 8 bytes/pixel little-endian u16 (`rgba64le` for ffmpeg ProRes 4444 alpha),
    /// converted cleanly from `GL_RGBA16F` / `GL_HALF_FLOAT` readback.
    rgba16_from_half_float,
    /// 10-bit 4:2:0 semi-planar BT.709 studio-range (`p010le` for ffmpeg HEVC/ProRes/NVENC/VideoToolbox,
    /// 3 bytes/pixel = -62.5% bandwidth vs `rgba64le`). Packed directly on GPU; requires even width & height.
    p010,
    /// 8-bit 4:2:0 semi-planar BT.709 studio-range (`nv12` for ffmpeg H.264/NVENC/VideoToolbox,
    /// 1.5 bytes/pixel = -81.25% bandwidth vs `rgba64le`). Packed directly on GPU; requires width % 4 == 0, even height.
    nv12,
};

const GPU_QUANT_VS =
    \\#version 300 es
    \\void main() {
    \\    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    \\    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    \\}
;

const GPU_PACK_COMMON_FS =
    \\#version 300 es
    \\precision highp float;
    \\precision highp int;
    \\uniform highp sampler2D uSrc;
    \\uniform int uSrcH;
    \\uniform int uFlipY;
    \\out vec4 o;
    \\int srcY(int y) { return (uFlipY != 0) ? (uSrcH - 1 - y) : y; }
    \\vec3 clampRgb(vec3 c) {
    \\    return min(vec3(c.r > 0.0 ? c.r : 0.0, c.g > 0.0 ? c.g : 0.0, c.b > 0.0 ? c.b : 0.0), vec3(1.0));
    \\}
    \\vec4 packU16x2(uvec2 v) { return vec4(float(v.x & 255u), float(v.x >> 8), float(v.y & 255u), float(v.y >> 8)) / 255.0; }
    \\
;

const GPU_YUV_COMMON_FS = GPU_PACK_COMMON_FS ++
    \\const vec3 KR = vec3(0.2126, 0.7152, 0.0722);
    \\const vec3 KCB = vec3(-0.114572106, -0.385427894, 0.5);
    \\const vec3 KCR = vec3(0.5, -0.454152908, -0.045847092);
    \\float lumaAt(int x, int sy) { return dot(clampRgb(texelFetch(uSrc, ivec2(x, sy), 0).rgb), KR); }
    \\vec3 avg2x2(int x0, int sy0, int sy1) {
    \\    return 0.25 * (
    \\        clampRgb(texelFetch(uSrc, ivec2(x0, sy0), 0).rgb) +
    \\        clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy0), 0).rgb) +
    \\        clampRgb(texelFetch(uSrc, ivec2(x0, sy1), 0).rgb) +
    \\        clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy1), 0).rgb)
    \\    );
    \\}
    \\vec2 chroma709(vec3 a) { return vec2(dot(a, KCB), dot(a, KCR)); }
    \\
;

const GPU_QUANT_FS = GPU_PACK_COMMON_FS ++
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    vec4 c = texelFetch(uSrc, ivec2(p.x >> 1, srcY(p.y)), 0);
    \\    c = vec4(clampRgb(c.rgb), c.a > 0.0 ? min(c.a, 1.0) : 0.0);
    \\    uvec4 q = uvec4(floor(c * 65535.0 + 0.5));
    \\    o = packU16x2((p.x & 1) == 0 ? q.rg : q.ba);
    \\}
;

const GPU_P010_FS = GPU_YUV_COMMON_FS ++
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    int x0 = p.x * 2;
    \\    if (p.y < uSrcH) {
    \\        int sy = srcY(p.y);
    \\        uint y0 = uint(floor(64.0 + 876.0 * lumaAt(x0, sy) + 0.5)) << 6;
    \\        uint y1 = uint(floor(64.0 + 876.0 * lumaAt(x0 + 1, sy) + 0.5)) << 6;
    \\        o = packU16x2(uvec2(y0, y1));
    \\    } else {
    \\        int cy = p.y - uSrcH;
    \\        vec2 uv = chroma709(avg2x2(x0, srcY(cy * 2), srcY(cy * 2 + 1)));
    \\        uint cb = uint(floor(512.0 + 896.0 * uv.x + 0.5)) << 6;
    \\        uint cr = uint(floor(512.0 + 896.0 * uv.y + 0.5)) << 6;
    \\        o = packU16x2(uvec2(cb, cr));
    \\    }
    \\}
;

const GPU_NV12_FS = GPU_YUV_COMMON_FS ++
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    int x0 = p.x * 4;
    \\    if (p.y < uSrcH) {
    \\        int sy = srcY(p.y);
    \\        o = floor(vec4(16.0) + 219.0 * vec4(lumaAt(x0, sy), lumaAt(x0 + 1, sy), lumaAt(x0 + 2, sy), lumaAt(x0 + 3, sy)) + 0.5) / 255.0;
    \\    } else {
    \\        int cy = p.y - uSrcH;
    \\        int sy0 = srcY(cy * 2);
    \\        int sy1 = srcY(cy * 2 + 1);
    \\        o = floor(vec4(128.0) + 224.0 * vec4(chroma709(avg2x2(x0, sy0, sy1)), chroma709(avg2x2(x0 + 2, sy0, sy1))) + 0.5) / 255.0;
    \\    }
    \\}
;

const GpuPackState = struct {
    const PackProgram = struct {
        prog: gl.GLuint = 0,
        vao: gl.GLuint = 0,
        loc_src_h: gl.GLint = -1,
        loc_flip_y: gl.GLint = -1,

        fn deinit(self: *PackProgram) void {
            if (self.vao != 0) gl.glDeleteVertexArrays(1, &self.vao);
            if (self.prog != 0) gl.glDeleteProgram(self.prog);
            self.* = .{};
        }

        fn draw(self: PackProgram, src_tex: gl.GLuint, src_h: i32, flip_y: bool, dst_w: i32, dst_h: i32) void {
            gl.glViewport(0, 0, dst_w, dst_h);
            gl.glDisable(gl.GL_BLEND);
            gl.glDisable(gl.GL_SCISSOR_TEST);
            gl.glDisable(gl.GL_DITHER);
            gl.glUseProgram(self.prog);
            gl.glBindVertexArray(self.vao);
            gl.glActiveTexture(gl.GL_TEXTURE0);
            gl.glBindTexture(gl.GL_TEXTURE_2D, src_tex);
            gl.glBindSampler(0, 0); // a leaked sampler could make the single-level source incomplete
            gl.glUniform1i(self.loc_src_h, src_h);
            gl.glUniform1i(self.loc_flip_y, @intFromBool(flip_y));
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);
        }
    };

    pass: PackProgram = .{},
    pack_tex: gl.GLuint = 0,
    pack_fbo: gl.GLuint = 0,
    verified: bool = false,
    attempted: bool = false,

    fn deinit(self: *GpuPackState) void {
        if (self.pack_fbo != 0) gl.glDeleteFramebuffers(1, &self.pack_fbo);
        if (self.pack_tex != 0) gl.glDeleteTextures(1, &self.pack_tex);
        self.pass.deinit();
        self.* = .{};
    }
};

pub const ReadbackRing = struct {
    const SLOTS: usize = 2;

    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    format: PixelFormat,
    pbos: [SLOTS]gl.GLuint = @splat(0),
    slot_bytes: usize,
    pending: [SLOTS]bool = @splat(false),
    pending_gpu_packed: [SLOTS]bool = @splat(false),
    active_map: ?usize = null,
    write_idx: usize = 0,
    flip_y: bool = true,
    flipped_buf: []align(16) u8,
    gpu_pack: GpuPackState = .{},

    const SavedGlState = struct {
        draw_fbo: gl.GLint = 0,
        read_fbo: gl.GLint = 0,
        viewport: [4]gl.GLint = .{ 0, 0, 0, 0 },
        program: gl.GLint = 0,
        vao: gl.GLint = 0,
        active_tex: gl.GLint = gl.GL_TEXTURE0,
        tex0: gl.GLint = 0,
        sampler0: gl.GLint = 0,
        pack_align: gl.GLint = 4,
        unpack_align: gl.GLint = 4,
        blend: bool = false,
        scissor: bool = false,
        dither: bool = false,

        const caps = .{ .{ gl.GL_BLEND, "blend" }, .{ gl.GL_SCISSOR_TEST, "scissor" }, .{ gl.GL_DITHER, "dither" } };

        fn save() SavedGlState {
            var s = SavedGlState{};
            inline for (.{
                .{ gl.GL_DRAW_FRAMEBUFFER_BINDING, "draw_fbo" }, .{ gl.GL_READ_FRAMEBUFFER_BINDING, "read_fbo" },
                .{ gl.GL_CURRENT_PROGRAM, "program" },           .{ gl.GL_VERTEX_ARRAY_BINDING, "vao" },
                .{ gl.GL_ACTIVE_TEXTURE, "active_tex" },         .{ gl.GL_PACK_ALIGNMENT, "pack_align" },
                .{ gl.GL_UNPACK_ALIGNMENT, "unpack_align" },
            }) |g| gl.glGetIntegerv(g[0], &@field(s, g[1]));
            gl.glGetIntegerv(gl.GL_VIEWPORT, &s.viewport);
            gl.glActiveTexture(gl.GL_TEXTURE0);
            gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D, &s.tex0);
            gl.glGetIntegerv(gl.GL_SAMPLER_BINDING, &s.sampler0);
            inline for (caps) |c| @field(s, c[1]) = gl.glIsEnabled(c[0]) == gl.GL_TRUE;
            return s;
        }

        fn restore(self: SavedGlState) void {
            inline for (.{ .{ gl.GL_DRAW_FRAMEBUFFER, self.draw_fbo }, .{ gl.GL_READ_FRAMEBUFFER, self.read_fbo } }) |f| gl.glBindFramebuffer(f[0], @bitCast(f[1]));
            gl.glViewport(self.viewport[0], self.viewport[1], self.viewport[2], self.viewport[3]);
            gl.glUseProgram(@bitCast(self.program));
            gl.glBindVertexArray(@bitCast(self.vao));
            gl.glActiveTexture(gl.GL_TEXTURE0);
            gl.glBindTexture(gl.GL_TEXTURE_2D, @bitCast(self.tex0));
            gl.glBindSampler(0, @bitCast(self.sampler0));
            gl.glActiveTexture(@bitCast(self.active_tex));
            inline for (.{ .{ gl.GL_PACK_ALIGNMENT, self.pack_align }, .{ gl.GL_UNPACK_ALIGNMENT, self.unpack_align } }) |p| gl.glPixelStorei(p[0], p[1]);
            inline for (caps) |c| if (@field(self, c[1])) gl.glEnable(c[0]) else gl.glDisable(c[0]);
        }
    };

    pub const MAX_DIM: i32 = 16384;
    pub const MAX_SLOT_BYTES: usize = 512 * 1024 * 1024;

    const PackDims = struct { w: i32, h: i32 };

    fn packDimsFor(format: PixelFormat, uw: usize, uh: usize) !PackDims {
        return switch (format) {
            .rgba8 => .{ .w = @intCast(uw), .h = @intCast(uh) },
            .rgba16_from_half_float => .{
                .w = std.math.cast(i32, std.math.mul(usize, uw, 2) catch return error.InvalidSize) orelse return error.InvalidSize,
                .h = @intCast(uh),
            },
            .p010, .nv12 => blk: {
                const w_mask: usize = if (format == .p010) 1 else 3;
                const w_div: usize = if (format == .p010) 2 else 4;
                if ((uw & w_mask) != 0 or (uh & 1) != 0) return error.InvalidSize;
                const h = std.math.add(usize, uh, uh / 2) catch return error.InvalidSize;
                break :blk .{ .w = @intCast(uw / w_div), .h = std.math.cast(i32, h) orelse return error.InvalidSize };
            },
        };
    }

    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32, format: PixelFormat) !ReadbackRing {
        if (width <= 0 or height <= 0 or width > MAX_DIM or height > MAX_DIM) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const dims = try packDimsFor(format, uw, uh);
        const px = std.math.mul(usize, @intCast(dims.w), @intCast(dims.h)) catch return error.InvalidSize;
        const slot_bytes = std.math.mul(usize, px, 4) catch return error.InvalidSize;
        if (slot_bytes == 0 or slot_bytes > MAX_SLOT_BYTES or slot_bytes > @as(usize, @intCast(std.math.maxInt(gl.GLsizeiptr)))) {
            return error.InvalidSize;
        }
        const flipped_buf = try allocator.alignedAlloc(u8, .@"16", slot_bytes);
        errdefer allocator.free(flipped_buf);

        var pbos: [SLOTS]gl.GLuint = @splat(0);
        gl.glGenBuffers(SLOTS, &pbos);
        for (pbos) |pbo| {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, pbo);
            gl.glBufferData(gl_mod.GL_PIXEL_PACK_BUFFER, @intCast(slot_bytes), null, gl.GL_STREAM_READ);
        }
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);

        return .{
            .allocator = allocator,
            .width = uw,
            .height = uh,
            .format = format,
            .pbos = pbos,
            .slot_bytes = slot_bytes,
            .flipped_buf = flipped_buf,
        };
    }

    pub fn deinit(self: *ReadbackRing) void {
        self.gpu_pack.deinit();
        if (self.pbos[0] != 0) gl.glDeleteBuffers(SLOTS, &self.pbos);
        self.allocator.free(self.flipped_buf);
    }

    pub fn setFlipY(self: *ReadbackRing, flip_y: bool) void {
        self.flip_y = flip_y;
    }

    fn packDims(self: *const ReadbackRing) PackDims {
        return packDimsFor(self.format, self.width, self.height) catch unreachable;
    }

    /// Initializes and self-tests the GPU packing pass (`rgba16_from_half_float` `EXACT_65536`,
    /// or `p010`/`nv12` BT.709 planar self-test). Returns `true` if the live GL driver passes.
    pub fn enableGpuQuantPack(self: *ReadbackRing) bool {
        if (self.format == .rgba8) return false;
        if (self.gpu_pack.attempted) return self.gpu_pack.verified;
        self.gpu_pack.attempted = true;

        const saved = SavedGlState.save();
        defer saved.restore();

        var max_tex: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE, &max_tex);
        const dims = self.packDims();
        if (dims.w > max_tex or dims.h > max_tex) return false;

        const fs_src: []const u8 = switch (self.format) {
            .rgba16_from_half_float => GPU_QUANT_FS,
            .p010 => GPU_P010_FS,
            .nv12 => GPU_NV12_FS,
            .rgba8 => unreachable,
        };

        const is_es = gl_mod.GlCaps.probe().is_gles;
        const vs = shaders.compileShader(self.allocator, gl.GL_VERTEX_SHADER, GPU_QUANT_VS, is_es) catch return false;
        defer gl.glDeleteShader(vs);
        const fs = shaders.compileShader(self.allocator, gl.GL_FRAGMENT_SHADER, fs_src, is_es) catch return false;
        defer gl.glDeleteShader(fs);

        var pass = GpuPackState.PackProgram{ .prog = gl.glCreateProgram() };
        var ok_init = false;
        defer if (!ok_init) pass.deinit();

        gl.glAttachShader(pass.prog, vs);
        gl.glAttachShader(pass.prog, fs);
        gl.glLinkProgram(pass.prog);
        var ok: gl.GLint = 0;
        gl.glGetProgramiv(pass.prog, gl.GL_LINK_STATUS, &ok);
        if (ok == 0) return false;

        gl.glGenVertexArrays(1, &pass.vao);
        gl.glUseProgram(pass.prog);
        gl.glUniform1i(gl.glGetUniformLocation(pass.prog, "uSrc"), 0);
        pass.loc_src_h = gl.glGetUniformLocation(pass.prog, "uSrcH");
        pass.loc_flip_y = gl.glGetUniformLocation(pass.prog, "uFlipY");

        const passed = switch (self.format) {
            .rgba16_from_half_float => selfTestGpuQuant(self.allocator, pass),
            .p010 => selfTestGpuYuv(self.allocator, pass, true),
            .nv12 => selfTestGpuYuv(self.allocator, pass, false),
            .rgba8 => false,
        };
        if (!passed) return false;
        const target = createRgba8Target(dims.w, dims.h) orelse return false;
        ok_init = true;
        self.gpu_pack = .{ .pass = pass, .pack_tex = target.tex, .pack_fbo = target.fbo, .verified = true, .attempted = true };
        return true;
    }

    fn createRgba8Target(w: i32, h: i32) ?struct { tex: gl.GLuint, fbo: gl.GLuint } {
        var tex: gl.GLuint = 0;
        var fbo: gl.GLuint = 0;
        gl.glGenTextures(1, &tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);
        gl.glGenFramebuffers(1, &fbo);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) {
            gl.glDeleteFramebuffers(1, &fbo);
            gl.glDeleteTextures(1, &tex);
            return null;
        }
        return .{ .tex = tex, .fbo = fbo };
    }

    fn runGpuSelfTest(
        pass: GpuPackState.PackProgram,
        src_w: i32,
        src_h: i32,
        src_ptr: *const anyopaque,
        dst_w: i32,
        dst_h: i32,
        out_ptr: *anyopaque,
    ) bool {
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
        gl_mod.resetPixelUnpack();

        var stex: gl.GLuint = 0;
        gl.glGenTextures(1, &stex);
        defer gl.glDeleteTextures(1, &stex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, stex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, @intCast(gl_mod.GL_RGBA16F), src_w, src_h, 0, gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, src_ptr);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);

        const target = createRgba8Target(dst_w, dst_h) orelse return false;
        defer gl.glDeleteFramebuffers(1, &target.fbo);
        defer gl.glDeleteTextures(1, &target.tex);

        pass.draw(stex, src_h, true, dst_w, dst_h);
        gl_mod.resetPixelPack();
        gl.glReadPixels(0, 0, dst_w, dst_h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, out_ptr);
        return true;
    }

    fn selfTestGpuQuant(allocator: std.mem.Allocator, pass: GpuPackState.PackProgram) bool {
        ensureHalfToU16Lut();
        const src_px = allocator.alloc(u16, 65536 * 4) catch return false;
        defer allocator.free(src_px);
        const out_px = allocator.alloc(u16, 65536 * 4) catch return false;
        defer allocator.free(out_px);

        for (0..65536) |i| {
            src_px[i * 4 + 0] = @intCast(i);
            src_px[i * 4 + 1] = @intCast(65535 - i);
            src_px[i * 4 + 2] = @intCast((i * 40503) & 0xFFFF);
            src_px[i * 4 + 3] = @intCast((i ^ 0x5555) & 0xFFFF);
        }
        if (!runGpuSelfTest(pass, 256, 256, src_px.ptr, 512, 256, out_px.ptr)) return false;
        for (0..256) |y| {
            const sy = 255 - y;
            for (0..256) |x| {
                for (0..4) |ch| {
                    if (out_px[(y * 256 + x) * 4 + ch] != half_to_u16_lut[src_px[(sy * 256 + x) * 4 + ch]]) return false;
                }
            }
        }
        return true;
    }

    fn checkYuvSample(out_bytes: []const u8, elem_idx: usize, is_p010: bool, exp_f: f32) bool {
        const exp: i32 = @intFromFloat(@floor(exp_f + 0.5));
        if (is_p010) {
            const raw = std.mem.readInt(u16, out_bytes[elem_idx * 2 ..][0..2], .little);
            if ((raw & 0x3F) != 0) return false;
            return @abs(@as(i32, @intCast(raw >> 6)) - exp) <= 1;
        }
        return @abs(@as(i32, out_bytes[elem_idx]) - exp) <= 1;
    }

    fn selfTestGpuYuv(allocator: std.mem.Allocator, pass: GpuPackState.PackProgram, is_p010: bool) bool {
        const w: usize = 64;
        const h: usize = 64;
        const dims = packDimsFor(if (is_p010) .p010 else .nv12, w, h) catch unreachable;
        const src_f16 = allocator.alloc(f16, w * h * 4) catch return false;
        defer allocator.free(src_f16);
        const out_bytes = allocator.alloc(u8, @as(usize, @intCast(dims.w)) * @as(usize, @intCast(dims.h)) * 4) catch return false;
        defer allocator.free(out_bytes);

        for (0..h) |y| {
            for (0..w) |x| {
                const idx = (y * w + x) * 4;
                src_f16[idx + 0] = @floatCast(@as(f32, @floatFromInt(x)) / 63.0);
                src_f16[idx + 1] = @floatCast(@as(f32, @floatFromInt(y)) / 63.0);
                src_f16[idx + 2] = @floatCast(@as(f32, @floatFromInt((x * 3 + y * 5) & 63)) / 63.0);
                src_f16[idx + 3] = 1.0;
            }
        }
        if (!runGpuSelfTest(pass, @intCast(w), @intCast(h), src_f16.ptr, dims.w, dims.h, out_bytes.ptr)) return false;

        const y_bias: f32 = if (is_p010) 64.0 else 16.0;
        const y_scale: f32 = if (is_p010) 876.0 else 219.0;
        const uv_bias: f32 = if (is_p010) 512.0 else 128.0;
        const uv_scale: f32 = if (is_p010) 896.0 else 224.0;

        for (0..h) |y| {
            const sy = h - 1 - y;
            for (0..w) |x| {
                const idx = (sy * w + x) * 4;
                const luma = 0.2126 * @as(f32, @floatCast(src_f16[idx])) +
                    0.7152 * @as(f32, @floatCast(src_f16[idx + 1])) +
                    0.0722 * @as(f32, @floatCast(src_f16[idx + 2]));
                if (!checkYuvSample(out_bytes, y * w + x, is_p010, y_bias + y_scale * luma)) return false;
            }
        }
        for (0..h / 2) |cy| {
            const sy0 = h - 1 - cy * 2;
            const sy1 = h - 2 - cy * 2;
            for (0..w / 2) |cx| {
                var avg: [3]f32 = .{ 0, 0, 0 };
                for ([_]usize{ sy0, sy1 }) |sy| {
                    for ([_]usize{ cx * 2, cx * 2 + 1 }) |sx| {
                        const idx = (sy * w + sx) * 4;
                        for (0..3) |c| avg[c] += @floatCast(src_f16[idx + c]);
                    }
                }
                for (&avg) |*v| v.* *= 0.25;
                const cb_n = -0.114572106 * avg[0] - 0.385427894 * avg[1] + 0.5 * avg[2];
                const cr_n = 0.5 * avg[0] - 0.454152908 * avg[1] - 0.045847092 * avg[2];
                const uv_idx = w * h + (cy * (w / 2) + cx) * 2;
                if (!checkYuvSample(out_bytes, uv_idx, is_p010, uv_bias + uv_scale * cb_n)) return false;
                if (!checkYuvSample(out_bytes, uv_idx + 1, is_p010, uv_bias + uv_scale * cr_n)) return false;
            }
        }
        return true;
    }

    fn popPending(self: *ReadbackRing, slot: usize) !?[]const u8 {
        if (!self.pending[slot]) return null;
        defer {
            self.pending[slot] = false;
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        }
        return try self.mapAndFlip(slot);
    }

    /// Enqueues an async `glReadPixels` from `fbo` into the current PBO slot and returns
    /// the previously queued slot's top-row-first pixels if ready (pipelined 1-frame latency).
    pub fn pushAndPop(self: *ReadbackRing, fbo: gl.GLuint) !?[]const u8 {
        if (self.active_map != null) return error.FrameStillMapped;
        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        defer gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);

        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
        gl_mod.resetPixelPack();
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        switch (self.format) {
            .rgba8 => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null),
            .rgba16_from_half_float => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, null),
            .p010, .nv12 => return error.RequiresTexturePush,
        }
        self.pending[cur] = true;
        self.pending_gpu_packed[cur] = false;
        self.write_idx = prev;
        return self.popPending(prev);
    }

    fn enqueueGpuPackReadback(self: *ReadbackRing, src_tex: gl.GLuint) usize {
        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        const saved = SavedGlState.save();
        defer {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            saved.restore();
        }

        const dims = self.packDims();
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gpu_pack.pack_fbo);
        self.gpu_pack.pass.draw(src_tex, @intCast(self.height), self.flip_y, dims.w, dims.h);

        gl_mod.resetPixelPack();
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        gl.glReadPixels(0, 0, dims.w, dims.h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

        self.pending[cur] = true;
        self.pending_gpu_packed[cur] = true;
        self.write_idx = prev;
        return prev;
    }

    /// Zero-CPU-conversion GPU pack path (`rgba16_from_half_float`, `p010`, or `nv12`): runs the
    /// self-tested GPU quantization/YCbCr+flip shader on `src_tex` into the compact `GL_RGBA8` pack
    /// target and enqueues a universal `GL_UNSIGNED_BYTE` PBO readback. For `rgba16_from_half_float`,
    /// falls back to `pushAndPop(fallback_fbo)` if the live driver did not pass the self-test.
    pub fn pushTextureAndPop(self: *ReadbackRing, src_tex: gl.GLuint, fallback_fbo: gl.GLuint) !?[]const u8 {
        if (self.active_map != null) return error.FrameStillMapped;
        if (self.format == .rgba8 or !self.enableGpuQuantPack()) {
            if (self.format == .p010 or self.format == .nv12) return error.GpuPackUnavailable;
            return self.pushAndPop(fallback_fbo);
        }
        return self.popPending(self.enqueueGpuPackReadback(src_tex));
    }

    pub const MappedFrame = struct {
        ring: *ReadbackRing,
        slot: usize,
        bytes: []const u8,

        pub fn release(self: MappedFrame) void {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.ring.pbos[self.slot]);
            _ = gl.glUnmapBuffer(gl_mod.GL_PIXEL_PACK_BUFFER);
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            self.ring.pending[self.slot] = false;
            if (self.ring.active_map == self.slot) self.ring.active_map = null;
        }
    };

    /// Zero-copy GPU-packed PBO lease: returns a directly mapped top-down slice (`rgba64le`,
    /// `p010le`, or `nv12`) without copying into `flipped_buf` (ideal for `ffmpeg` stdin piping).
    /// Caller MUST call `frame.release()` before the next push. Returns `null` if unavailable or priming.
    pub fn pushTextureAndMap(self: *ReadbackRing, src_tex: gl.GLuint) !?MappedFrame {
        if (self.active_map != null) return error.FrameStillMapped;
        if (self.format == .rgba8 or !self.enableGpuQuantPack()) return null;

        const next = (self.write_idx + 1) % SLOTS;
        if (self.pending[next] and !self.pending_gpu_packed[next]) return error.MixedReadbackFormat;

        const prev = self.enqueueGpuPackReadback(src_tex);
        if (!self.pending[prev]) return null;
        defer gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[prev]);
        const ptr = gl.glMapBufferRange(gl_mod.GL_PIXEL_PACK_BUFFER, 0, @intCast(self.slot_bytes), gl.GL_MAP_READ_BIT) orelse {
            return error.PboMapFailed;
        };
        self.active_map = prev;
        return MappedFrame{
            .ring = self,
            .slot = prev,
            .bytes = @as([*]const u8, @ptrCast(ptr))[0..self.slot_bytes],
        };
    }

    /// Drains the final in-flight PBO slot at the end of an export clip.
    pub fn flushLast(self: *ReadbackRing) !?[]const u8 {
        if (self.active_map != null) return error.FrameStillMapped;
        return self.popPending((self.write_idx + 1) % SLOTS);
    }

    fn mapAndFlip(self: *ReadbackRing, slot: usize) ![]const u8 {
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[slot]);
        const ptr = gl.glMapBufferRange(gl_mod.GL_PIXEL_PACK_BUFFER, 0, @intCast(self.slot_bytes), gl.GL_MAP_READ_BIT) orelse
            return error.PboMapFailed;
        defer _ = gl.glUnmapBuffer(gl_mod.GL_PIXEL_PACK_BUFFER);

        const src: [*]const u8 = @ptrCast(ptr);
        if (self.pending_gpu_packed[slot]) {
            // Already quantized to rgba64le and Y-flipped on the GPU — parallel streaming copy out of PBO.
            parallelCopyBytes(src, self.flipped_buf.ptr, self.slot_bytes);
            return self.flipped_buf;
        }

        switch (self.format) {
            .rgba8 => {
                if (!self.flip_y) {
                    parallelCopyBytes(src, self.flipped_buf.ptr, self.slot_bytes);
                } else if (self.slot_bytes >= 1024 * 1024) {
                    const FlipCtx = struct {
                        src: [*]const u8,
                        dst: [*]u8,
                        row_bytes: usize,
                        height: usize,
                        fn run(c: @This(), y0: usize, y1: usize) void {
                            flipRowsRange(c.src, c.dst, c.row_bytes, c.height, y0, y1);
                        }
                    };
                    dispatchChunks(32, self.height, FlipCtx{ .src = src, .dst = self.flipped_buf.ptr, .row_bytes = self.width * 4, .height = self.height });
                } else {
                    flipRowsRange(src, self.flipped_buf.ptr, self.width * 4, self.height, 0, self.height);
                }
            },
            .rgba16_from_half_float => {
                const src_f16: [*]const f16 = @ptrCast(@alignCast(src));
                const dst_u16: [*]u16 = @ptrCast(@alignCast(self.flipped_buf.ptr));
                convertHalfFloatToRgba16Le(src_f16, dst_u16, self.width, self.height, self.flip_y);
            },
            .p010, .nv12 => return error.RequiresTexturePush,
        }
        return self.flipped_buf;
    }
};

const LutState = enum(u32) { uninit = 0, initializing = 1, ready = 2 };
var half_to_u16_state: std.atomic.Value(LutState) = .init(.uninit);
var half_to_u16_lut: [65536]u16 = undefined;

fn ensureHalfToU16Lut() void {
    if (half_to_u16_state.load(.acquire) == .ready) return;
    ensureHalfToU16LutSlow();
}

noinline fn ensureHalfToU16LutSlow() void {
    const io = std.Io.Threaded.global_single_threaded.io();
    if (half_to_u16_state.cmpxchgStrong(.uninit, .initializing, .acq_rel, .acquire) == null) {
        initHalfToU16Lut();
        half_to_u16_state.store(.ready, .release);
        io.futexWake(LutState, &half_to_u16_state.raw, std.math.maxInt(u32));
        return;
    }
    while (half_to_u16_state.load(.acquire) != .ready) {
        io.futexWaitUncancelable(LutState, &half_to_u16_state.raw, .initializing);
    }
}

fn initHalfToU16Lut() void {
    for (0..65536) |bits| {
        const h: f16 = @bitCast(@as(u16, @intCast(bits)));
        if (std.math.isNan(h)) {
            half_to_u16_lut[bits] = 0;
        } else {
            const f: f32 = std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0);
            half_to_u16_lut[bits] = std.mem.nativeToLittle(u16, @intFromFloat(@round(f * 65535.0)));
        }
    }
}

const use_hw_f16_simd = (builtin.cpu.arch == .aarch64) or
    (builtin.cpu.arch == .x86_64 and builtin.cpu.has(.x86, .f16c));
const use_x86_nt_asm = (builtin.cpu.arch == .x86_64) and (builtin.zig_backend == .stage2_llvm);

inline fn convertVec8Hw(h: @Vector(8, f16)) @Vector(8, u16) {
    const VF = @Vector(8, f32);
    const VI = @Vector(8, i32);
    const f: VF = @floatCast(h);
    // NaN-safe clamp: @max/@min return the non-NaN operand
    const c = @min(@max(f, @as(VF, @splat(0.0))), @as(VF, @splat(1.0)));
    const x = c * @as(VF, @splat(65535.0)) + @as(VF, @splat(0.5));
    const iv: VI = @intFromFloat(x);
    return @intCast(iv);
}

inline fn storeNt16(ptr: [*]u16, v: @Vector(8, u16)) void {
    if (comptime use_x86_nt_asm) {
        asm volatile ("movntdq %[val], (%[p])"
            :
            : [p] "r" (ptr),
              [val] "x" (v),
            : .{ .memory = true });
    } else {
        ptr[0..8].* = v;
    }
}

inline fn convert8(lut: *const [65536]u16, srow: []const u16, i: usize) @Vector(8, u16) {
    if (comptime use_hw_f16_simd) {
        const h: @Vector(8, f16) = @bitCast(@as(@Vector(8, u16), srow[i..][0..8].*));
        return convertVec8Hw(h);
    }
    return .{
        lut[srow[i + 0]], lut[srow[i + 1]], lut[srow[i + 2]], lut[srow[i + 3]],
        lut[srow[i + 4]], lut[srow[i + 5]], lut[srow[i + 6]], lut[srow[i + 7]],
    };
}

inline fn convertRowsImpl(
    comptime nt: bool,
    src_bits: [*]const u16,
    dst_u16: [*]u16,
    row_elems: usize,
    total_height: usize,
    y_start: usize,
    y_end: usize,
    flip_y: bool,
) void {
    const lut = &half_to_u16_lut;
    for (y_start..y_end) |y| {
        const sy = if (flip_y) total_height - 1 - y else y;
        const srow = src_bits[sy * row_elems ..][0..row_elems];
        const drow = dst_u16[y * row_elems ..][0..row_elems];
        var i: usize = 0;

        if (comptime nt) {
            while (i < row_elems and (@intFromPtr(&drow[i]) & 15) != 0) : (i += 1) drow[i] = lut[srow[i]];
            while (i + 8 <= row_elems) : (i += 8) storeNt16(drow.ptr + i, convert8(lut, srow, i));
        } else {
            while (i + 8 <= row_elems) : (i += 8) drow[i..][0..8].* = convert8(lut, srow, i);
        }
        while (i < row_elems) : (i += 1) drow[i] = lut[srow[i]];
    }
    if (comptime nt and use_x86_nt_asm) asm volatile ("sfence" ::: .{ .memory = true });
}

fn convertRowsRange(src_bits: [*]const u16, dst_u16: [*]u16, row_elems: usize, total_height: usize, y_start: usize, y_end: usize, flip_y: bool, use_nt: bool) void {
    if (comptime use_x86_nt_asm) if (use_nt) return convertRowsImpl(true, src_bits, dst_u16, row_elems, total_height, y_start, y_end, flip_y);
    convertRowsImpl(false, src_bits, dst_u16, row_elems, total_height, y_start, y_end, flip_y);
}

fn flipRowsRange(src: [*]const u8, dst: [*]u8, row_bytes: usize, height: usize, y0: usize, y1: usize) void {
    for (y0..y1) |y| {
        const sy = height - 1 - y;
        @memcpy(dst[y * row_bytes ..][0..row_bytes], src[sy * row_bytes ..][0..row_bytes]);
    }
}

fn dispatchChunks(comptime chunk: usize, total: usize, ctx: anytype) void {
    const Job = struct {
        total: usize,
        ctx: @TypeOf(ctx),
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn worker(job: *@This()) void {
            while (true) {
                const start = job.next.fetchAdd(chunk, .monotonic);
                if (start >= job.total) break;
                job.ctx.run(start, @min(job.total, start + chunk));
            }
        }
    };
    var job = Job{ .total = total, .ctx = ctx };
    pool.dispatch(7, &job, Job.worker);
}

fn parallelCopyBytes(src: [*]const u8, dst: [*]u8, total: usize) void {
    if (total < 1024 * 1024) {
        @memcpy(dst[0..total], src[0..total]);
        return;
    }
    const CopyCtx = struct {
        src: [*]const u8,
        dst: [*]u8,
        fn run(c: @This(), off: usize, end: usize) void {
            if (comptime use_x86_nt_asm) {
                var i: usize = 0;
                const len = end - off;
                const d = c.dst + off;
                const s = c.src + off;
                while (i < len and (@intFromPtr(d + i) & 15) != 0) : (i += 1) d[i] = s[i];
                while (i + 16 <= len) : (i += 16) {
                    storeNt16(@ptrCast(@alignCast(d + i)), std.mem.bytesToValue(@Vector(8, u16), s[i..][0..16]));
                }
                while (i < len) : (i += 1) d[i] = s[i];
                asm volatile ("sfence" ::: .{ .memory = true });
            } else {
                @memcpy(c.dst[off..end], c.src[off..end]);
            }
        }
    };
    dispatchChunks(256 * 1024, total, CopyCtx{ .src = src, .dst = dst });
}

/// Converts `width x height` RGBA `f16` pixels into little-endian RGBA16 (`u16`) clamped to `[0, 1]`.
pub fn convertHalfFloatToRgba16Le(
    src_f16: [*]const f16,
    dst_u16: [*]u16,
    width: usize,
    height: usize,
    flip_y: bool,
) void {
    ensureHalfToU16Lut();
    const src_bits: [*]const u16 = @ptrCast(src_f16);
    const row_elems = width * 4;
    const total_pixels = width * height;
    const use_nt = use_x86_nt_asm and (total_pixels >= 262_144);

    if (height >= 64 and total_pixels >= 262_144) {
        const ConvertCtx = struct {
            src_bits: [*]const u16,
            dst_u16: [*]u16,
            row_elems: usize,
            height: usize,
            flip_y: bool,
            use_nt: bool,
            fn run(c: @This(), y0: usize, y1: usize) void {
                convertRowsRange(c.src_bits, c.dst_u16, c.row_elems, c.height, y0, y1, c.flip_y, c.use_nt);
            }
        };
        dispatchChunks(16, height, ConvertCtx{
            .src_bits = src_bits,
            .dst_u16 = dst_u16,
            .row_elems = row_elems,
            .height = height,
            .flip_y = flip_y,
            .use_nt = use_nt,
        });
        return;
    }

    convertRowsRange(src_bits, dst_u16, row_elems, height, 0, height, flip_y, use_nt);
}

test "readback convertHalfFloatToRgba16Le (all 65536 f16 incl NaN + threaded NT) and parallelCopyBytes" {
    const allocator = std.testing.allocator;

    // 1. Exhaustive 65,536 raw f16 bit patterns including all 2,046 NaNs, +/-Inf, subnormals, and negatives.
    var all_in: [65536]f16 = undefined;
    var all_out: [65536]u16 = undefined;
    for (&all_in, 0..) |*slot, bits| slot.* = @bitCast(@as(u16, @intCast(bits)));
    convertHalfFloatToRgba16Le(&all_in, &all_out, 16384, 1, false);
    for (0..65536) |bits| {
        const h = all_in[bits];
        const expected: u16 = if (std.math.isNan(h)) 0 else std.mem.nativeToLittle(u16, @intFromFloat(@round(std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0) * 65535.0)));
        try std.testing.expectEqual(expected, all_out[bits]);
    }

    // 2. Threaded + non-temporal path (>= 262,144 pixels, height >= 64) with Y-flip.
    const w: usize = 512;
    const h: usize = 512;
    const src = try allocator.alloc(f16, w * h * 4);
    defer allocator.free(src);
    const dst = try allocator.alloc(u16, w * h * 4);
    defer allocator.free(dst);
    for (src, 0..) |*s, i| s.* = @bitCast(@as(u16, @truncate(i)));
    convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, true);
    for ([_]usize{ 0, 1, 63, 255, 511 }) |y| {
        const sy = h - 1 - y;
        for ([_]usize{ 0, 13, 257, 511 }) |x| for (0..4) |c| {
            try std.testing.expectEqual(all_out[@as(u16, @bitCast(src[(sy * w + x) * 4 + c]))], dst[(y * w + x) * 4 + c]);
        };
    }

    // 3. parallelCopyBytes >= 1 MiB (exercises x86_64 movntdq + sfence copyWorker with unaligned head/tail).
    const copy_len: usize = 1024 * 1024 + 37;
    const raw_src = try allocator.alloc(u8, copy_len + 3);
    defer allocator.free(raw_src);
    const raw_dst = try allocator.alloc(u8, copy_len + 3);
    defer allocator.free(raw_dst);
    for (raw_src, 0..) |*b, i| b.* = @truncate(i *% 131 +% 7);
    @memset(raw_dst, 0);
    parallelCopyBytes(raw_src.ptr + 3, raw_dst.ptr + 1, copy_len);
    try std.testing.expectEqualSlices(u8, raw_src[3 .. 3 + copy_len], raw_dst[1 .. 1 + copy_len]);
}
