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

const GPU_QUANT_FS =
    \\#version 300 es
    \\precision highp float;
    \\precision highp int;
    \\uniform highp sampler2D uSrc;
    \\uniform int uSrcH;
    \\uniform int uFlipY;
    \\out vec4 o;
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    int sy = (uFlipY != 0) ? (uSrcH - 1 - p.y) : p.y;
    \\    vec4 c = texelFetch(uSrc, ivec2(p.x >> 1, sy), 0);
    \\    c = vec4(c.r > 0.0 ? c.r : 0.0, c.g > 0.0 ? c.g : 0.0, c.b > 0.0 ? c.b : 0.0, c.a > 0.0 ? c.a : 0.0);
    \\    c = min(c, vec4(1.0));
    \\    uvec4 q = uvec4(floor(c * 65535.0 + 0.5));
    \\    uvec2 v = (p.x & 1) == 0 ? q.rg : q.ba;
    \\    o = vec4(float(v.x & 255u), float(v.x >> 8), float(v.y & 255u), float(v.y >> 8)) / 255.0;
    \\}
;

const GPU_P010_FS =
    \\#version 300 es
    \\precision highp float;
    \\precision highp int;
    \\uniform highp sampler2D uSrc;
    \\uniform int uSrcH;
    \\uniform int uFlipY;
    \\out vec4 o;
    \\vec3 clampRgb(vec3 c) {
    \\    return min(vec3(c.r > 0.0 ? c.r : 0.0, c.g > 0.0 ? c.g : 0.0, c.b > 0.0 ? c.b : 0.0), vec3(1.0));
    \\}
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    int x0 = p.x * 2;
    \\    if (p.y < uSrcH) {
    \\        int sy = (uFlipY != 0) ? (uSrcH - 1 - p.y) : p.y;
    \\        vec3 c0 = clampRgb(texelFetch(uSrc, ivec2(x0, sy), 0).rgb);
    \\        vec3 c1 = clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy), 0).rgb);
    \\        const vec3 kr = vec3(0.2126, 0.7152, 0.0722);
    \\        uint y0 = uint(floor(64.0 + 876.0 * dot(c0, kr) + 0.5)) << 6;
    \\        uint y1 = uint(floor(64.0 + 876.0 * dot(c1, kr) + 0.5)) << 6;
    \\        o = vec4(float(y0 & 255u), float(y0 >> 8), float(y1 & 255u), float(y1 >> 8)) / 255.0;
    \\    } else {
    \\        int cy = p.y - uSrcH;
    \\        int sy0 = (uFlipY != 0) ? (uSrcH - 1 - cy * 2) : (cy * 2);
    \\        int sy1 = (uFlipY != 0) ? (uSrcH - 2 - cy * 2) : (cy * 2 + 1);
    \\        vec3 avg = 0.25 * (
    \\            clampRgb(texelFetch(uSrc, ivec2(x0, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0, sy1), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy1), 0).rgb)
    \\        );
    \\        uint cb = uint(floor(512.0 + 896.0 * (-0.114572106 * avg.r - 0.385427894 * avg.g + 0.5 * avg.b) + 0.5)) << 6;
    \\        uint cr = uint(floor(512.0 + 896.0 * (0.5 * avg.r - 0.454152908 * avg.g - 0.045847092 * avg.b) + 0.5)) << 6;
    \\        o = vec4(float(cb & 255u), float(cb >> 8), float(cr & 255u), float(cr >> 8)) / 255.0;
    \\    }
    \\}
;

const GPU_NV12_FS =
    \\#version 300 es
    \\precision highp float;
    \\precision highp int;
    \\uniform highp sampler2D uSrc;
    \\uniform int uSrcH;
    \\uniform int uFlipY;
    \\out vec4 o;
    \\vec3 clampRgb(vec3 c) {
    \\    return min(vec3(c.r > 0.0 ? c.r : 0.0, c.g > 0.0 ? c.g : 0.0, c.b > 0.0 ? c.b : 0.0), vec3(1.0));
    \\}
    \\void main() {
    \\    ivec2 p = ivec2(gl_FragCoord.xy);
    \\    int x0 = p.x * 4;
    \\    if (p.y < uSrcH) {
    \\        int sy = (uFlipY != 0) ? (uSrcH - 1 - p.y) : p.y;
    \\        const vec3 kr = vec3(0.2126, 0.7152, 0.0722);
    \\        float y0 = floor(16.0 + 219.0 * dot(clampRgb(texelFetch(uSrc, ivec2(x0 + 0, sy), 0).rgb), kr) + 0.5);
    \\        float y1 = floor(16.0 + 219.0 * dot(clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy), 0).rgb), kr) + 0.5);
    \\        float y2 = floor(16.0 + 219.0 * dot(clampRgb(texelFetch(uSrc, ivec2(x0 + 2, sy), 0).rgb), kr) + 0.5);
    \\        float y3 = floor(16.0 + 219.0 * dot(clampRgb(texelFetch(uSrc, ivec2(x0 + 3, sy), 0).rgb), kr) + 0.5);
    \\        o = vec4(y0, y1, y2, y3) / 255.0;
    \\    } else {
    \\        int cy = p.y - uSrcH;
    \\        int sy0 = (uFlipY != 0) ? (uSrcH - 1 - cy * 2) : (cy * 2);
    \\        int sy1 = (uFlipY != 0) ? (uSrcH - 2 - cy * 2) : (cy * 2 + 1);
    \\        vec3 a0 = 0.25 * (
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 0, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 0, sy1), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 1, sy1), 0).rgb)
    \\        );
    \\        vec3 a1 = 0.25 * (
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 2, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 3, sy0), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 2, sy1), 0).rgb) +
    \\            clampRgb(texelFetch(uSrc, ivec2(x0 + 3, sy1), 0).rgb)
    \\        );
    \\        float cb0 = floor(128.0 + 224.0 * (-0.114572106 * a0.r - 0.385427894 * a0.g + 0.5 * a0.b) + 0.5);
    \\        float cr0 = floor(128.0 + 224.0 * (0.5 * a0.r - 0.454152908 * a0.g - 0.045847092 * a0.b) + 0.5);
    \\        float cb1 = floor(128.0 + 224.0 * (-0.114572106 * a1.r - 0.385427894 * a1.g + 0.5 * a1.b) + 0.5);
    \\        float cr1 = floor(128.0 + 224.0 * (0.5 * a1.r - 0.454152908 * a1.g - 0.045847092 * a1.b) + 0.5);
    \\        o = vec4(cb0, cr0, cb1, cr1) / 255.0;
    \\    }
    \\}
;

const GpuPackState = struct {
    prog: gl.GLuint = 0,
    vao: gl.GLuint = 0,
    pack_tex: gl.GLuint = 0,
    pack_fbo: gl.GLuint = 0,
    loc_src_h: gl.GLint = -1,
    loc_flip_y: gl.GLint = -1,
    verified: bool = false,
    attempted: bool = false,

    fn deinit(self: *GpuPackState) void {
        if (self.pack_fbo != 0) gl.glDeleteFramebuffers(1, &self.pack_fbo);
        if (self.pack_tex != 0) gl.glDeleteTextures(1, &self.pack_tex);
        if (self.vao != 0) gl.glDeleteVertexArrays(1, &self.vao);
        if (self.prog != 0) gl.glDeleteProgram(self.prog);
        self.* = .{};
    }
};

pub const ReadbackRing = struct {
    const SLOTS: usize = 2;

    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    format: PixelFormat,
    pbos: [SLOTS]gl.GLuint = .{0} ** SLOTS,
    slot_bytes: usize,
    pending: [SLOTS]bool = .{false} ** SLOTS,
    pending_gpu_packed: [SLOTS]bool = .{false} ** SLOTS,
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
        pack_align: gl.GLint = 4,
        unpack_align: gl.GLint = 4,
        blend: bool = false,
        scissor: bool = false,
        dither: bool = false,

        fn save() SavedGlState {
            var s = SavedGlState{};
            gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING, &s.draw_fbo);
            gl.glGetIntegerv(gl.GL_READ_FRAMEBUFFER_BINDING, &s.read_fbo);
            gl.glGetIntegerv(gl.GL_VIEWPORT, &s.viewport);
            gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM, &s.program);
            gl.glGetIntegerv(gl.GL_VERTEX_ARRAY_BINDING, &s.vao);
            gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE, &s.active_tex);
            gl.glActiveTexture(gl.GL_TEXTURE0);
            gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D, &s.tex0);
            gl.glGetIntegerv(gl.GL_PACK_ALIGNMENT, &s.pack_align);
            gl.glGetIntegerv(gl.GL_UNPACK_ALIGNMENT, &s.unpack_align);
            s.blend = gl.glIsEnabled(gl.GL_BLEND) == gl.GL_TRUE;
            s.scissor = gl.glIsEnabled(gl.GL_SCISSOR_TEST) == gl.GL_TRUE;
            s.dither = gl.glIsEnabled(gl.GL_DITHER) == gl.GL_TRUE;
            return s;
        }

        fn restore(self: SavedGlState) void {
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, @bitCast(self.draw_fbo));
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, @bitCast(self.read_fbo));
            gl.glViewport(self.viewport[0], self.viewport[1], self.viewport[2], self.viewport[3]);
            gl.glUseProgram(@bitCast(self.program));
            gl.glBindVertexArray(@bitCast(self.vao));
            gl.glActiveTexture(gl.GL_TEXTURE0);
            gl.glBindTexture(gl.GL_TEXTURE_2D, @bitCast(self.tex0));
            gl.glActiveTexture(@bitCast(self.active_tex));
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, self.pack_align);
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, self.unpack_align);
            if (self.blend) gl.glEnable(gl.GL_BLEND) else gl.glDisable(gl.GL_BLEND);
            if (self.scissor) gl.glEnable(gl.GL_SCISSOR_TEST) else gl.glDisable(gl.GL_SCISSOR_TEST);
            if (self.dither) gl.glEnable(gl.GL_DITHER) else gl.glDisable(gl.GL_DITHER);
        }
    };

    pub const MAX_DIM: i32 = 16384;
    pub const MAX_SLOT_BYTES: usize = 512 * 1024 * 1024;

    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32, format: PixelFormat) !ReadbackRing {
        if (width <= 0 or height <= 0 or width > MAX_DIM or height > MAX_DIM) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const slot_bytes: usize = switch (format) {
            .rgba8 => blk: {
                const px = std.math.mul(usize, uw, uh) catch return error.InvalidSize;
                break :blk std.math.mul(usize, px, 4) catch return error.InvalidSize;
            },
            .rgba16_from_half_float => blk: {
                if (uw > @as(usize, @intCast(std.math.maxInt(i32))) / 2) return error.InvalidSize;
                const px = std.math.mul(usize, uw, uh) catch return error.InvalidSize;
                break :blk std.math.mul(usize, px, 8) catch return error.InvalidSize;
            },
            .p010 => blk: {
                if ((uw & 1) != 0 or (uh & 1) != 0) return error.InvalidSize;
                const rows = std.math.add(usize, uh, uh / 2) catch return error.InvalidSize;
                if (rows > @as(usize, @intCast(std.math.maxInt(i32)))) return error.InvalidSize;
                const px = std.math.mul(usize, uw, rows) catch return error.InvalidSize;
                break :blk std.math.mul(usize, px, 2) catch return error.InvalidSize;
            },
            .nv12 => blk: {
                if ((uw & 3) != 0 or (uh & 1) != 0) return error.InvalidSize;
                const rows = std.math.add(usize, uh, uh / 2) catch return error.InvalidSize;
                if (rows > @as(usize, @intCast(std.math.maxInt(i32)))) return error.InvalidSize;
                break :blk std.math.mul(usize, uw, rows) catch return error.InvalidSize;
            },
        };
        if (slot_bytes == 0 or slot_bytes > MAX_SLOT_BYTES or slot_bytes > @as(usize, @intCast(std.math.maxInt(gl.GLsizeiptr)))) {
            return error.InvalidSize;
        }
        const flipped_buf = try allocator.alignedAlloc(u8, 16, slot_bytes);
        errdefer allocator.free(flipped_buf);

        var pbos = [_]gl.GLuint{0} ** SLOTS;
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

    fn packDims(self: *const ReadbackRing) struct { w: i32, h: i32 } {
        return switch (self.format) {
            .rgba16_from_half_float => .{ .w = @intCast(self.width * 2), .h = @intCast(self.height) },
            .p010 => .{ .w = @intCast(self.width / 2), .h = @intCast(self.height + self.height / 2) },
            .nv12 => .{ .w = @intCast(self.width / 4), .h = @intCast(self.height + self.height / 2) },
            .rgba8 => .{ .w = @intCast(self.width), .h = @intCast(self.height) },
        };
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

        const prog = gl.glCreateProgram();
        gl.glAttachShader(prog, vs);
        gl.glAttachShader(prog, fs);
        gl.glLinkProgram(prog);
        var ok: gl.GLint = 0;
        gl.glGetProgramiv(prog, gl.GL_LINK_STATUS, &ok);
        if (ok == 0) {
            gl.glDeleteProgram(prog);
            return false;
        }
        var vao: gl.GLuint = 0;
        gl.glGenVertexArrays(1, &vao);

        gl.glUseProgram(prog);
        gl.glUniform1i(gl.glGetUniformLocation(prog, "uSrc"), 0);
        const loc_src_h = gl.glGetUniformLocation(prog, "uSrcH");
        const loc_flip_y = gl.glGetUniformLocation(prog, "uFlipY");

        const passed = switch (self.format) {
            .rgba16_from_half_float => selfTestGpuQuant(self.allocator, prog, vao, loc_src_h, loc_flip_y),
            .p010 => selfTestGpuYuv(self.allocator, prog, vao, loc_src_h, loc_flip_y, true),
            .nv12 => selfTestGpuYuv(self.allocator, prog, vao, loc_src_h, loc_flip_y, false),
            .rgba8 => false,
        };
        if (!passed) {
            gl.glDeleteVertexArrays(1, &vao);
            gl.glDeleteProgram(prog);
            return false;
        }

        var pack_tex: gl.GLuint = 0;
        var pack_fbo: gl.GLuint = 0;
        gl.glGenTextures(1, &pack_tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, pack_tex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, dims.w, dims.h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);
        gl.glGenFramebuffers(1, &pack_fbo);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, pack_fbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, pack_tex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) {
            gl.glDeleteFramebuffers(1, &pack_fbo);
            gl.glDeleteTextures(1, &pack_tex);
            gl.glDeleteVertexArrays(1, &vao);
            gl.glDeleteProgram(prog);
            return false;
        }

        self.gpu_pack = .{
            .prog = prog,
            .vao = vao,
            .pack_tex = pack_tex,
            .pack_fbo = pack_fbo,
            .loc_src_h = loc_src_h,
            .loc_flip_y = loc_flip_y,
            .verified = true,
            .attempted = true,
        };
        return true;
    }

    fn selfTestGpuQuant(
        allocator: std.mem.Allocator,
        prog: gl.GLuint,
        vao: gl.GLuint,
        loc_src_h: gl.GLint,
        loc_flip_y: gl.GLint,
    ) bool {
        half_to_u16_once.call();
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

        var stex: gl.GLuint = 0;
        var dtex: gl.GLuint = 0;
        var dfbo: gl.GLuint = 0;
        gl.glGenTextures(1, &stex);
        defer gl.glDeleteTextures(1, &stex);
        gl.glGenTextures(1, &dtex);
        defer gl.glDeleteTextures(1, &dtex);
        gl.glGenFramebuffers(1, &dfbo);
        defer gl.glDeleteFramebuffers(1, &dfbo);

        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindTexture(gl.GL_TEXTURE_2D, stex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, @intCast(gl_mod.GL_RGBA16F), 256, 256, 0, gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, src_px.ptr);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);

        gl.glBindTexture(gl.GL_TEXTURE_2D, dtex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, 512, 256, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, dfbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, dtex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) return false;

        gl.glViewport(0, 0, 512, 256);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(prog);
        gl.glBindVertexArray(vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, stex);
        gl.glUniform1i(loc_src_h, 256);
        gl.glUniform1i(loc_flip_y, 1);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        gl.glReadPixels(0, 0, 512, 256, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, out_px.ptr);

        for (0..256) |y| {
            const sy = 255 - y;
            for (0..256) |x| {
                for (0..4) |ch| {
                    const sbits = src_px[(sy * 256 + x) * 4 + ch];
                    const got = out_px[(y * 256 + x) * 4 + ch];
                    if (got != half_to_u16_lut[sbits]) return false;
                }
            }
        }
        return true;
    }

    fn selfTestGpuYuv(
        allocator: std.mem.Allocator,
        prog: gl.GLuint,
        vao: gl.GLuint,
        loc_src_h: gl.GLint,
        loc_flip_y: gl.GLint,
        is_p010: bool,
    ) bool {
        const w: usize = 64;
        const h: usize = 64;
        const pack_w: i32 = if (is_p010) @intCast(w / 2) else @intCast(w / 4);
        const pack_h: i32 = @intCast(h + h / 2);
        const out_bytes_len: usize = @as(usize, @intCast(pack_w)) * @as(usize, @intCast(pack_h)) * 4;

        const src_f16 = allocator.alloc(f16, w * h * 4) catch return false;
        defer allocator.free(src_f16);
        const out_bytes = allocator.alloc(u8, out_bytes_len) catch return false;
        defer allocator.free(out_bytes);

        for (0..h) |y| {
            for (0..w) |x| {
                const idx = (y * w + x) * 4;
                // Cover full RGB cube + out-of-range clamp edges
                const rf: f32 = @as(f32, @floatFromInt(x)) / 63.0;
                const gf: f32 = @as(f32, @floatFromInt(y)) / 63.0;
                const bf: f32 = @as(f32, @floatFromInt((x * 3 + y * 5) & 63)) / 63.0;
                src_f16[idx + 0] = @floatCast(rf);
                src_f16[idx + 1] = @floatCast(gf);
                src_f16[idx + 2] = @floatCast(bf);
                src_f16[idx + 3] = 1.0;
            }
        }

        var stex: gl.GLuint = 0;
        var dtex: gl.GLuint = 0;
        var dfbo: gl.GLuint = 0;
        gl.glGenTextures(1, &stex);
        defer gl.glDeleteTextures(1, &stex);
        gl.glGenTextures(1, &dtex);
        defer gl.glDeleteTextures(1, &dtex);
        gl.glGenFramebuffers(1, &dfbo);
        defer gl.glDeleteFramebuffers(1, &dfbo);

        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindTexture(gl.GL_TEXTURE_2D, stex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, @intCast(gl_mod.GL_RGBA16F), @intCast(w), @intCast(h), 0, gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, src_f16.ptr);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);

        gl.glBindTexture(gl.GL_TEXTURE_2D, dtex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, pack_w, pack_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST);

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, dfbo);
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, dtex, 0);
        if (gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE) return false;

        gl.glViewport(0, 0, pack_w, pack_h);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(prog);
        gl.glBindVertexArray(vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, stex);
        gl.glUniform1i(loc_src_h, @intCast(h));
        gl.glUniform1i(loc_flip_y, 1);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        gl.glReadPixels(0, 0, pack_w, pack_h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, out_bytes.ptr);

        // Verify Y plane
        for (0..h) |y| {
            const sy = h - 1 - y;
            for (0..w) |x| {
                const idx = (sy * w + x) * 4;
                const r: f32 = @floatCast(src_f16[idx + 0]);
                const g: f32 = @floatCast(src_f16[idx + 1]);
                const b: f32 = @floatCast(src_f16[idx + 2]);
                const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                if (is_p010) {
                    const off = (y * w + x) * 2;
                    const raw = std.mem.readInt(u16, out_bytes[off..][0..2], .little);
                    if ((raw & 0x3F) != 0) return false;
                    const got: i32 = @intCast(raw >> 6);
                    const exp: i32 = @intFromFloat(@floor(64.0 + 876.0 * luma + 0.5));
                    if (@abs(got - exp) > 1) return false;
                } else {
                    const got: i32 = out_bytes[y * w + x];
                    const exp: i32 = @intFromFloat(@floor(16.0 + 219.0 * luma + 0.5));
                    if (@abs(got - exp) > 1) return false;
                }
            }
        }

        // Verify interleaved UV plane
        const uv_base = if (is_p010) w * h * 2 else w * h;
        for (0..h / 2) |cy| {
            const sy0 = h - 1 - cy * 2;
            const sy1 = h - 2 - cy * 2;
            for (0..w / 2) |cx| {
                const x0 = cx * 2;
                var ar: f32 = 0;
                var ag: f32 = 0;
                var ab: f32 = 0;
                for ([_]usize{ sy0, sy1 }) |sy| {
                    for ([_]usize{ x0, x0 + 1 }) |sx| {
                        const idx = (sy * w + sx) * 4;
                        ar += @floatCast(src_f16[idx + 0]);
                        ag += @floatCast(src_f16[idx + 1]);
                        ab += @floatCast(src_f16[idx + 2]);
                    }
                }
                ar *= 0.25;
                ag *= 0.25;
                ab *= 0.25;
                const cb_n = -0.114572106 * ar - 0.385427894 * ag + 0.5 * ab;
                const cr_n = 0.5 * ar - 0.454152908 * ag - 0.045847092 * ab;
                if (is_p010) {
                    const off = uv_base + (cy * (w / 2) + cx) * 4;
                    const raw_cb = std.mem.readInt(u16, out_bytes[off..][0..2], .little);
                    const raw_cr = std.mem.readInt(u16, out_bytes[off + 2 ..][0..2], .little);
                    if ((raw_cb & 0x3F) != 0 or (raw_cr & 0x3F) != 0) return false;
                    const exp_cb: i32 = @intFromFloat(@floor(512.0 + 896.0 * cb_n + 0.5));
                    const exp_cr: i32 = @intFromFloat(@floor(512.0 + 896.0 * cr_n + 0.5));
                    if (@abs(@as(i32, @intCast(raw_cb >> 6)) - exp_cb) > 1) return false;
                    if (@abs(@as(i32, @intCast(raw_cr >> 6)) - exp_cr) > 1) return false;
                } else {
                    const off = uv_base + (cy * (w / 2) + cx) * 2;
                    const exp_cb: i32 = @intFromFloat(@floor(128.0 + 224.0 * cb_n + 0.5));
                    const exp_cr: i32 = @intFromFloat(@floor(128.0 + 224.0 * cr_n + 0.5));
                    if (@abs(@as(i32, out_bytes[off]) - exp_cb) > 1) return false;
                    if (@abs(@as(i32, out_bytes[off + 1]) - exp_cr) > 1) return false;
                }
            }
        }
        return true;
    }

    /// Enqueues an async `glReadPixels` from `fbo` into the current PBO slot and returns
    /// the previously queued slot's top-row-first pixels if ready (pipelined 1-frame latency).
    pub fn pushAndPop(self: *ReadbackRing, fbo: gl.GLuint) !?[]const u8 {
        if (self.active_map != null) return error.FrameStillMapped;
        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        defer gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);

        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        switch (self.format) {
            .rgba8 => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null),
            .rgba16_from_half_float => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, null),
            .p010, .nv12 => return error.RequiresTexturePush,
        }
        self.pending[cur] = true;
        self.pending_gpu_packed[cur] = false;
        self.write_idx = prev;

        var ready: ?[]const u8 = null;
        if (self.pending[prev]) {
            ready = try self.mapAndFlip(prev);
            self.pending[prev] = false;
        }
        return ready;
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

        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        const saved = SavedGlState.save();
        defer {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            saved.restore();
        }

        const dims = self.packDims();
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gpu_pack.pack_fbo);
        gl.glViewport(0, 0, dims.w, dims.h);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(self.gpu_pack.prog);
        gl.glBindVertexArray(self.gpu_pack.vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, src_tex);
        gl.glUniform1i(self.gpu_pack.loc_src_h, @intCast(self.height));
        gl.glUniform1i(self.gpu_pack.loc_flip_y, if (self.flip_y) 1 else 0);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        gl.glReadPixels(0, 0, dims.w, dims.h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

        self.pending[cur] = true;
        self.pending_gpu_packed[cur] = true;
        self.write_idx = prev;

        var ready: ?[]const u8 = null;
        if (self.pending[prev]) {
            ready = try self.mapAndFlip(prev);
            self.pending[prev] = false;
        }
        return ready;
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

        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        if (self.pending[prev] and !self.pending_gpu_packed[prev]) return error.MixedReadbackFormat;

        const saved = SavedGlState.save();
        defer {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            saved.restore();
        }

        const dims = self.packDims();
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gpu_pack.pack_fbo);
        gl.glViewport(0, 0, dims.w, dims.h);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(self.gpu_pack.prog);
        gl.glBindVertexArray(self.gpu_pack.vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, src_tex);
        gl.glUniform1i(self.gpu_pack.loc_src_h, @intCast(self.height));
        gl.glUniform1i(self.gpu_pack.loc_flip_y, if (self.flip_y) 1 else 0);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        gl.glReadPixels(0, 0, dims.w, dims.h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

        self.pending[cur] = true;
        self.pending_gpu_packed[cur] = true;
        self.write_idx = prev;

        if (!self.pending[prev]) {
            return null;
        }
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
        const prev = (self.write_idx + 1) % SLOTS;
        if (!self.pending[prev]) return null;
        defer {
            self.pending[prev] = false;
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        }
        return try self.mapAndFlip(prev);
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
                    @memcpy(self.flipped_buf, src[0..self.slot_bytes]);
                } else {
                    const row_bytes = self.width * 4;
                    for (0..self.height) |y| {
                        const sy = self.height - 1 - y;
                        @memcpy(self.flipped_buf[y * row_bytes ..][0..row_bytes], src[sy * row_bytes ..][0..row_bytes]);
                    }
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

var half_to_u16_lut: [65536]u16 = undefined;
var half_to_u16_once = std.once(initHalfToU16Lut);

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
    (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .f16c));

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
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("movntdq %[val], (%[p])"
            :
            : [p] "r" (ptr),
              [val] "x" (v),
            : "memory"
        );
    } else {
        ptr[0..8].* = v;
    }
}

fn convertRowsRange(
    src_bits: [*]const u16,
    dst_u16: [*]u16,
    row_elems: usize,
    total_height: usize,
    y_start: usize,
    y_end: usize,
    flip_y: bool,
    use_nt: bool,
) void {
    const lut = &half_to_u16_lut;
    for (y_start..y_end) |y| {
        const sy = if (flip_y) total_height - 1 - y else y;
        const srow = src_bits[sy * row_elems ..][0..row_elems];
        const drow = dst_u16[y * row_elems ..][0..row_elems];
        var i: usize = 0;

        if (use_nt and comptime builtin.cpu.arch == .x86_64) {
            while (i < row_elems and (@intFromPtr(&drow[i]) & 15) != 0) : (i += 1) {
                drow[i] = lut[srow[i]];
            }
            if (comptime use_hw_f16_simd) {
                while (i + 8 <= row_elems) : (i += 8) {
                    const h: @Vector(8, f16) = @bitCast(@as(@Vector(8, u16), srow[i..][0..8].*));
                    storeNt16(drow.ptr + i, convertVec8Hw(h));
                }
            } else {
                while (i + 8 <= row_elems) : (i += 8) {
                    const v = @Vector(8, u16){
                        lut[srow[i + 0]], lut[srow[i + 1]], lut[srow[i + 2]], lut[srow[i + 3]],
                        lut[srow[i + 4]], lut[srow[i + 5]], lut[srow[i + 6]], lut[srow[i + 7]],
                    };
                    storeNt16(drow.ptr + i, v);
                }
            }
        } else if (comptime use_hw_f16_simd) {
            while (i + 8 <= row_elems) : (i += 8) {
                const h: @Vector(8, f16) = @bitCast(@as(@Vector(8, u16), srow[i..][0..8].*));
                drow[i..][0..8].* = convertVec8Hw(h);
            }
        } else {
            const n8 = row_elems & ~@as(usize, 7);
            while (i < n8) : (i += 8) {
                drow[i + 0] = lut[srow[i + 0]];
                drow[i + 1] = lut[srow[i + 1]];
                drow[i + 2] = lut[srow[i + 2]];
                drow[i + 3] = lut[srow[i + 3]];
                drow[i + 4] = lut[srow[i + 4]];
                drow[i + 5] = lut[srow[i + 5]];
                drow[i + 6] = lut[srow[i + 6]];
                drow[i + 7] = lut[srow[i + 7]];
            }
        }
        while (i < row_elems) : (i += 1) {
            drow[i] = lut[srow[i]];
        }
    }
    if (use_nt and comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: "memory");
    }
}

const ConvertJob = struct {
    src_bits: [*]const u16,
    dst_u16: [*]u16,
    row_elems: usize,
    height: usize,
    flip_y: bool,
    use_nt: bool,
    next_y: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

fn convertWorker(job: *ConvertJob) void {
    const chunk: usize = 16;
    while (true) {
        const y0 = job.next_y.fetchAdd(chunk, .monotonic);
        if (y0 >= job.height) break;
        const y1 = @min(job.height, y0 + chunk);
        convertRowsRange(job.src_bits, job.dst_u16, job.row_elems, job.height, y0, y1, job.flip_y, job.use_nt);
    }
}

const CopyJob = struct {
    src: [*]const u8,
    dst: [*]u8,
    total: usize,
    next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

fn copyWorker(job: *CopyJob) void {
    const chunk: usize = 256 * 1024;
    while (true) {
        const off = job.next.fetchAdd(chunk, .monotonic);
        if (off >= job.total) break;
        const len = @min(chunk, job.total - off);
        if (comptime builtin.cpu.arch == .x86_64) {
            var i: usize = 0;
            const d = job.dst + off;
            const s = job.src + off;
            while (i < len and (@intFromPtr(d + i) & 15) != 0) : (i += 1) d[i] = s[i];
            while (i + 16 <= len) : (i += 16) {
                const v: @Vector(8, u16) = @bitCast(@as([16]u8, s[i..][0..16].*));
                storeNt16(@ptrCast(@alignCast(d + i)), v);
            }
            while (i < len) : (i += 1) d[i] = s[i];
            asm volatile ("sfence" ::: "memory");
        } else {
            @memcpy(job.dst[off..][0..len], job.src[off..][0..len]);
        }
    }
}

fn parallelCopyBytes(src: [*]const u8, dst: [*]u8, total: usize) void {
    if (total < 1024 * 1024) {
        @memcpy(dst[0..total], src[0..total]);
        return;
    }
    var job = CopyJob{ .src = src, .dst = dst, .total = total };
    pool.dispatch(7, &job, copyWorker);
}

/// Converts `width x height` RGBA `f16` pixels into little-endian RGBA16 (`u16`) clamped to `[0, 1]`.
pub fn convertHalfFloatToRgba16Le(
    src_f16: [*]const f16,
    dst_u16: [*]u16,
    width: usize,
    height: usize,
    flip_y: bool,
) void {
    half_to_u16_once.call();
    const src_bits: [*]const u16 = @ptrCast(src_f16);
    const row_elems = width * 4;
    const total_pixels = width * height;
    const use_nt = (builtin.cpu.arch == .x86_64) and (total_pixels >= 262_144);

    if (height >= 64 and total_pixels >= 262_144) {
        var job = ConvertJob{
            .src_bits = src_bits,
            .dst_u16 = dst_u16,
            .row_elems = row_elems,
            .height = height,
            .flip_y = flip_y,
            .use_nt = use_nt,
        };
        pool.dispatch(7, &job, convertWorker);
        return;
    }

    convertRowsRange(src_bits, dst_u16, row_elems, height, 0, height, flip_y, use_nt);
}

test "readback convertHalfFloatToRgba16Le (all 65536 f16 incl NaN + threaded NT) and parallelCopyBytes" {
    const allocator = std.testing.allocator;

    // 1. Exhaustive 65,536 raw f16 bit patterns including all 2,046 NaNs, +/-Inf, subnormals, and negatives.
    var all_in: [65536]f16 = undefined;
    var all_out: [65536]u16 = undefined;
    for (0..65536) |bits| {
        all_in[bits] = @bitCast(@as(u16, @intCast(bits)));
    }
    convertHalfFloatToRgba16Le(&all_in, &all_out, 16384, 1, false);
    for (0..65536) |bits| {
        const h = all_in[bits];
        const expected: u16 = if (std.math.isNan(h))
            0
        else blk: {
            const f: f32 = std.math.clamp(@as(f32, @floatCast(h)), 0.0, 1.0);
            break :blk std.mem.nativeToLittle(u16, @intFromFloat(@round(f * 65535.0)));
        };
        try std.testing.expectEqual(expected, all_out[bits]);
    }

    // 2. Threaded + non-temporal path (>= 262,144 pixels, height >= 64) with Y-flip.
    const w: usize = 512;
    const h: usize = 512;
    const src = try allocator.alloc(f16, w * h * 4);
    defer allocator.free(src);
    const dst = try allocator.alloc(u16, w * h * 4);
    defer allocator.free(dst);
    for (0..w * h * 4) |i| {
        src[i] = @bitCast(@as(u16, @truncate(i)));
    }
    convertHalfFloatToRgba16Le(src.ptr, dst.ptr, w, h, true);
    for ([_]usize{ 0, 1, 63, 255, 511 }) |y| {
        const sy = h - 1 - y;
        for ([_]usize{ 0, 13, 257, 511 }) |x| {
            for (0..4) |c| {
                const bits: u16 = @bitCast(src[(sy * w + x) * 4 + c]);
                try std.testing.expectEqual(all_out[bits], dst[(y * w + x) * 4 + c]);
            }
        }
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
