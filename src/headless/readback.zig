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

    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32, format: PixelFormat) !ReadbackRing {
        if (width <= 0 or height <= 0) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const bpp: usize = switch (format) {
            .rgba8 => 4,
            .rgba16_from_half_float => 8,
        };
        const slot_bytes = uw * uh * bpp;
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

    /// Initializes and self-tests the GPU `2W x H RGBA8` quantization pass against all 65,536
    /// `f16` bit patterns. Returns `true` if the live GL driver passes with 0 mismatches.
    pub fn enableGpuQuantPack(self: *ReadbackRing) bool {
        if (self.format != .rgba16_from_half_float) return false;
        if (self.gpu_pack.attempted) return self.gpu_pack.verified;
        self.gpu_pack.attempted = true;

        const saved = SavedGlState.save();
        defer saved.restore();

        var max_tex: gl.GLint = 0;
        gl.glGetIntegerv(gl.GL_MAX_TEXTURE_SIZE, &max_tex);
        const pack_w: i32 = @intCast(self.width * 2);
        const pack_h: i32 = @intCast(self.height);
        if (pack_w > max_tex or pack_h > max_tex) return false;

        const is_es = gl_mod.GlCaps.probe().is_gles;
        const vs = shaders.compileShader(self.allocator, gl.GL_VERTEX_SHADER, GPU_QUANT_VS, is_es) catch return false;
        defer gl.glDeleteShader(vs);
        const fs = shaders.compileShader(self.allocator, gl.GL_FRAGMENT_SHADER, GPU_QUANT_FS, is_es) catch return false;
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

        // Exhaustive EXACT_65536 self-test on live GL driver (256x256 RGBA16F -> 512x256 RGBA8)
        if (!selfTestGpuQuant(self.allocator, prog, vao, loc_src_h, loc_flip_y)) {
            gl.glDeleteVertexArrays(1, &vao);
            gl.glDeleteProgram(prog);
            return false;
        }

        var pack_tex: gl.GLuint = 0;
        var pack_fbo: gl.GLuint = 0;
        gl.glGenTextures(1, &pack_tex);
        gl.glBindTexture(gl.GL_TEXTURE_2D, pack_tex);
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, pack_w, pack_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);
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

    /// Zero-CPU-conversion `rgba16_from_half_float` path: runs the verified GPU quantization+flip
    /// shader on `src_tex` (`GL_RGBA16F`) into the `2W x H GL_RGBA8` pack target and enqueues a
    /// universal `GL_UNSIGNED_BYTE` PBO readback. Falls back to `pushAndPop(fallback_fbo)` if the
    /// live driver did not pass the `EXACT_65536` self-test.
    pub fn pushTextureAndPop(self: *ReadbackRing, src_tex: gl.GLuint, fallback_fbo: gl.GLuint) !?[]const u8 {
        if (self.active_map != null) return error.FrameStillMapped;
        if (self.format != .rgba16_from_half_float or !self.enableGpuQuantPack()) {
            return self.pushAndPop(fallback_fbo);
        }

        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        const saved = SavedGlState.save();
        defer {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            saved.restore();
        }

        const pack_w: i32 = @intCast(self.width * 2);
        const pack_h: i32 = @intCast(self.height);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gpu_pack.pack_fbo);
        gl.glViewport(0, 0, pack_w, pack_h);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(self.gpu_pack.prog);
        gl.glBindVertexArray(self.gpu_pack.vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, src_tex);
        gl.glUniform1i(self.gpu_pack.loc_src_h, pack_h);
        gl.glUniform1i(self.gpu_pack.loc_flip_y, if (self.flip_y) 1 else 0);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        gl.glReadPixels(0, 0, pack_w, pack_h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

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

    /// Zero-copy GPU-quantized PBO lease: returns a directly mapped `rgba64le` top-down slice
    /// without copying into `flipped_buf` (ideal for `ffmpeg` stdin piping). Caller MUST call
    /// `frame.release()` before the next push. Returns `null` if GPU quant is unavailable or priming.
    pub fn pushTextureAndMap(self: *ReadbackRing, src_tex: gl.GLuint) !?MappedFrame {
        if (self.active_map != null) return error.FrameStillMapped;
        if (self.format != .rgba16_from_half_float or !self.enableGpuQuantPack()) return null;

        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;
        if (self.pending[prev] and !self.pending_gpu_packed[prev]) return error.MixedReadbackFormat;

        const saved = SavedGlState.save();
        defer {
            gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
            saved.restore();
        }

        const pack_w: i32 = @intCast(self.width * 2);
        const pack_h: i32 = @intCast(self.height);
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.gpu_pack.pack_fbo);
        gl.glViewport(0, 0, pack_w, pack_h);
        gl.glDisable(gl.GL_BLEND);
        gl.glDisable(gl.GL_SCISSOR_TEST);
        gl.glDisable(gl.GL_DITHER);
        gl.glUseProgram(self.gpu_pack.prog);
        gl.glBindVertexArray(self.gpu_pack.vao);
        gl.glActiveTexture(gl.GL_TEXTURE0);
        gl.glBindTexture(gl.GL_TEXTURE_2D, src_tex);
        gl.glUniform1i(self.gpu_pack.loc_src_h, pack_h);
        gl.glUniform1i(self.gpu_pack.loc_flip_y, if (self.flip_y) 1 else 0);
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3);

        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        gl.glReadPixels(0, 0, pack_w, pack_h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null);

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
