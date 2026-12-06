//! Non-stalling async PBO `ReadbackRing` for raw RGBA8 (`h264`) and RGBA16 (`prores_ks 4444` alpha)
//! frame streaming straight into `ffmpeg` stdin at 4K 60fps.
const std = @import("std");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;

pub const PixelFormat = enum {
    /// 4 bytes/pixel (`rgba` for ffmpeg h264/yuv420p).
    rgba8,
    /// 8 bytes/pixel little-endian u16 (`rgba64le` for ffmpeg ProRes 4444 alpha),
    /// converted cleanly from `GL_RGBA` `GL_HALF_FLOAT` readback.
    rgba16_from_half_float,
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
    write_idx: usize = 0,
    flipped_buf: []u8,

    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32, format: PixelFormat) !ReadbackRing {
        if (width <= 0 or height <= 0) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const bpp: usize = switch (format) {
            .rgba8 => 4,
            .rgba16_from_half_float => 8,
        };
        const slot_bytes = uw * uh * bpp;
        const flipped_buf = try allocator.alloc(u8, slot_bytes);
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
        if (self.pbos[0] != 0) gl.glDeleteBuffers(SLOTS, &self.pbos);
        self.allocator.free(self.flipped_buf);
    }

    /// Enqueues an async `glReadPixels` from `fbo` into the current PBO slot and returns
    /// the previously queued slot's top-row-first pixels if ready (pipelined 1-frame latency).
    pub fn pushAndPop(self: *ReadbackRing, fbo: gl.GLuint) !?[]const u8 {
        const cur = self.write_idx;
        const prev = (cur + 1) % SLOTS;

        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, self.pbos[cur]);
        switch (self.format) {
            .rgba8 => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, null),
            .rgba16_from_half_float => gl.glReadPixels(0, 0, @intCast(self.width), @intCast(self.height), gl.GL_RGBA, gl_mod.GL_HALF_FLOAT, null),
        }
        self.pending[cur] = true;
        self.write_idx = prev;

        var ready: ?[]const u8 = null;
        if (self.pending[prev]) {
            ready = try self.mapAndFlip(prev);
            self.pending[prev] = false;
        }
        gl.glBindBuffer(gl_mod.GL_PIXEL_PACK_BUFFER, 0);
        return ready;
    }

    /// Drains the final in-flight PBO slot at the end of an export clip.
    pub fn flushLast(self: *ReadbackRing) !?[]const u8 {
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
        switch (self.format) {
            .rgba8 => {
                const row_bytes = self.width * 4;
                for (0..self.height) |y| {
                    const sy = self.height - 1 - y;
                    @memcpy(self.flipped_buf[y * row_bytes ..][0..row_bytes], src[sy * row_bytes ..][0..row_bytes]);
                }
            },
            .rgba16_from_half_float => {
                const src_f16: [*]const f16 = @ptrCast(@alignCast(src));
                const dst_u16: [*]u16 = @ptrCast(@alignCast(self.flipped_buf.ptr));
                convertHalfFloatToRgba16Le(src_f16, dst_u16, self.width, self.height, true);
            },
        }
        return self.flipped_buf;
    }
};

/// Converts `width x height` RGBA `f16` pixels into little-endian RGBA16 (`u16`) clamped to `[0, 1]`.
pub fn convertHalfFloatToRgba16Le(
    src_f16: [*]const f16,
    dst_u16: [*]u16,
    width: usize,
    height: usize,
    flip_y: bool,
) void {
    const row_elems = width * 4;
    for (0..height) |y| {
        const sy = if (flip_y) height - 1 - y else y;
        const srow = src_f16[sy * row_elems ..][0..row_elems];
        const drow = dst_u16[y * row_elems ..][0..row_elems];
        for (srow, drow) |hval, *out_u16| {
            const f: f32 = std.math.clamp(@as(f32, @floatCast(hval)), 0.0, 1.0);
            out_u16.* = std.mem.nativeToLittle(u16, @intFromFloat(@round(f * 65535.0)));
        }
    }
}
