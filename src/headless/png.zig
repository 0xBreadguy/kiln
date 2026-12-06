//! Framebuffer RGBA readback, pixel probing, and PNG writing (via `stb_image_write`).
const std = @import("std");
const gl = @import("../gfx/gl.zig").c;

const stbiw = @cImport({
    @cInclude("stb_image_write.h");
});

/// Reads the full `width x height` RGBA8 framebuffer flipped to top-row-first order.
pub fn readFramebufferRgba(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32) ![]u8 {
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const total = uw * uh * 4;
    const raw = try allocator.alloc(u8, total);
    defer allocator.free(raw);
    const flipped = try allocator.alloc(u8, total);
    errdefer allocator.free(flipped);

    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, raw.ptr);

    const row_bytes = uw * 4;
    for (0..uh) |y| {
        const sy = uh - 1 - y;
        @memcpy(flipped[y * row_bytes ..][0..row_bytes], raw[sy * row_bytes ..][0..row_bytes]);
    }
    return flipped;
}

/// Probes a single top-left-origin pixel `(x, y)` directly from `fbo`.
pub fn probePixel(fbo: gl.GLuint, width: i32, height: i32, x: i32, y: i32) [4]u8 {
    if (x < 0 or y < 0 or x >= width or y >= height) return .{ 0, 0, 0, 0 };
    var px = [_]u8{ 0, 0, 0, 0 };
    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
    gl.glReadPixels(x, height - 1 - y, 1, 1, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, &px);
    return px;
}

pub fn writePng(allocator: std.mem.Allocator, out_path: []const u8, width: i32, height: i32, rgba_top_down: []const u8) !void {
    if (std.fs.path.dirname(out_path)) |dir| {
        if (dir.len > 0) {
            if (std.fs.path.isAbsolute(dir)) {
                var root = std.fs.openDirAbsolute("/", .{}) catch null;
                if (root) |*r| {
                    defer r.close();
                    r.makePath(std.mem.trimLeft(u8, dir, "/")) catch {};
                }
            } else {
                std.fs.cwd().makePath(dir) catch {};
            }
        }
    }
    const zpath = try allocator.dupeZ(u8, out_path);
    defer allocator.free(zpath);
    const ok = stbiw.stbi_write_png(zpath.ptr, width, height, 4, rgba_top_down.ptr, width * 4);
    if (ok == 0) return error.PngWriteFailed;
}

pub fn captureFramebufferPng(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32, out_path: []const u8) !void {
    const pixels = try readFramebufferRgba(allocator, fbo, width, height);
    defer allocator.free(pixels);
    try writePng(allocator, out_path, width, height, pixels);
}
