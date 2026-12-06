//! Framebuffer RGBA readback, pixel probing, and fast parallel pure-Zig PNG encoding
//! (vectorized Sub filter + multi-threaded RFC 1950/1951 deflate bands + combined Adler-32).
const std = @import("std");
const gl = @import("../gfx/gl.zig").c;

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

const ADLER_BASE: u64 = 65521;

fn adler32Combine(a1: u32, a2: u32, len2: usize) u32 {
    const rem: u64 = @as(u64, len2) % ADLER_BASE;
    var sum1: u64 = a1 & 0xFFFF;
    var sum2: u64 = (rem * sum1) % ADLER_BASE;
    sum1 = (sum1 + (a2 & 0xFFFF) + ADLER_BASE - 1) % ADLER_BASE;
    sum2 = (sum2 + ((a1 >> 16) & 0xFFFF) + ((a2 >> 16) & 0xFFFF) + ADLER_BASE - rem) % ADLER_BASE;
    return @intCast((sum2 << 16) | sum1);
}

fn filterSubRow(dst_filtered: []u8, src_row: []const u8) void {
    dst_filtered[0] = 1; // PNG Sub filter
    const out = dst_filtered[1..];
    const row_bytes = src_row.len;
    const first_n = @min(4, row_bytes);
    @memcpy(out[0..first_n], src_row[0..first_n]);
    if (row_bytes <= 4) return;

    var i: usize = 4;
    while (i + 16 <= row_bytes) : (i += 16) {
        const cur: @Vector(16, u8) = src_row[i..][0..16].*;
        const left: @Vector(16, u8) = src_row[i - 4 ..][0..16].*;
        out[i..][0..16].* = cur -% left;
    }
    while (i < row_bytes) : (i += 1) {
        out[i] = src_row[i] -% src_row[i - 4];
    }
}

const BandResult = struct {
    compressed: std.ArrayList(u8),
    adler: u32 = 1,
    uncompressed_len: usize = 0,
    crc: u32 = 0,
    err: ?anyerror = null,
};

fn encodeBand(
    rgba: []const u8,
    row_bytes: usize,
    y_start: usize,
    y_end: usize,
    is_first: bool,
    is_last: bool,
    res: *BandResult,
) void {
    const scratch_alloc = std.heap.c_allocator;
    res.* = .{ .compressed = std.ArrayList(u8).init(scratch_alloc) };
    encodeBandInner(scratch_alloc, rgba, row_bytes, y_start, y_end, is_first, is_last, res) catch |e| {
        res.err = e;
    };
}

fn encodeBandInner(
    allocator: std.mem.Allocator,
    rgba: []const u8,
    row_bytes: usize,
    y_start: usize,
    y_end: usize,
    is_first: bool,
    is_last: bool,
    res: *BandResult,
) !void {
    const filt_row_len = row_bytes + 1;
    const rows_in_band = y_end - y_start;
    const est_cap = @max(4096, (rows_in_band * row_bytes) / 6);
    try res.compressed.ensureTotalCapacity(est_cap);

    // Zlib header goes at the start of the very first IDAT payload.
    if (is_first) {
        try res.compressed.appendSlice(&.{ 0x78, 0x01 });
    }

    const chunk_rows: usize = 16;
    const filt_buf = try allocator.alloc(u8, filt_row_len * @min(rows_in_band, chunk_rows));
    defer allocator.free(filt_buf);

    var comp = try std.compress.flate.deflate.compressor(.raw, res.compressed.writer(), .{ .level = .fast });
    var adler = std.hash.Adler32.init();

    var y = y_start;
    while (y < y_end) {
        const batch = @min(chunk_rows, y_end - y);
        var pos: usize = 0;
        for (0..batch) |r| {
            const src_row = rgba[(y + r) * row_bytes ..][0..row_bytes];
            filterSubRow(filt_buf[pos .. pos + filt_row_len], src_row);
            pos += filt_row_len;
        }
        const slice = filt_buf[0..pos];
        adler.update(slice);
        _ = try comp.write(slice);
        res.uncompressed_len += slice.len;
        y += batch;
    }

    if (is_last) {
        try comp.finish();
    } else {
        try comp.flush();
    }

    res.adler = adler.final();
    if (!is_last) {
        var crc = std.hash.Crc32.init();
        crc.update("IDAT");
        crc.update(res.compressed.items);
        res.crc = crc.final();
    }
}

fn appendPngChunk(out: *std.ArrayList(u8), chunk_type: *const [4]u8, payload: []const u8, precomputed_crc: ?u32) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(payload.len), .big);
    try out.appendSlice(&len_be);
    try out.appendSlice(chunk_type);
    try out.appendSlice(payload);
    const crc_val = precomputed_crc orelse blk: {
        var c = std.hash.Crc32.init();
        c.update(chunk_type);
        c.update(payload);
        break :blk c.final();
    };
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc_val, .big);
    try out.appendSlice(&crc_be);
}

/// Encodes top-down RGBA8 pixels into a standard PNG byte slice using parallel deflate bands.
pub fn encodePng(allocator: std.mem.Allocator, width: i32, height: i32, rgba_top_down: []const u8) ![]u8 {
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const row_bytes = uw * 4;
    if (rgba_top_down.len < row_bytes * uh) return error.InvalidSize;

    const max_bands: usize = 16;
    const desired_bands: usize = if (uh >= 128 and uw * uh >= 131_072)
        @min(@min(std.Thread.getCpuCount() catch 1, max_bands), uh / 32)
    else
        1;
    const num_bands = @max(desired_bands, 1);

    const scratch_alloc = std.heap.c_allocator;
    var results: [max_bands]BandResult = undefined;
    for (0..num_bands) |i| results[i] = .{ .compressed = std.ArrayList(u8).init(scratch_alloc) };
    defer for (0..num_bands) |i| results[i].compressed.deinit();

    if (num_bands == 1) {
        encodeBand(rgba_top_down, row_bytes, 0, uh, true, true, &results[0]);
    } else {
        var threads: [max_bands - 1]std.Thread = undefined;
        var spawned: usize = 0;
        const rows_per = (uh + num_bands - 1) / num_bands;
        var active_bands: usize = 0;

        for (0..num_bands) |b| {
            const y0 = b * rows_per;
            if (y0 >= uh) break;
            active_bands = b + 1;
        }

        for (1..active_bands) |b| {
            const y0 = b * rows_per;
            const y1 = @min(uh, y0 + rows_per);
            threads[spawned] = std.Thread.spawn(.{}, encodeBand, .{
                rgba_top_down,
                row_bytes,
                y0,
                y1,
                false,
                b == active_bands - 1,
                &results[b],
            }) catch {
                encodeBand(rgba_top_down, row_bytes, y0, y1, false, b == active_bands - 1, &results[b]);
                continue;
            };
            spawned += 1;
        }
        encodeBand(rgba_top_down, row_bytes, 0, @min(uh, rows_per), true, active_bands == 1, &results[0]);
        for (threads[0..spawned]) |th| th.join();

        // Compact active band count into num_bands-local variable
        var combined_adler = results[0].adler;
        for (0..active_bands) |b| {
            if (results[b].err) |e| return e;
            if (b > 0) combined_adler = adler32Combine(combined_adler, results[b].adler, results[b].uncompressed_len);
        }

        var adler_be: [4]u8 = undefined;
        std.mem.writeInt(u32, &adler_be, combined_adler, .big);
        try results[active_bands - 1].compressed.appendSlice(&adler_be);

        var total_bytes: usize = 8 + 25 + 12;
        for (0..active_bands) |b| total_bytes += 12 + results[b].compressed.items.len;

        var out = try std.ArrayList(u8).initCapacity(allocator, total_bytes);
        errdefer out.deinit();
        try out.appendSlice("\x89PNG\r\n\x1a\n");

        var ihdr: [13]u8 = undefined;
        std.mem.writeInt(u32, ihdr[0..4], @intCast(uw), .big);
        std.mem.writeInt(u32, ihdr[4..8], @intCast(uh), .big);
        ihdr[8] = 8; // 8-bit depth
        ihdr[9] = 6; // RGBA
        ihdr[10] = 0; // Deflate
        ihdr[11] = 0; // Adaptive filtering
        ihdr[12] = 0; // Non-interlaced
        try appendPngChunk(&out, "IHDR", &ihdr, null);

        for (0..active_bands) |b| {
            const crc_opt: ?u32 = if (b < active_bands - 1) results[b].crc else null;
            try appendPngChunk(&out, "IDAT", results[b].compressed.items, crc_opt);
        }
        try appendPngChunk(&out, "IEND", &.{}, null);
        return out.toOwnedSlice();
    }

    if (results[0].err) |e| return e;
    var adler_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler_be, results[0].adler, .big);
    try results[0].compressed.appendSlice(&adler_be);

    var out = try std.ArrayList(u8).initCapacity(allocator, 8 + 25 + 12 + 12 + results[0].compressed.items.len);
    errdefer out.deinit();
    try out.appendSlice("\x89PNG\r\n\x1a\n");

    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], @intCast(uw), .big);
    std.mem.writeInt(u32, ihdr[4..8], @intCast(uh), .big);
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(&out, "IHDR", &ihdr, null);
    try appendPngChunk(&out, "IDAT", results[0].compressed.items, null);
    try appendPngChunk(&out, "IEND", &.{}, null);
    return out.toOwnedSlice();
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
    const png_bytes = try encodePng(allocator, width, height, rgba_top_down);
    defer allocator.free(png_bytes);

    const file = if (std.fs.path.isAbsolute(out_path))
        try std.fs.createFileAbsolute(out_path, .{ .truncate = true })
    else
        try std.fs.cwd().createFile(out_path, .{ .truncate = true });
    defer file.close();
    try file.writeAll(png_bytes);
}

pub fn captureFramebufferPng(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32, out_path: []const u8) !void {
    const pixels = try readFramebufferRgba(allocator, fbo, width, height);
    defer allocator.free(pixels);
    try writePng(allocator, out_path, width, height, pixels);
}
