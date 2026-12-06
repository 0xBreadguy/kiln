//! Native GLES 3.0 `GL_COMPRESSED_R11_EAC` (0x9270) encoder, decoder, and LZ4 block container
//! for pre-baked single-channel glyph atlases (4 bpp — exact 50% of GL_R8).
//!
//! Strict superset of `kiln-core`'s freestanding `text.eac_r11` codec: every codec symbol is
//! re-exported here (enforced at comptime below), plus the thread-pool parallel `encodeImage`
//! and `compressStream` that need `std.Thread` and libc.
const std = @import("std");
const codec = @import("kiln-core").text.eac_r11;
const lz4 = @import("kiln-core").text.lz4;
const pool = @import("../pool.zig");

pub const BLOCK_BYTES = codec.BLOCK_BYTES;
pub const CHUNK_CAPACITY = codec.CHUNK_CAPACITY;
pub const MODIFIER_TABLE = codec.MODIFIER_TABLE;
pub const ZERO_BLOCK = codec.ZERO_BLOCK;
pub const FULL_BLOCK = codec.FULL_BLOCK;
pub const QualityStats = codec.QualityStats;
pub const checkedByteSize = codec.checkedByteSize;
pub const byteSize = codec.byteSize;
pub const encodeBlock = codec.encodeBlock;
pub const decodeBlock = codec.decodeBlock;
pub const encodeBlockRow = codec.encodeBlockRow;
pub const decodeImage = codec.decodeImage;
pub const measureQuality = codec.measureQuality;
pub const decompressStream = codec.decompressStream;

comptime {
    // `kiln.text.eac_r11` must stay a strict superset of `kiln.core.text.eac_r11`.
    for (@typeInfo(codec).@"struct".decls) |d| {
        if (!@hasDecl(@This(), d.name)) @compileError("kiln.text.eac_r11 is missing core codec symbol: " ++ d.name);
    }
}

const EncodeImgJob = struct {
    r8: []const u8,
    out: []u8,
    width: usize,
    blocks_x: usize,
    blocks_y: usize,
    next_row: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

fn encodeImgWorker(job: *EncodeImgJob) void {
    while (true) {
        const by = job.next_row.fetchAdd(1, .monotonic);
        if (by >= job.blocks_y) break;
        encodeBlockRow(job.r8, job.out, job.width, job.blocks_x, by);
    }
}

pub fn encodeImage(allocator: std.mem.Allocator, r8: []const u8, width: usize, height: usize) ![]u8 {
    const out_bytes = try checkedByteSize(width, height);
    const expected_pixels = std.math.mul(usize, width, height) catch return error.InvalidDimensions;
    if (r8.len != expected_pixels) return error.InvalidLength;
    const out = try allocator.alloc(u8, out_bytes);
    errdefer allocator.free(out);

    const blocks_x = width / 4;
    const blocks_y = height / 4;

    if (blocks_y >= 16) {
        var job = EncodeImgJob{
            .r8 = r8,
            .out = out,
            .width = width,
            .blocks_x = blocks_x,
            .blocks_y = blocks_y,
        };
        pool.dispatch(blocks_y - 1, &job, encodeImgWorker);
        return out;
    }

    for (0..blocks_y) |by| encodeBlockRow(r8, out, width, blocks_x, by);
    return out;
}

const StreamChunkRes = struct {
    packed_bytes: std.ArrayList(u8),
    raw_len: usize = 0,
    err: ?anyerror = null,
};

const StreamCompressJob = struct {
    raw: []const u8,
    num_chunks: usize,
    next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    results: []StreamChunkRes,
};

fn compressChunkWorker(job: *StreamCompressJob) void {
    const a = std.heap.c_allocator;
    while (true) {
        const ci = job.next.fetchAdd(1, .monotonic);
        if (ci >= job.num_chunks) break;
        const pos = ci * CHUNK_CAPACITY;
        const end = @min(job.raw.len, pos + CHUNK_CAPACITY);
        const chunk = job.raw[pos..end];
        const res = &job.results[ci];
        res.raw_len = chunk.len;
        res.packed_bytes = lz4.compressFast(a, chunk) catch |e| {
            res.err = e;
            continue;
        };
    }
}

pub fn compressStream(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (raw.len == 0) {
        var stream = std.ArrayList(u8).init(allocator);
        errdefer stream.deinit();
        const hash = std.hash.Wyhash.hash(0, stream.items);
        try stream.writer().writeInt(u64, hash, .little);
        return stream.toOwnedSlice();
    }

    const num_chunks = try std.math.divCeil(usize, raw.len, CHUNK_CAPACITY);
    const results = try allocator.alloc(StreamChunkRes, num_chunks);
    defer allocator.free(results);
    for (results) |*r| r.* = .{ .packed_bytes = std.ArrayList(u8).init(std.heap.c_allocator) };
    defer for (results) |*r| r.packed_bytes.deinit();

    var job = StreamCompressJob{
        .raw = raw,
        .num_chunks = num_chunks,
        .results = results,
    };
    if (num_chunks > 1) {
        pool.dispatch(num_chunks - 1, &job, compressChunkWorker);
    } else {
        compressChunkWorker(&job);
    }

    var total_size: usize = 8;
    for (results) |*r| {
        if (r.err) |e| return e;
        if (r.packed_bytes.items.len > std.math.maxInt(u32) or r.raw_len > std.math.maxInt(u32)) return error.OutOfMemory;
        const chunk_wire = std.math.add(usize, 8, r.packed_bytes.items.len) catch return error.OutOfMemory;
        total_size = std.math.add(usize, total_size, chunk_wire) catch return error.OutOfMemory;
    }

    var stream = try std.ArrayList(u8).initCapacity(allocator, total_size);
    errdefer stream.deinit();
    const out = stream.writer();
    for (results) |*r| {
        try out.writeInt(u32, @intCast(r.packed_bytes.items.len), .little);
        try out.writeInt(u32, @intCast(r.raw_len), .little);
        try out.writeAll(r.packed_bytes.items);
    }

    const hash = std.hash.Wyhash.hash(0, stream.items);
    try out.writeInt(u64, hash, .little);
    return stream.toOwnedSlice();
}

test "EAC R11 encodeImage/decodeImage reject invalid dimensions and short buffers at runtime" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidDimensions, checkedByteSize(0, 4));
    try std.testing.expectError(error.InvalidDimensions, checkedByteSize(6, 4));
    try std.testing.expectError(error.InvalidDimensions, checkedByteSize(std.math.maxInt(usize) - 3, 4));
    try std.testing.expectError(error.InvalidLength, encodeImage(allocator, &.{}, 4, 4));
    var out = [_]u8{0} ** 16;
    try std.testing.expectError(error.BadTextAtlas, decodeImage(&.{}, &out, 4, 4));
    try std.testing.expectError(error.BadTextAtlas, decodeImage(&ZERO_BLOCK, out[0..4], 4, 4));
}

test "EAC R11 native parallel encodeImage/compressStream round-trip through the core codec" {
    const allocator = std.testing.allocator;
    // 64 block rows (>= 16) forces the pool-dispatched encode path.
    const w: usize = 16;
    const h: usize = 256;
    const r8 = try allocator.alloc(u8, w * h);
    defer allocator.free(r8);
    for (r8, 0..) |*p, i| p.* = @truncate((i *% 37) ^ (i >> 5));

    const eac = try encodeImage(allocator, r8, w, h);
    defer allocator.free(eac);
    var serial: [w * h / 2]u8 = undefined;
    for (0..h / 4) |by| codec.encodeBlockRow(r8, &serial, w, w / 4, by);
    try std.testing.expectEqualSlices(u8, &serial, eac);

    // > CHUNK_CAPACITY forces multi-chunk parallel LZ4 compression.
    const raw = try allocator.alloc(u8, CHUNK_CAPACITY * 2 + 123);
    defer allocator.free(raw);
    for (raw, 0..) |*p, i| p.* = @truncate(i / 7);
    const stream = try compressStream(allocator, raw);
    defer allocator.free(stream);
    const back = try allocator.alloc(u8, raw.len);
    defer allocator.free(back);
    try decompressStream(stream, back);
    try std.testing.expectEqualSlices(u8, raw, back);
}
