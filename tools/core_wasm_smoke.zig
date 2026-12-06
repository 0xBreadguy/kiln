//! `zig build smoke-core`: proves `kiln-core` compiles, links, and runs on
//! `wasm32-freestanding` with `.link_libc = false` and zero host imports.
//!
//! `probe(seed)` drives every exported namespace with runtime data (so nothing is
//! constant-folded away) and returns a bitmask with one bit per namespace that behaved
//! correctly. All eight checks passing returns `ALL_OK` (0xFF); CI asserts
//! `probe(seed) === 0xFF` for several seeds and that the module has no imports.
const std = @import("std");
const core = @import("kiln-core");

pub const ALL_OK: u32 = 0xFF;

var heap_buf: [64 * 1024]u8 = undefined;

export fn probe(seed: u32) u32 {
    var fba = std.heap.FixedBufferAllocator.init(&heap_buf);
    const a = fba.allocator();
    var mask: u32 = 0;
    if (checkJsonScan(a, seed) catch false) mask |= 1 << 0;
    fba.reset();
    if (checkJsonCursor(a, seed) catch false) mask |= 1 << 1;
    fba.reset();
    if (checkMotion(seed)) mask |= 1 << 2;
    if (checkLoop(seed)) mask |= 1 << 3;
    if (checkFormat(a, seed) catch false) mask |= 1 << 4;
    if (checkClock(seed)) mask |= 1 << 5;
    fba.reset();
    if (checkLz4(a, seed) catch false) mask |= 1 << 6;
    fba.reset();
    if (checkEacR11(a, seed) catch false) mask |= 1 << 7;
    return mask;
}

fn checkJsonScan(a: std.mem.Allocator, seed: u32) !bool {
    var src_buf: [64]u8 = undefined;
    const src = try std.fmt.bufPrint(&src_buf, "{{\"k\":[{d},true,\"s\\n\"]}}", .{seed});
    var s = core.json.scan.Scanner{ .bytes = src };
    defer s.deinit(a);
    if (try s.nextAllocMax(a, .alloc_if_needed, 64) != .object_begin) return false;
    if (!std.mem.eql(u8, (try s.nextAllocMax(a, .alloc_if_needed, 64)).allocated_string, "k")) return false;
    if (try s.nextAllocMax(a, .alloc_if_needed, 64) != .array_begin) return false;
    const n = (try s.nextAllocMax(a, .alloc_if_needed, 64)).allocated_number;
    if ((std.fmt.parseUnsigned(u32, n, 10) catch return false) != seed) return false;
    if (try s.nextAllocMax(a, .alloc_if_needed, 64) != .true) return false;
    if (!std.mem.eql(u8, (try s.nextAllocMax(a, .alloc_if_needed, 64)).allocated_string, "s\n")) return false;
    if (try s.nextAllocMax(a, .alloc_if_needed, 64) != .array_end) return false;
    if (try s.nextAllocMax(a, .alloc_if_needed, 64) != .object_end) return false;
    return try s.nextAllocMax(a, .alloc_if_needed, 64) == .end_of_document;
}

fn checkJsonCursor(a: std.mem.Allocator, seed: u32) !bool {
    const Field = enum { n, on };
    var src_buf: [64]u8 = undefined;
    const src = try std.fmt.bufPrint(&src_buf, "{{\"skip\":[1,{{}}],\"n\":{d},\"on\":true}}", .{seed});
    var cur = core.json.cursor.Cursor{ .a = a, .rest = src };
    cur.space();
    if (!try cur.begin('{')) return false;
    var obj = core.json.cursor.Object{};
    defer obj.deinit(a);
    var n: ?u32 = null;
    var on = false;
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .n => n = try cur.uint(u32, std.math.maxInt(u32)),
        .on => on = (try cur.boolean()) orelse false,
    };
    try cur.finish();
    return on and n != null and n.? == seed;
}

fn checkMotion(seed: u32) bool {
    var spring = core.motion.Spring.init(0.0);
    const target: f32 = @floatFromInt(1 + seed % 100);
    spring.setTarget(target, false);
    spring.advance(4.0, false);
    return @abs(spring.value - target) < 0.01 * target and spring.isSettled();
}

fn checkLoop(seed: u32) bool {
    var pacer = core.loop.FramePacer{};
    const key: u64 = @as(u64, seed) | 1;
    if (pacer.canReplay(key, false)) return false;
    const status = pacer.finishFrame(false, key, false, true, true, false);
    return status.low_rate and pacer.canReplay(key, false) and !pacer.canReplay(key, true) and
        pacer.motionDt(1.0) == 1.0 / 60.0;
}

fn checkFormat(a: std.mem.Allocator, seed: u32) !bool {
    const got = core.layout.format.allocPrint(a, "{s}-{d}", .{ "kiln", seed });
    var want_buf: [32]u8 = undefined;
    return std.mem.eql(u8, got, try std.fmt.bufPrint(&want_buf, "kiln-{d}", .{seed}));
}

fn checkClock(seed: u32) bool {
    var clock = core.headless.clock.VirtualClock.init(60, 1, seed);
    const frames: u64 = 60 * (1 + seed % 8);
    clock.step(frames);
    return clock.timeNs() == (frames / 60) * std.time.ns_per_s;
}

fn fillPattern(buf: []u8, seed: u32) void {
    for (buf, 0..) |*p, i| p.* = @truncate((i / 5) +% seed);
}

fn checkLz4(a: std.mem.Allocator, seed: u32) !bool {
    var raw: [1024]u8 = undefined;
    fillPattern(&raw, seed);
    var packed_bytes = try core.text.lz4.compressFast(a, &raw);
    defer packed_bytes.deinit(a);
    var back: [raw.len]u8 = undefined;
    try core.text.lz4.decompress(packed_bytes.items, &back);
    return packed_bytes.items.len < raw.len and std.mem.eql(u8, &raw, &back);
}

fn checkEacR11(a: std.mem.Allocator, seed: u32) !bool {
    const eac = core.text.eac_r11;
    // Single-block round trip: transparent pixels must decode to exact zero.
    var px: [16]u8 = undefined;
    for (&px, 0..) |*p, i| p.* = if (i % 4 == 0) 0 else @truncate(seed +% i *% 17);
    const dec = eac.decodeBlock(&eac.encodeBlock(&px));
    for (px, dec) |o, d| if (o == 0 and d != 0) return false;

    // 8x4 image: serial row encode -> decodeImage -> measureQuality.
    var img: [32]u8 = undefined;
    fillPattern(&img, seed);
    var blocks: [2 * eac.BLOCK_BYTES]u8 = undefined;
    if (blocks.len != try eac.checkedByteSize(8, 4)) return false;
    eac.encodeBlockRow(&img, &blocks, 8, 2, 0);
    var img_back: [32]u8 = undefined;
    try eac.decodeImage(&blocks, &img_back, 8, 4);
    const q = eac.measureQuality(&img, &img_back);
    if (q.zero_leaks != 0 or q.max_err > 16) return false;

    // Checked LZ4 chunk stream: [packed_len u32][raw_len u32][lz4 bytes][Wyhash u64].
    var raw: [256]u8 = undefined;
    fillPattern(&raw, seed);
    var lz = try core.text.lz4.compressFast(a, &raw);
    defer lz.deinit(a);
    var stream: std.ArrayList(u8) = .empty;
    defer stream.deinit(a);
    var u32_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &u32_buf, @intCast(lz.items.len), .little);
    try stream.appendSlice(a, &u32_buf);
    std.mem.writeInt(u32, &u32_buf, raw.len, .little);
    try stream.appendSlice(a, &u32_buf);
    try stream.appendSlice(a, lz.items);
    var u64_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &u64_buf, std.hash.Wyhash.hash(0, stream.items), .little);
    try stream.appendSlice(a, &u64_buf);
    var back: [raw.len]u8 = undefined;
    try eac.decompressStream(stream.items, &back);
    if (!std.mem.eql(u8, &raw, &back)) return false;
    stream.items[0] ^= 1; // tamper: must be rejected by the integrity trailer
    eac.decompressStream(stream.items, &back) catch return true;
    return false;
}
