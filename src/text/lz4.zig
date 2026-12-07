//! Raw LZ4 blocks for the baked font atlas. Runtime needs only the decoder.
const std = @import("std");

fn writeLengthAssumeCapacity(out: *std.ArrayList(u8), len: usize) void {
    var remaining = len;
    while (remaining >= 255) : (remaining -= 255) out.appendAssumeCapacity(255);
    out.appendAssumeCapacity(@intCast(remaining));
}

fn sequenceAssumeCapacity(out: *std.ArrayList(u8), literals: []const u8, offset: u16, match_len: usize) void {
    out.appendAssumeCapacity(@intCast((@as(usize, @min(literals.len, 15)) << 4) | @min(match_len, 15)));
    if (literals.len >= 15) writeLengthAssumeCapacity(out, literals.len - 15);
    out.appendSliceAssumeCapacity(literals);
    if (offset == 0) return;
    out.appendSliceAssumeCapacity(&.{ @truncate(offset), @truncate(offset >> 8) });
    if (match_len >= 15) writeLengthAssumeCapacity(out, match_len - 15);
}

fn sequence(out: *std.ArrayList(u8), allocator: std.mem.Allocator, literals: []const u8, offset: u16, match_len: usize) !void {
    var need: usize = 1 + literals.len;
    if (literals.len >= 15) need += (literals.len - 15) / 255 + 1;
    if (offset != 0) {
        need += 2;
        if (match_len >= 15) need += (match_len - 15) / 255 + 1;
    }
    try out.ensureUnusedCapacity(allocator, need);
    sequenceAssumeCapacity(out, literals, offset, match_len);
}

fn matchLength(a: [*]const u8, b: [*]const u8, limit: usize) usize {
    var len: usize = 4;
    while (limit - len >= 8) : (len += 8) {
        const diff = std.mem.readInt(u64, a[len..][0..8], .little) ^ std.mem.readInt(u64, b[len..][0..8], .little);
        if (diff != 0) return len + @ctz(diff) / 8;
    }
    while (len < limit and a[len] == b[len]) : (len += 1) {}
    return len;
}

pub const MAX_INPUT_LEN: usize = std.math.maxInt(u31);

pub fn compress(allocator: std.mem.Allocator, input: []const u8) !std.ArrayList(u8) {
    if (input.len > MAX_INPUT_LEN) return error.InputTooLarge;
    const heads = try allocator.alloc(u32, 1 << 16);
    defer allocator.free(heads);
    const chain = try allocator.alloc(u32, 1 << 16);
    defer allocator.free(chain);
    @memset(heads, std.math.maxInt(u32));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var anchor: usize = 0;
    var pending_len: usize = 0;
    var pending_offset: u16 = 0;
    var i: usize = 0;
    while (i + 12 <= input.len) {
        const word = std.mem.readInt(u32, input[i..][0..4], .little);
        const hash = (word *% 2654435761) >> 16;
        var candidate: usize = heads[hash];
        chain[i & 0xffff] = heads[hash];
        heads[hash] = @intCast(i);
        if (i < anchor) {
            i += 1;
            continue;
        }

        const limit = input.len - i - 5;
        var best_len: usize = 3;
        var best_offset: u16 = 0;
        var probes: usize = 0;
        while (best_len < limit and candidate < i and i - candidate <= 65535 and probes < 192) : (probes += 1) {
            if (input[candidate + best_len] == input[i + best_len] and
                std.mem.readInt(u32, input[candidate..][0..4], .little) == word)
            {
                const len = matchLength(input.ptr + candidate, input.ptr + i, limit);
                if (len > best_len) {
                    best_len = len;
                    best_offset = @intCast(i - candidate);
                    if (len == limit or len >= 512) break;
                }
            }
            candidate = chain[candidate & 0xffff];
        }
        if (pending_len != 0 and (best_offset == 0 or best_len <= pending_len + 1)) {
            try sequence(&out, allocator, input[anchor .. i - 1], pending_offset, pending_len - 4);
            anchor = i - 1 + pending_len;
            pending_len = 0;
        } else {
            pending_len = if (best_offset == 0) 0 else best_len;
            pending_offset = best_offset;
        }
        i += 1;
    }
    if (pending_len != 0) {
        try sequence(&out, allocator, input[anchor .. i - 1], pending_offset, pending_len - 4);
        anchor = i - 1 + pending_len;
    }
    try sequence(&out, allocator, input[anchor..], 0, 0);
    return out;
}

const ParseNode = struct {
    cost: u32 = std.math.maxInt(u32),
    anchor: u32 = 0,
    match_start: u32 = 0,
    offset: u16 = 0,
};

fn literalCost(literals: usize) usize {
    return 1 + literals + (literals + 240) / 255;
}

const DenseMatch = struct { len: usize, offset: u16 };

inline fn findBestDenseMatch(input: []const u8, i: usize, heads: []u32, chain: []u32) DenseMatch {
    const word = std.mem.readInt(u32, input[i..][0..4], .little);
    const hash = (word *% 2654435761) >> 16;
    var candidate: usize = heads[hash];
    chain[i & 0xffff] = heads[hash];
    heads[hash] = @intCast(i);
    const limit = input.len - i - 5;
    var len: usize = 3;
    var offset: u16 = 0;
    var probes: usize = 0;
    while (candidate < i and i - candidate <= 65535 and probes < 192) : (probes += 1) {
        if (input[candidate + len] == input[i + len] and
            std.mem.readInt(u32, input[candidate..][0..4], .little) == word)
        {
            const n = matchLength(input.ptr + candidate, input.ptr + i, limit);
            if (n > len) {
                len = n;
                offset = @intCast(i - candidate);
                if (len == limit or len >= 512) break;
            }
        }
        candidate = chain[candidate & 0xffff];
    }
    return .{ .len = len, .offset = offset };
}

fn emitDensePath(allocator: std.mem.Allocator, input: []const u8, nodes: []const ParseNode, final_anchor: usize) !std.ArrayList(u8) {
    var path: std.ArrayList(usize) = .empty;
    defer path.deinit(allocator);
    var end = final_anchor;
    while (end != 0) {
        try path.append(allocator, end);
        end = nodes[end].anchor;
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    while (path.pop()) |match_end| {
        const node = nodes[match_end];
        try sequence(&out, allocator, input[node.anchor..node.match_start], node.offset, match_end - node.match_start - 4);
    }
    try sequence(&out, allocator, input[final_anchor..], 0, 0);
    return out;
}

pub fn compressDense(allocator: std.mem.Allocator, input: []const u8) !std.ArrayList(u8) {
    if (input.len > MAX_INPUT_LEN) return error.InputTooLarge;
    if (input.len < 12) return compress(allocator, input);
    const nodes = try allocator.alloc(ParseNode, input.len + 1);
    defer allocator.free(nodes);
    @memset(nodes, .{});
    nodes[0].cost = 0;
    const heads = try allocator.alloc(u32, 1 << 16);
    defer allocator.free(heads);
    const chain = try allocator.alloc(u32, 1 << 16);
    defer allocator.free(chain);
    @memset(heads, std.math.maxInt(u32));

    var older_anchor: usize = 0;
    var final_anchor: usize = 0;
    for (0..input.len - 11) |i| {
        if (i >= 15) {
            const a = i - 15;
            if (nodes[a].cost != std.math.maxInt(u32) and
                @as(u64, nodes[a].cost) + @as(u64, older_anchor) <= @as(u64, nodes[older_anchor].cost) + @as(u64, a))
            {
                older_anchor = a;
            }
        }
        const m = findBestDenseMatch(input, i, heads, chain);
        if (m.offset == 0) continue;
        var anchor = older_anchor;
        var cost: u64 = @as(u64, nodes[anchor].cost) + @as(u64, literalCost(i - anchor));
        for (i - @min(14, i)..i + 1) |recent| {
            if (nodes[recent].cost == std.math.maxInt(u32)) continue;
            const alternative: u64 = @as(u64, nodes[recent].cost) + @as(u64, literalCost(i - recent));
            if (alternative <= cost) {
                cost = alternative;
                anchor = recent;
            }
        }
        var n: usize = 4;
        while (n <= m.len) : (n += 1) {
            const match_cost: u64 = cost + 2 + @as(u64, (n + 236) / 255);
            const end = i + n;
            if (match_cost < @as(u64, nodes[end].cost)) {
                nodes[end] = .{ .cost = @intCast(match_cost), .anchor = @intCast(anchor), .match_start = @intCast(i), .offset = m.offset };
                if (match_cost + @as(u64, literalCost(input.len - end)) < @as(u64, nodes[final_anchor].cost) + @as(u64, literalCost(input.len - final_anchor)))
                    final_anchor = end;
            }
            if (n == 64 and m.len > 64) n = m.len - 1;
        }
    }
    return emitDensePath(allocator, input, nodes, final_anchor);
}

fn readLength(input: []const u8, pos: *usize, base: usize) !usize {
    if (base != 15) return base;
    var len = base;
    while (pos.* < input.len) {
        const byte = input[pos.*];
        pos.* += 1;
        len = std.math.add(usize, len, byte) catch return error.BadTextAtlas;
        if (byte != 255) return len;
    }
    return error.BadTextAtlas;
}

inline fn copy8(to: [*]u8, from: [*]const u8) void {
    const src: *align(1) const u64 = @ptrCast(from);
    const dst: *align(1) u64 = @ptrCast(to);
    dst.* = src.*;
}

inline fn copy16(to: [*]u8, from: [*]const u8) void {
    const src: *align(1) const @Vector(16, u8) = @ptrCast(from);
    const dst: *align(1) @Vector(16, u8) = @ptrCast(to);
    dst.* = src.*;
}

pub fn decompress(input: []const u8, output: []u8) !void {
    var src: usize = 0;
    var dst: usize = 0;
    while (src < input.len) {
        const token = input[src];
        src += 1;
        const literal_nibble = token >> 4;
        const match_nibble = token & 15;
        if (literal_nibble < 15 and match_nibble < 15 and input.len - src >= 18 and output.len - dst >= 40) {
            const match_start = dst + literal_nibble;
            const offset = std.mem.readInt(u16, input[src + literal_nibble ..][0..2], .little);
            if ((offset >= 8 or offset == 1) and offset <= match_start) {
                copy16(output.ptr + dst, input.ptr + src);
                const match_len = @as(usize, match_nibble) + 4;
                const to = output.ptr + match_start;
                const from = to - offset;
                if (offset >= 16) {
                    copy16(to, from);
                    if (match_len > 16) copy8(to + 16, from + 16);
                } else if (offset >= 8) {
                    copy8(to, from);
                    copy8(to + 8, from + 8);
                    if (match_len > 16) copy8(to + 16, from + 16);
                } else {
                    const word: u64 = @as(u64, from[0]) * 0x0101010101010101;
                    @as(*align(1) [3]u64, @ptrCast(to)).* = .{ word, word, word };
                }
                dst = match_start + match_len;
                src += @as(usize, literal_nibble) + 2;
                continue;
            }
        }
        const literals = try readLength(input, &src, literal_nibble);
        if (literals > input.len - src or literals > output.len - dst) return error.BadTextAtlas;
        @memcpy(output[dst..][0..literals], input[src..][0..literals]);
        src += literals;
        dst += literals;
        if (src == input.len and dst == output.len) return;
        if (input.len - src < 2) return error.BadTextAtlas;

        const offset = std.mem.readInt(u16, input[src..][0..2], .little);
        src += 2;
        const len = try readLength(input, &src, match_nibble);
        if (offset == 0 or offset > dst or output.len - dst < 4 or len > output.len - dst - 4)
            return error.BadTextAtlas;

        const start = dst - offset;
        const match_len = len + 4;
        if (offset == 1) {
            @memset(output[dst..][0..match_len], output[start]);
        } else if (offset >= 16 and output.len - dst - match_len >= 15) {
            var copied: usize = 0;
            while (copied < match_len) : (copied += 16)
                copy16(output.ptr + dst + copied, output.ptr + start + copied);
        } else {
            var copied: usize = @min(match_len, offset);
            @memcpy(output[dst..][0..copied], output[start..][0..copied]);
            while (copied < match_len) {
                const chunk = @min(match_len - copied, copied);
                @memcpy(output[dst + copied ..][0..chunk], output[dst..][0..chunk]);
                copied += chunk;
            }
        }
        dst += match_len;
    }
    return error.BadTextAtlas;
}

fn compressFastImpl(comptime Entry: type, out: *std.ArrayList(u8), input: []const u8) void {
    const empty_slot = std.math.maxInt(Entry);
    var table: [1 << 14]Entry = @splat(empty_slot);

    const mflimit = input.len - 12;
    const matchlimit = input.len - 5;
    var anchor: usize = 0;
    var i: usize = 0;

    while (i <= mflimit) {
        var step: usize = 1;
        var search_match_nb: usize = 1 << 6;
        var candidate: usize = 0;
        var found = false;

        while (i <= mflimit) {
            const word = std.mem.readInt(u32, input[i..][0..4], .little);
            const h = (word *% 2654435761) >> 18;
            const prev = table[h];
            table[h] = @intCast(i);
            if (prev != empty_slot and i > prev and i - prev <= 65535 and
                std.mem.readInt(u32, input[prev..][0..4], .little) == word)
            {
                candidate = prev;
                found = true;
                break;
            }
            i += step;
            search_match_nb += 1;
            step = search_match_nb >> 6;
        }
        if (!found) break;

        // Extend match backwards while safe
        while (i > anchor and candidate > 0 and input[i - 1] == input[candidate - 1]) {
            i -= 1;
            candidate -= 1;
        }

        const offset: u16 = @intCast(i - candidate);
        const mlen = matchLength(input.ptr + candidate, input.ptr + i, matchlimit - i);
        sequenceAssumeCapacity(out, input[anchor..i], offset, mlen - 4);
        i += mlen;
        anchor = i;
        if (i <= mflimit) {
            const prev_word = std.mem.readInt(u32, input[i - 2 ..][0..4], .little);
            table[(prev_word *% 2654435761) >> 18] = @intCast(i - 2);
        }
    }

    sequenceAssumeCapacity(out, input[anchor..], 0, 0);
}

/// Ultra-fast 1-probe greedy LZ4 block compressor (~300-800 MB/s, zero DP table).
pub fn compressFast(allocator: std.mem.Allocator, input: []const u8) !std.ArrayList(u8) {
    if (input.len > MAX_INPUT_LEN) return error.InputTooLarge;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (input.len < 13) {
        try sequence(&out, allocator, input, 0, 0);
        return out;
    }
    try out.ensureTotalCapacity(allocator, input.len + (input.len / 255) + 16);
    if (input.len <= 65536) {
        compressFastImpl(u16, &out, input);
    } else {
        compressFastImpl(u32, &out, input);
    }
    return out;
}

test "lz4 round-trips empty, literal, overlapping RLE, and extended-length blocks" {
    const alloc = std.testing.allocator;
    const rle: [400]u8 = @splat(0x5A);
    var overlap: [320]u8 = undefined;
    for (&overlap, 0..) |*b, idx| b.* = @intCast((idx % 3) + 1);
    var mixed: [600]u8 = undefined;
    for (&mixed, 0..) |*b, idx| {
        b.* = if (idx < 64) @intCast(idx) else if (idx < 380) 0xAB else @intCast((idx * 17) & 0xff);
    }
    const cases = [_][]const u8{ "", "short", "0123456789abcdef0123456789abcdef", &rle, &overlap, &mixed };
    for (cases) |src| {
        var compressed = try compressDense(alloc, src);
        defer compressed.deinit(alloc);
        const out = try alloc.alloc(u8, src.len);
        defer alloc.free(out);
        try decompress(compressed.items, out);
        try std.testing.expectEqualSlices(u8, src, out);

        var c0 = try compress(alloc, src);
        defer c0.deinit(alloc);
        try decompress(c0.items, out);
        try std.testing.expectEqualSlices(u8, src, out);

        var fast = try compressFast(alloc, src);
        defer fast.deinit(alloc);
        try decompress(fast.items, out);
        try std.testing.expectEqualSlices(u8, src, out);
    }
    var big: [65_600]u8 = undefined;
    for (&big, 0..) |*b, idx| b.* = @truncate((idx / 9) ^ (idx >> 8));
    var big_fast = try compressFast(alloc, &big);
    defer big_fast.deinit(alloc);
    var big_out: [65_600]u8 = undefined;
    try decompress(big_fast.items, &big_out);
    try std.testing.expectEqualSlices(u8, &big, &big_out);
    var small: [4]u8 = undefined;
    inline for (.{ .{ "", &small }, .{ "\xf0", &small }, .{ "\x10a\x00\x00", &small }, .{ "\x10a\x05\x00", &small }, .{ "\x10a\x01\x00", &small }, .{ "\x10a", small[0..0] } }) |c| {
        try std.testing.expectError(error.BadTextAtlas, decompress(c[0], c[1]));
    }
}
