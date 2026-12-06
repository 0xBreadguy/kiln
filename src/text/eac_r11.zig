//! Core GLES 3.0 `GL_COMPRESSED_R11_EAC` (0x9270) encoder, decoder, and LZ4 block container
//! for pre-baked single-channel glyph atlases (4 bpp — exact 50% of GL_R8).
//! Any block containing a transparent pixel (0) constrains `base_codeword` so the minimum
//! modifier decodes to exact 0, preventing GL_LINEAR gutter bleed between adjacent glyphs.
const std = @import("std");
const lz4 = @import("lz4.zig");
const pool = @import("../pool.zig");

pub const BLOCK_BYTES: usize = 8;
const CHUNK_CAPACITY: usize = 64 * 1024;

pub const MODIFIER_TABLE = [16][8]i32{
    .{ -3, -6, -9, -15, 2, 5, 8, 14 },
    .{ -3, -7, -10, -13, 2, 6, 9, 12 },
    .{ -2, -5, -8, -13, 1, 4, 7, 12 },
    .{ -2, -4, -6, -13, 1, 3, 5, 12 },
    .{ -3, -6, -8, -12, 2, 5, 7, 11 },
    .{ -3, -7, -9, -11, 2, 6, 8, 10 },
    .{ -4, -7, -8, -11, 3, 6, 7, 10 },
    .{ -3, -5, -8, -11, 2, 4, 7, 10 },
    .{ -2, -6, -8, -10, 1, 5, 7, 9 },
    .{ -2, -5, -8, -10, 1, 4, 7, 9 },
    .{ -2, -4, -8, -10, 1, 3, 7, 9 },
    .{ -2, -5, -7, -10, 1, 4, 6, 9 },
    .{ -3, -4, -7, -10, 2, 3, 6, 9 },
    .{ -1, -2, -3, -10, 0, 1, 2, 9 },
    .{ -4, -6, -8, -9, 3, 5, 7, 8 },
    .{ -3, -5, -7, -9, 2, 4, 6, 8 },
};

pub const ZERO_BLOCK = [8]u8{ 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
pub const FULL_BLOCK = [8]u8{ 0xFF, 0x10, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };

pub fn checkedByteSize(width: usize, height: usize) !usize {
    if (width == 0 or height == 0 or width % 4 != 0 or height % 4 != 0) return error.InvalidDimensions;
    const blocks = std.math.mul(usize, width / 4, height / 4) catch return error.InvalidDimensions;
    return std.math.mul(usize, blocks, BLOCK_BYTES) catch return error.InvalidDimensions;
}

pub fn byteSize(width: usize, height: usize) usize {
    return checkedByteSize(width, height) catch unreachable;
}

inline fn u8To11(v: u8) i32 {
    return @divTrunc(@as(i32, v) * 2047 + 127, 255);
}

inline fn u11To8(v11: i32) u8 {
    return @intCast(@divTrunc(v11 * 255 + 1023, 2047));
}

const V8i = @Vector(8, i32);
const V8s = @Vector(8, i16);
const V16i = @Vector(16, i32);
const V16s = @Vector(16, i16);
const V16u = @Vector(16, u8);
const V16b = @Vector(16, bool);

const MODIFIER_VECS: [16]V8i = blk: {
    var arr: [16]V8i = undefined;
    for (0..16) |i| arr[i] = MODIFIER_TABLE[i];
    break :blk arr;
};

const MODIFIER_VECS_I16: [16]V8s = blk: {
    var arr: [16]V8s = undefined;
    for (0..16) |i| {
        var v: [8]i16 = undefined;
        for (0..8) |k| v[k] = @intCast(MODIFIER_TABLE[i][k]);
        arr[i] = v;
    }
    break :blk arr;
};

inline fn computePalette(base: i32, step: i32, table_idx: usize) V8i {
    const center: V8i = @splat(base * 8 + 4);
    const step_v: V8i = @splat(step);
    const raw_p = center + MODIFIER_VECS[table_idx] * step_v;
    return @min(@max(raw_p, @as(V8i, @splat(0))), @as(V8i, @splat(2047)));
}

/// Zero-multiply `@Vector(16, i16)` L1-min across all 8 palette entries, squaring once at the end.
inline fn evalError16(
    targets_s: V16s,
    has_zero: bool,
    base: i32,
    step: i32,
    table_idx: usize,
) u32 {
    const center: V8s = @splat(@intCast(base * 8 + 4));
    const step_v: V8s = @splat(@intCast(step));
    const raw_p = center + MODIFIER_VECS_I16[table_idx] * step_v;
    const pal: [8]i16 = @min(@max(raw_p, @as(V8s, @splat(0))), @as(V8s, @splat(2047)));
    if (has_zero and pal[3] != 0) return std.math.maxInt(u32);

    // When `has_zero`, `pal[3] == 0` guarantees `|pal[3] - 0| == 0` for every zero pixel automatically.
    var best: V16s = @bitCast(@abs(@as(V16s, @splat(pal[0])) - targets_s));
    inline for (1..8) |k| {
        const d: V16s = @bitCast(@abs(@as(V16s, @splat(pal[k])) - targets_s));
        best = @min(best, d);
    }
    const even = @shuffle(i16, best, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
    const odd = @shuffle(i16, best, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
    const e32: @Vector(8, i32) = even;
    const o32: @Vector(8, i32) = odd;
    return @intCast(@reduce(.Add, e32 * e32 + o32 * o32));
}

fn computeIndices(
    targets_v: V16i,
    zero_mask: V16b,
    has_zero: bool,
    base: i32,
    step: i32,
    table_idx: usize,
    out_indices: *[16]u3,
) void {
    const pal = computePalette(base, step, table_idx);
    const p0: V16i = @splat(pal[0]);
    const d0 = p0 - targets_v;
    var best_sq = d0 * d0;
    var best_k: V16u = @splat(0);

    inline for (1..8) |k| {
        const pk: V16i = @splat(pal[k]);
        const dk = pk - targets_v;
        const sq = dk * dk;
        const better = sq < best_sq;
        best_sq = @select(i32, better, sq, best_sq);
        best_k = @select(u8, better, @as(V16u, @splat(@intCast(k))), best_k);
    }

    if (has_zero) {
        best_k = @select(u8, zero_mask, @as(V16u, @splat(3)), best_k);
    }
    const k_arr: [16]u8 = best_k;
    for (0..16) |i| out_indices[i] = @intCast(k_arr[i]);
}

fn packBlock(base: u8, mult: u4, table_idx: u4, indices: *const [16]u3) [8]u8 {
    var bits: u48 = 0;
    for (0..16) |i| {
        const shift: u6 = @intCast(45 - i * 3);
        bits |= @as(u48, indices[i]) << shift;
    }
    return .{
        base,
        (@as(u8, mult) << 4) | @as(u8, table_idx),
        @truncate(bits >> 40),
        @truncate(bits >> 32),
        @truncate(bits >> 24),
        @truncate(bits >> 16),
        @truncate(bits >> 8),
        @truncate(bits),
    };
}

pub fn encodeBlock(pixels: *const [16]u8) [8]u8 {
    const px_v: V16u = pixels.*;
    const min_px: u8 = @reduce(.Min, px_v);
    const max_px: u8 = @reduce(.Max, px_v);
    if (max_px == 0) return ZERO_BLOCK;
    if (min_px == 255) return FULL_BLOCK;
    if (min_px == max_px) {
        const flat_idx = [_]u3{4} ** 16;
        return packBlock(min_px, 0, 13, &flat_idx);
    }

    var targets_arr: [16]i32 = undefined;
    var targets_s_arr: [16]i16 = undefined;
    var sum_t: i32 = 0;
    for (0..16) |i| {
        const t = u8To11(pixels[i]);
        targets_arr[i] = t;
        targets_s_arr[i] = @intCast(t);
        sum_t += t;
    }
    const targets_v: V16i = targets_arr;
    const targets_s: V16s = targets_s_arr;
    const zero_mask: V16b = px_v == @as(V16u, @splat(0));
    const mean_t = @divTrunc(sum_t, 16);
    const min_t = u8To11(min_px);
    const max_t = u8To11(max_px);
    const block_span = max_t - min_t;
    const has_zero = min_px == 0;

    var best_err: u32 = std.math.maxInt(u32);
    var best_base: u8 = 0;
    var best_mult: u4 = 1;
    var best_table: u4 = 0;
    var local_idx: [16]u3 = undefined;

    // Stage 1: Fast 4-table narrow pass with structural SSE escape hatch.
    // Covers 4 maximally diverse modifier spreads (wide-asym, skewed, sparse-low, uniform) over
    // ideal_m +/- 1. Any block achieving <= 1.59/255 RMSE (11-bit SSE <= 2600) exits immediately;
    // harder high-contrast blocks fall through to the full 16-table exact-pruned search below.
    const fast_tables = [_]usize{ 0, 4, 8, 15 };
    const fast_mult_min: i32 = if (!has_zero and (max_px - min_px) <= 6) 0 else 1;
    for (fast_tables) |ti| {
        const tbl = MODIFIER_TABLE[ti];
        const mod_span = tbl[7] - tbl[3];
        const ideal_m = std.math.clamp(@divTrunc(block_span + mod_span * 4, mod_span * 8), fast_mult_min, 15);
        for ([_]i32{ ideal_m, ideal_m - 1, ideal_m + 1 }) |m| {
            if (m < fast_mult_min or m > 15) continue;
            const step: i32 = if (m == 0) 1 else m * 8;
            const max_b: i32 = if (has_zero) std.math.clamp(@divFloor(-tbl[3] * step - 4, 8), 0, 255) else 255;
            const span_mid = @divTrunc((min_t - tbl[3] * step) + (max_t - tbl[7] * step), 2);
            const b0 = if (has_zero) max_b else std.math.clamp(@divTrunc(span_mid - 4, 8), 0, max_b);
            const e0 = evalError16(targets_s, has_zero, b0, step, ti);
            if (e0 < best_err) {
                best_err = e0;
                best_base = @intCast(b0);
                best_mult = @intCast(m);
                best_table = @intCast(ti);
                if (best_err <= 512) {
                    computeIndices(targets_v, zero_mask, has_zero, best_base, step, best_table, &local_idx);
                    return packBlock(best_base, best_mult, best_table, &local_idx);
                }
            }
            const b1 = if (has_zero)
                std.math.clamp(@divTrunc(max_t - tbl[7] * step - 4, 8), 0, max_b)
            else
                std.math.clamp(@divTrunc(mean_t - 4, 8), 0, max_b);
            if (b1 != b0) {
                const e1 = evalError16(targets_s, has_zero, b1, step, ti);
                if (e1 < best_err) {
                    best_err = e1;
                    best_base = @intCast(b1);
                    best_mult = @intCast(m);
                    best_table = @intCast(ti);
                    if (best_err <= 512) {
                        computeIndices(targets_v, zero_mask, has_zero, best_base, step, best_table, &local_idx);
                        return packBlock(best_base, best_mult, best_table, &local_idx);
                    }
                }
            }
        }
    }
    if (best_err <= 2200) {
        const best_step: i32 = if (best_mult == 0) 1 else @as(i32, best_mult) * 8;
        computeIndices(targets_v, zero_mask, has_zero, best_base, best_step, best_table, &local_idx);
        return packBlock(best_base, best_mult, best_table, &local_idx);
    }

    for (0..16) |table_idx| {
        const table = MODIFIER_TABLE[table_idx];
        const min_mod = table[3];
        const max_mod = table[7];
        const mod_span = max_mod - min_mod;

        const mult_min: i32 = if (!has_zero and (max_px - min_px) <= 6) 0 else 1;
        const ideal_m = std.math.clamp(@divTrunc(block_span + mod_span * 4, mod_span * 8), mult_min, 15);
        const m_lo = @max(mult_min, ideal_m - 4);
        const m_hi = @min(15, ideal_m + 4);

        // Zigzag outward from ideal_m so best_err drops immediately and tightens exact LB prune
        var delta: i32 = 0;
        while (delta <= 4) : (delta += 1) {
            const cands = if (delta == 0) [_]i32{ ideal_m, -1 } else [_]i32{ ideal_m - delta, ideal_m + delta };
            for (cands) |mult| {
                if (mult < m_lo or mult > m_hi) continue;
                const step: i32 = if (mult == 0) 1 else mult * 8;
                const max_base_allowed: i32 = if (has_zero)
                    std.math.clamp(@divFloor(-min_mod * step - 4, 8), 0, 255)
                else
                    255;

                // Exact mathematical lower-bound pruning (zero quality loss)
                const pal_span = mod_span * step;
                if (block_span > pal_span) {
                    const excess: u64 = @intCast(block_span - pal_span);
                    const lb = (excess * excess) >> 1;
                    if (lb >= best_err) continue;
                }
                if (has_zero) {
                    const max_pal = @min(max_base_allowed * 8 + 4 + max_mod * step, 2047);
                    if (max_t > max_pal) {
                        const excess: u64 = @intCast(max_t - max_pal);
                        if (excess * excess >= best_err) continue;
                    }
                }

                const span_mid = @divTrunc((min_t - min_mod * step) + (max_t - max_mod * step), 2);
                const seeds = [_]i32{
                    std.math.clamp(@divTrunc(span_mid - 4, 8), 0, max_base_allowed),
                    std.math.clamp(@divTrunc(mean_t - 4, 8), 0, max_base_allowed),
                    std.math.clamp(@divTrunc(max_t - max_mod * step - 4, 8), 0, max_base_allowed),
                    std.math.clamp(@divTrunc(min_t - min_mod * step - 4, 8), 0, max_base_allowed),
                    max_base_allowed,
                };

                var best_local_err: u32 = std.math.maxInt(u32);
                var best_local_base: i32 = -1;
                var tested: [10]i32 = undefined;
                var tested_len: usize = 0;

                for (seeds) |b| {
                    var dup = false;
                    for (tested[0..tested_len]) |prev| {
                        if (prev == b) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    tested[tested_len] = b;
                    tested_len += 1;

                    const e = evalError16(targets_s, has_zero, b, step, table_idx);
                    if (e < best_local_err) {
                        best_local_err = e;
                        best_local_base = b;
                    }
                }

                if (best_local_base >= 0) {
                    if (best_local_err < best_err) {
                        best_err = best_local_err;
                        best_base = @intCast(best_local_base);
                        best_mult = @intCast(mult);
                        best_table = @intCast(table_idx);
                        if (best_err <= 512) {
                            computeIndices(targets_v, zero_mask, has_zero, best_base, step, best_table, &local_idx);
                            return packBlock(best_base, best_mult, best_table, &local_idx);
                        }
                    }

                    // Skip non-competitive (table, mult) pairs (>2x best error) before residual refinement.
                    if (best_local_err > best_err *| 2) continue;

                    computeIndices(targets_v, zero_mask, has_zero, best_local_base, step, table_idx, &local_idx);
                    var sum_res: i64 = 0;
                    var unclamped: i64 = 0;
                    for (0..16) |i| {
                        if (pixels[i] == 0 or pixels[i] == 255) continue;
                        sum_res += targets_arr[i] - table[local_idx[i]] * step - 4;
                        unclamped += 1;
                    }
                    const refined = if (unclamped > 0)
                        std.math.clamp(@as(i32, @intCast(@divTrunc(sum_res, unclamped * 8))), 0, max_base_allowed)
                    else
                        best_local_base;
                    const probes = [_]i32{
                        refined,
                        std.math.clamp(refined - 1, 0, max_base_allowed),
                        std.math.clamp(refined + 1, 0, max_base_allowed),
                        std.math.clamp(best_local_base - 1, 0, max_base_allowed),
                        std.math.clamp(best_local_base + 1, 0, max_base_allowed),
                    };
                    for (probes) |b| {
                        var dup = false;
                        for (tested[0..tested_len]) |prev| {
                            if (prev == b) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        tested[tested_len] = b;
                        tested_len += 1;

                        const e = evalError16(targets_s, has_zero, b, step, table_idx);
                        if (e < best_err) {
                            best_err = e;
                            best_base = @intCast(b);
                            best_mult = @intCast(mult);
                            best_table = @intCast(table_idx);
                            if (best_err <= 512) {
                                computeIndices(targets_v, zero_mask, has_zero, best_base, step, best_table, &local_idx);
                                return packBlock(best_base, best_mult, best_table, &local_idx);
                            }
                        }
                    }
                }
            }
        }
    }

    const best_step: i32 = if (best_mult == 0) 1 else @as(i32, best_mult) * 8;
    computeIndices(targets_v, zero_mask, has_zero, best_base, best_step, best_table, &local_idx);
    return packBlock(best_base, best_mult, best_table, &local_idx);
}

pub fn decodeBlock(block: *const [8]u8) [16]u8 {
    const base: i32 = block[0];
    const mult: i32 = block[1] >> 4;
    const table_idx: usize = block[1] & 0x0F;
    const table = MODIFIER_TABLE[table_idx];
    const step: i32 = if (mult == 0) 1 else mult * 8;
    const center: i32 = base * 8 + 4;

    var bits: u48 = 0;
    for (block[2..8]) |byte| bits = (bits << 8) | byte;

    var out: [16]u8 = undefined;
    for (0..16) |i| {
        const shift: u6 = @intCast(45 - i * 3);
        const mod_idx: usize = @intCast((bits >> shift) & 0x7);
        const v11 = std.math.clamp(center + table[mod_idx] * step, 0, 2047);
        out[i] = u11To8(v11);
    }
    return out;
}

pub const QualityStats = struct {
    rmse: f64,
    max_err: u8,
    zero_leaks: usize,
};

fn encodeBlockRow(
    r8: []const u8,
    out: []u8,
    width: usize,
    blocks_x: usize,
    by: usize,
) void {
    const y0 = by * 4;
    const r0_base = y0 * width;
    const r1_base = (y0 + 1) * width;
    const r2_base = (y0 + 2) * width;
    const r3_base = (y0 + 3) * width;
    var dst = by * blocks_x * BLOCK_BYTES;

    for (0..blocks_x) |bx| {
        const x0 = bx * 4;
        const w0 = std.mem.readInt(u32, r8[r0_base + x0 ..][0..4], .little);
        const w1 = std.mem.readInt(u32, r8[r1_base + x0 ..][0..4], .little);
        const w2 = std.mem.readInt(u32, r8[r2_base + x0 ..][0..4], .little);
        const w3 = std.mem.readInt(u32, r8[r3_base + x0 ..][0..4], .little);

        if ((w0 | w1 | w2 | w3) == 0) {
            @memcpy(out[dst..][0..8], &ZERO_BLOCK);
        } else if ((w0 & w1 & w2 & w3) == 0xFFFF_FFFF) {
            @memcpy(out[dst..][0..8], &FULL_BLOCK);
        } else {
            const block_px = [16]u8{
                @truncate(w0),       @truncate(w1),       @truncate(w2),       @truncate(w3),
                @truncate(w0 >> 8),  @truncate(w1 >> 8),  @truncate(w2 >> 8),  @truncate(w3 >> 8),
                @truncate(w0 >> 16), @truncate(w1 >> 16), @truncate(w2 >> 16), @truncate(w3 >> 16),
                @truncate(w0 >> 24), @truncate(w1 >> 24), @truncate(w2 >> 24), @truncate(w3 >> 24),
            };
            const enc = encodeBlock(&block_px);
            @memcpy(out[dst..][0..8], &enc);
        }
        dst += 8;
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

pub fn decodeImage(eac: []const u8, out_r8: []u8, width: usize, height: usize) !void {
    const expected_eac = checkedByteSize(width, height) catch return error.BadTextAtlas;
    const expected_pixels = std.math.mul(usize, width, height) catch return error.BadTextAtlas;
    if (eac.len != expected_eac or out_r8.len != expected_pixels) return error.BadTextAtlas;
    const blocks_x = width / 4;
    const blocks_y = height / 4;
    var src: usize = 0;
    for (0..blocks_y) |by| {
        for (0..blocks_x) |bx| {
            const dec = decodeBlock(eac[src..][0..8]);
            src += 8;
            for (0..4) |x| {
                for (0..4) |y| {
                    out_r8[(by * 4 + y) * width + (bx * 4 + x)] = dec[x * 4 + y];
                }
            }
        }
    }
}

pub fn measureQuality(orig_r8: []const u8, decoded_r8: []const u8) QualityStats {
    std.debug.assert(orig_r8.len == decoded_r8.len);
    var sq_sum: u128 = 0;
    var max_err: u8 = 0;
    var zero_leaks: usize = 0;
    for (orig_r8, decoded_r8) |a, b| {
        if (a == 0 and b != 0) zero_leaks += 1;
        const diff: u8 = if (a >= b) a - b else b - a;
        if (diff > max_err) max_err = diff;
        sq_sum += @as(u128, diff) * @as(u128, diff);
    }
    const rmse = std.math.sqrt(@as(f64, @floatFromInt(sq_sum)) / @as(f64, @floatFromInt(@max(1, orig_r8.len))));
    return .{ .rmse = rmse, .max_err = max_err, .zero_leaks = zero_leaks };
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

pub fn decompressStream(input: []const u8, output: []u8) !void {
    if (input.len < 8) return error.BadTextAtlas;
    var rest = input[0 .. input.len - 8];
    if (std.hash.Wyhash.hash(0, rest) != std.mem.readInt(u64, input[input.len - 8 ..][0..8], .little)) {
        return error.BadTextAtlas;
    }
    var dst_pos: usize = 0;
    while (rest.len != 0) {
        if (rest.len < 8) return error.BadTextAtlas;
        const packed_len = std.mem.readInt(u32, rest[0..4], .little);
        const raw_len = std.mem.readInt(u32, rest[4..8], .little);
        rest = rest[8..];
        if (packed_len > rest.len or raw_len > output.len - dst_pos) return error.BadTextAtlas;
        try lz4.decompress(rest[0..packed_len], output[dst_pos..][0..raw_len]);
        rest = rest[packed_len..];
        dst_pos += raw_len;
    }
    if (dst_pos != output.len) return error.BadTextAtlas;
}

test "EAC R11 zero, full, flat, and antialiased edge blocks preserve exact zeros" {
    const zero_in = [_]u8{0} ** 16;
    const zero_blk = encodeBlock(&zero_in);
    try std.testing.expectEqualSlices(u8, &ZERO_BLOCK, &zero_blk);
    try std.testing.expectEqualSlices(u8, &zero_in, &decodeBlock(&zero_blk));

    const full_in = [_]u8{255} ** 16;
    const full_blk = encodeBlock(&full_in);
    try std.testing.expectEqualSlices(u8, &FULL_BLOCK, &full_blk);
    try std.testing.expectEqualSlices(u8, &full_in, &decodeBlock(&full_blk));

    const edge_in = [16]u8{
        0, 0,   0,   0,
        0, 32,  140, 220,
        0, 96,  255, 255,
        0, 180, 255, 255,
    };
    const edge_dec = decodeBlock(&encodeBlock(&edge_in));
    for (edge_in, edge_dec) |a, b| {
        if (a == 0) try std.testing.expectEqual(@as(u8, 0), b);
        const diff = if (a >= b) a - b else b - a;
        try std.testing.expect(diff <= 8);
    }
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
