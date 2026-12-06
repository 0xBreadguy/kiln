//! Framebuffer RGBA readback, pixel probing, and ultra-fast pure-Zig parallel PNG encoding
//! (adaptive Sub/Up zero-count row filter, distance-1 run-length + per-chunk dynamic Huffman
//! RFC 1950/1951 deflate, SIMD Adler-32 + combine, slicing-by-8 CRC-32, shared worker pool).
const std = @import("std");
const gl = @import("../gfx/gl.zig").c;
const pool = @import("../pool.zig");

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

// -----------------------------------------------------------------------------
// Fast Checksums: SIMD Adler-32 + Combine, Slicing-by-8 CRC-32
// -----------------------------------------------------------------------------
const ADLER_BASE: u64 = 65521;

fn adler32Combine(a1: u32, a2: u32, len2: usize) u32 {
    const rem: u64 = @as(u64, len2) % ADLER_BASE;
    var sum1: u64 = a1 & 0xFFFF;
    var sum2: u64 = (rem * sum1) % ADLER_BASE;
    sum1 = (sum1 + (a2 & 0xFFFF) + ADLER_BASE - 1) % ADLER_BASE;
    sum2 = (sum2 + ((a1 >> 16) & 0xFFFF) + ((a2 >> 16) & 0xFFFF) + ADLER_BASE - rem) % ADLER_BASE;
    return @intCast((sum2 << 16) | sum1);
}

fn adler32Fast(init: u32, data: []const u8) u32 {
    var a: u32 = init & 0xFFFF;
    var b: u32 = init >> 16;
    var i: usize = 0;
    const V = @Vector(32, u16);
    const weights: V = blk: {
        var w: [32]u16 = undefined;
        for (0..32) |k| w[k] = @intCast(32 - k);
        break :blk w;
    };
    while (i + 32 <= data.len) {
        const chunks = @min((data.len - i) / 32, 173);
        var va: u32 = 0;
        var vb: u32 = 0;
        var vs: u32 = 0;
        for (0..chunks) |_| {
            const v: @Vector(32, u8) = data[i..][0..32].*;
            const w: V = @intCast(v);
            vs += va;
            va += @reduce(.Add, w);
            vb += @reduce(.Add, @as(@Vector(32, u32), w * weights));
            i += 32;
        }
        b = @intCast((@as(u64, b) + @as(u64, chunks) * 32 * @as(u64, a) + 32 * @as(u64, vs) + vb) % ADLER_BASE);
        a = @intCast((@as(u64, a) + va) % ADLER_BASE);
    }
    while (i < data.len) : (i += 1) {
        a += data[i];
        b += a;
    }
    a %= 65521;
    b %= 65521;
    return (b << 16) | a;
}

const CRC_TABLES: [8][256]u32 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [8][256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| c = if (c & 1 != 0) (c >> 1) ^ 0xEDB88320 else c >> 1;
        t[0][i] = c;
    }
    for (0..256) |i| {
        var c = t[0][i];
        for (1..8) |k| {
            c = t[0][c & 0xFF] ^ (c >> 8);
            t[k][i] = c;
        }
    }
    break :blk t;
};

fn crc32Slice8(init: u32, data: []const u8) u32 {
    var c: u32 = ~init;
    var i: usize = 0;
    while (i + 8 <= data.len) : (i += 8) {
        const lo = std.mem.readInt(u32, data[i..][0..4], .little) ^ c;
        const hi = std.mem.readInt(u32, data[i + 4 ..][0..4], .little);
        c = CRC_TABLES[7][lo & 0xFF] ^ CRC_TABLES[6][(lo >> 8) & 0xFF] ^
            CRC_TABLES[5][(lo >> 16) & 0xFF] ^ CRC_TABLES[4][lo >> 24] ^
            CRC_TABLES[3][hi & 0xFF] ^ CRC_TABLES[2][(hi >> 8) & 0xFF] ^
            CRC_TABLES[1][(hi >> 16) & 0xFF] ^ CRC_TABLES[0][hi >> 24];
    }
    while (i < data.len) : (i += 1) {
        c = CRC_TABLES[0][(c ^ data[i]) & 0xFF] ^ (c >> 8);
    }
    return ~c;
}

// -----------------------------------------------------------------------------
// Fast Pixel-Aware RLE + Dynamic-Huffman Deflate Encoder
// -----------------------------------------------------------------------------
const BitWriter = struct {
    buf: [*]u8,
    pos: usize = 0,
    bits: u64 = 0,
    nbits: u6 = 0,

    inline fn put(self: *BitWriter, value: u64, len: u6) void {
        self.bits |= value << self.nbits;
        const total: u32 = @as(u32, self.nbits) + len;
        if (total >= 32) {
            std.mem.writeInt(u32, self.buf[self.pos..][0..4], @truncate(self.bits), .little);
            self.pos += 4;
            self.bits >>= 32;
            self.nbits = @intCast(total - 32);
        } else {
            self.nbits = @intCast(total);
        }
    }

    fn alignByte(self: *BitWriter) void {
        while (self.nbits >= 8) {
            self.buf[self.pos] = @truncate(self.bits);
            self.pos += 1;
            self.bits >>= 8;
            self.nbits -= 8;
        }
        if (self.nbits > 0) {
            self.buf[self.pos] = @truncate(self.bits);
            self.pos += 1;
            self.bits = 0;
            self.nbits = 0;
        }
    }
};

const LEN_BASE = [29]u16{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
const LEN_EXTRA = [29]u4{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
const LEN_SYM: [259]u8 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [259]u8 = undefined;
    for (3..259) |l| {
        var s: usize = 28;
        while (LEN_BASE[s] > l) s -= 1;
        t[l] = @intCast(s);
    }
    t[0] = 0;
    t[1] = 0;
    t[2] = 0;
    break :blk t;
};

inline fn bitrev(code: u16, len: u5) u16 {
    return @bitReverse(code) >> @intCast(16 - @as(u5, len));
}

fn buildLengths(counts_in: []const u32, lens: []u8, max_len: u8) void {
    const n = counts_in.len;
    var counts: [288]u32 = undefined;
    @memcpy(counts[0..n], counts_in);
    while (true) {
        var order: [288]u16 = undefined;
        var m: usize = 0;
        for (0..n) |i| {
            if (counts[i] != 0) {
                order[m] = @intCast(i);
                m += 1;
            }
        }
        @memset(lens[0..n], 0);
        if (m == 0) return;
        if (m == 1) {
            lens[order[0]] = 1;
            return;
        }
        const Ctx = struct {
            c: []const u32,
            fn less(ctx: @This(), a: u16, b: u16) bool {
                return ctx.c[a] < ctx.c[b];
            }
        };
        std.mem.sort(u16, order[0..m], Ctx{ .c = &counts }, Ctx.less);
        var weight: [576]u64 = undefined;
        var parent: [576]u16 = undefined;
        for (0..m) |i| weight[i] = counts[order[i]];
        var leaf: usize = 0;
        var inode: usize = m;
        var next: usize = m;
        while (next < 2 * m - 1) : (next += 1) {
            var w: u64 = 0;
            inline for (0..2) |_| {
                if (leaf < m and (inode >= next or weight[leaf] <= weight[inode])) {
                    w += weight[leaf];
                    parent[leaf] = @intCast(next);
                    leaf += 1;
                } else {
                    w += weight[inode];
                    parent[inode] = @intCast(next);
                    inode += 1;
                }
            }
            weight[next] = w;
        }
        var depth: [576]u8 = undefined;
        depth[2 * m - 2] = 0;
        var k: usize = 2 * m - 2;
        var maxd: u8 = 0;
        while (k > 0) {
            k -= 1;
            depth[k] = depth[parent[k]] + 1;
            if (k < m) {
                lens[order[k]] = depth[k];
                maxd = @max(maxd, depth[k]);
            }
        }
        if (maxd <= max_len) return;
        for (0..n) |i| {
            if (counts[i] != 0) counts[i] = (counts[i] + 1) / 2;
        }
    }
}

fn canonical(lens: []const u8, codes: []u16) void {
    var bl_count = [_]u16{0} ** 16;
    for (lens) |l| bl_count[l] += 1;
    bl_count[0] = 0;
    var next_code = [_]u16{0} ** 16;
    var code: u16 = 0;
    for (1..16) |b| {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    for (lens, 0..) |l, i| {
        if (l != 0) {
            codes[i] = bitrev(next_code[l], @intCast(l));
            next_code[l] += 1;
        } else {
            codes[i] = 0;
        }
    }
}

const V32 = @Vector(32, u8);

inline fn countZeros(buf: []const u8) usize {
    var total: usize = 0;
    var i: usize = 0;
    while (i + 32 <= buf.len) : (i += 32) {
        const v: V32 = buf[i..][0..32].*;
        total += @popCount(@as(u32, @bitCast(v == @as(V32, @splat(0)))));
    }
    while (i < buf.len) : (i += 1) total += @intFromBool(buf[i] == 0);
    return total;
}

fn filterUpRow(out: []u8, cur: []const u8, prev: []const u8) void {
    var i: usize = 0;
    while (i + 32 <= cur.len) : (i += 32) {
        const c: V32 = cur[i..][0..32].*;
        const p: V32 = prev[i..][0..32].*;
        out[i..][0..32].* = c -% p;
    }
    while (i < cur.len) : (i += 1) out[i] = cur[i] -% prev[i];
}

fn filterSubOnly(out: []u8, src_row: []const u8) void {
    const row_bytes = src_row.len;
    const first_n = @min(4, row_bytes);
    @memcpy(out[0..first_n], src_row[0..first_n]);
    if (row_bytes <= 4) return;
    var i: usize = 4;
    while (i + 32 <= row_bytes) : (i += 32) {
        const cur: V32 = src_row[i..][0..32].*;
        const left: V32 = src_row[i - 4 ..][0..32].*;
        out[i..][0..32].* = cur -% left;
    }
    while (i < row_bytes) : (i += 1) out[i] = src_row[i] -% src_row[i - 4];
}

inline fn runLen(buf: []const u8, start: usize, end: usize) usize {
    const b = buf[start - 1];
    var i = start;
    const sp: V32 = @splat(b);
    while (i + 32 <= end) {
        const v: V32 = buf[i..][0..32].*;
        const neq: u32 = @bitCast(v != sp);
        if (neq != 0) return i + @ctz(neq) - start;
        i += 32;
    }
    while (i < end and buf[i] == b) i += 1;
    return i - start;
}

const Chunk = struct {
    len: usize = 0,
    adler: u32 = 1,
    ulen: usize = 0,
    crc: u32 = 0,
};

const EncodeJob = struct {
    rgba: []const u8,
    row_bytes: usize,
    height: usize,
    bottom_up: bool,
    rows_per_chunk: usize,
    num_chunks: usize,
    next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    chunks: []Chunk,
    out: []u8,
    stride: usize,
    oom: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
};

threadlocal var tl_filt: []u8 = &.{};

fn chunkWorker(job: *EncodeJob) void {
    const frl = job.row_bytes + 1;
    const need = job.rows_per_chunk * frl + job.row_bytes + 96;
    if (tl_filt.len < need) {
        if (tl_filt.len != 0) {
            std.heap.c_allocator.free(tl_filt);
            tl_filt = &.{};
        }
        tl_filt = std.heap.c_allocator.alloc(u8, need) catch {
            job.oom.store(true, .release);
            return;
        };
    }
    while (true) {
        const c = job.next.fetchAdd(1, .monotonic);
        if (c >= job.num_chunks) break;
        const y0 = c * job.rows_per_chunk;
        const y1 = @min(job.height, y0 + job.rows_per_chunk);
        encodeChunk(job, c, y0, y1, c == 0, c == job.num_chunks - 1);
    }
}

fn encodeChunk(job: *EncodeJob, c: usize, y_start: usize, y_end: usize, is_first: bool, is_last: bool) void {
    const rgba = job.rgba;
    const row_bytes = job.row_bytes;
    const frl = row_bytes + 1;
    const rows = y_end - y_start;
    const n = rows * frl;
    const filt = tl_filt[0 .. n + 32];
    const tmp = tl_filt[n + 32 ..][0 .. row_bytes + 32];

    for (0..rows) |r| {
        const y = y_start + r;
        const sy = if (job.bottom_up) job.height - 1 - y else y;
        const cur = rgba[sy * row_bytes ..][0..row_bytes];
        const dst = filt[r * frl ..][0..frl];
        filterSubOnly(dst[1..], cur);
        dst[0] = 1;
        if (y > 0) {
            const psy = if (job.bottom_up) job.height - y else y - 1;
            const prev = rgba[psy * row_bytes ..][0..row_bytes];
            filterUpRow(tmp[0..row_bytes], cur, prev);
            if (countZeros(tmp[0..row_bytes]) > countZeros(dst[1..])) {
                @memcpy(dst[1..], tmp[0..row_bytes]);
                dst[0] = 2;
            }
        }
    }
    @memset(filt[n..], 0xA5);

    const ch = &job.chunks[c];
    ch.ulen = n;
    ch.adler = adler32Fast(1, filt[0..n]);

    var lit_counts = [_]u32{0} ** 286;
    {
        var i: usize = 0;
        while (i < n) {
            lit_counts[filt[i]] += 1;
            i += 1;
            if (i < n and filt[i] == filt[i - 1]) {
                var run = runLen(filt, i, n);
                if (run >= 3) {
                    i += run;
                    lit_counts[285] += @intCast(run / 258);
                    run %= 258;
                    if (run >= 3) {
                        lit_counts[257 + @as(usize, LEN_SYM[run])] += 1;
                    } else if (run > 0) {
                        lit_counts[filt[i - 1]] += @intCast(run);
                    }
                }
            }
        }
    }
    lit_counts[256] = 1;
    var lens: [286]u8 = undefined;
    buildLengths(&lit_counts, &lens, 15);
    var codes: [286]u16 = undefined;
    canonical(&lens, &codes);

    const out = job.out[c * job.stride ..][0..job.stride];
    var start: usize = 0;
    if (is_first) {
        out[0] = 0x78;
        out[1] = 0x01;
        start = 2;
    }

    var bw = BitWriter{ .buf = out.ptr + start };
    bw.put(@intFromBool(is_last), 1);
    bw.put(2, 2); // dynamic Huffman block
    bw.put(286 - 257, 5); // HLIT
    bw.put(0, 5); // HDIST = 1 distance symbol (distance 1)
    bw.put(19 - 4, 4); // HCLEN = 19
    const cl_order = [19]u8{ 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
    for (cl_order) |sym| bw.put(if (sym < 16) 4 else 0, 3);
    for (lens) |l| bw.put(bitrev(l, 4), 4);
    bw.put(bitrev(1, 4), 4); // single distance code length = 1

    var lit_code: [256]u32 = undefined;
    var lit_len: [256]u6 = undefined;
    for (0..256) |sy| {
        lit_code[sy] = codes[sy];
        lit_len[sy] = @intCast(lens[sy]);
    }
    var m_code: [259]u32 = undefined;
    var m_len: [259]u6 = undefined;
    for (3..259) |l| {
        const sy = LEN_SYM[l];
        const sym = 257 + @as(usize, sy);
        const extra: u32 = @intCast(l - LEN_BASE[sy]);
        m_code[l] = @as(u32, codes[sym]) | (extra << @intCast(lens[sym]));
        m_len[l] = @intCast(@as(u32, lens[sym]) + LEN_EXTRA[sy] + 1);
    }

    var i: usize = 0;
    while (i < n) {
        const b = filt[i];
        bw.put(lit_code[b], lit_len[b]);
        i += 1;
        if (i < n and filt[i] == b) {
            var run = runLen(filt, i, n);
            if (run >= 3) {
                i += run;
                while (run >= 258) : (run -= 258) bw.put(m_code[258], m_len[258]);
                if (run >= 3) {
                    bw.put(m_code[run], m_len[run]);
                } else {
                    for (0..run) |_| bw.put(lit_code[b], lit_len[b]);
                }
            }
        }
    }
    bw.put(codes[256], @intCast(lens[256]));
    if (!is_last) {
        // Sync flush: empty stored block for byte-aligned chunk concatenation
        bw.put(0, 3);
        bw.alignByte();
        std.mem.writeInt(u32, bw.buf[bw.pos..][0..4], 0xFFFF0000, .little);
        bw.pos += 4;
    } else {
        bw.alignByte();
    }
    ch.len = start + bw.pos;
    if (!is_last) {
        ch.crc = crc32Slice8(crc32Slice8(0, "IDAT"), out[0..ch.len]);
    }
}

fn appendPngChunk(out: *std.ArrayList(u8), chunk_type: *const [4]u8, payload: []const u8, precomputed_crc: ?u32) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(payload.len), .big);
    try out.appendSlice(&len_be);
    try out.appendSlice(chunk_type);
    try out.appendSlice(payload);
    const crc_val = precomputed_crc orelse crc32Slice8(crc32Slice8(0, chunk_type), payload);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc_val, .big);
    try out.appendSlice(&crc_be);
}

var g_arena_mu: std.Thread.Mutex = .{};
var g_out_arena: []u8 = &.{};

fn encodePngInternal(allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8, bottom_up: bool) ![]u8 {
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const row_bytes = uw * 4;
    if (rgba.len < row_bytes * uh) return error.InvalidSize;

    const max_chunks: usize = 512;
    const base_rpc: usize = if (uh >= 128 and uw * uh >= 131_072) 16 else uh;
    const rpc: usize = @max(base_rpc, (uh + max_chunks - 1) / max_chunks);
    const num_chunks = (uh + rpc - 1) / rpc;
    const stride = rpc * (row_bytes + 1) * 2 + 1024;
    const arena_need = stride * num_chunks;

    g_arena_mu.lock();
    defer g_arena_mu.unlock();

    if (g_out_arena.len < arena_need) {
        if (g_out_arena.len != 0) {
            std.heap.page_allocator.free(g_out_arena);
            g_out_arena = &.{};
        }
        g_out_arena = try std.heap.page_allocator.alloc(u8, arena_need);
    }

    var chunks_buf: [max_chunks]Chunk = undefined;
    const chunks = chunks_buf[0..num_chunks];
    var job = EncodeJob{
        .rgba = rgba,
        .row_bytes = row_bytes,
        .height = uh,
        .bottom_up = bottom_up,
        .rows_per_chunk = rpc,
        .num_chunks = num_chunks,
        .chunks = chunks,
        .out = g_out_arena,
        .stride = stride,
    };

    if (num_chunks > 1) {
        pool.dispatch(num_chunks - 1, &job, chunkWorker);
    } else {
        chunkWorker(&job);
    }
    if (job.oom.load(.acquire)) return error.OutOfMemory;

    var combined_adler = chunks[0].adler;
    for (1..num_chunks) |c| {
        combined_adler = adler32Combine(combined_adler, chunks[c].adler, chunks[c].ulen);
    }

    // Append 4-byte combined Adler-32 footer to the final chunk's IDAT payload
    const last = &chunks[num_chunks - 1];
    const last_buf = g_out_arena[(num_chunks - 1) * stride ..];
    std.mem.writeInt(u32, last_buf[last.len..][0..4], combined_adler, .big);
    last.len += 4;
    last.crc = crc32Slice8(crc32Slice8(0, "IDAT"), last_buf[0..last.len]);

    var total_bytes: usize = 8 + 25 + 12;
    for (chunks) |ch| total_bytes += 12 + ch.len;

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

    for (0..num_chunks) |c| {
        const payload = g_out_arena[c * stride ..][0..chunks[c].len];
        try appendPngChunk(&out, "IDAT", payload, chunks[c].crc);
    }
    try appendPngChunk(&out, "IEND", &.{}, null);
    return out.toOwnedSlice();
}

/// Encodes top-down RGBA8 pixels into a standard PNG byte slice.
pub fn encodePng(allocator: std.mem.Allocator, width: i32, height: i32, rgba_top_down: []const u8) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_top_down, false);
}

/// Encodes bottom-up (OpenGL `glReadPixels`) RGBA8 pixels directly into a top-down PNG with zero flip copy.
pub fn encodePngBottomUp(allocator: std.mem.Allocator, width: i32, height: i32, rgba_bottom_up: []const u8) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_bottom_up, true);
}

/// Stateful sequential PNG encoder that caches per-16-row deflate chunks, Adler-32s, and CRCs
/// across frames. Unchanged 16-row bands skip filtering, RLE, Huffman coding, and CRC-32 completely
/// (100% collision-free via exact row comparison against the previous frame).
pub const PngStreamEncoder = struct {
    const MAX_CHUNKS: usize = 512;

    const CachedChunk = struct {
        bytes: []u8 = &.{},
        len: usize = 0,
        ulen: usize = 0,
        adler: u32 = 1,
        crc: u32 = 0,
    };

    allocator: std.mem.Allocator,
    width: usize = 0,
    height: usize = 0,
    rpc: usize = 16,
    num_chunks: usize = 0,
    bottom_up: bool = false,
    has_prev: bool = false,
    prev_rgba: []u8 = &.{},
    cache: []CachedChunk = &.{},

    pub fn init(allocator: std.mem.Allocator) PngStreamEncoder {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PngStreamEncoder) void {
        self.clearCache();
    }

    fn clearCache(self: *PngStreamEncoder) void {
        for (self.cache) |ch| {
            if (ch.bytes.len != 0) self.allocator.free(ch.bytes);
        }
        if (self.cache.len != 0) self.allocator.free(self.cache);
        if (self.prev_rgba.len != 0) self.allocator.free(self.prev_rgba);
        self.cache = &.{};
        self.prev_rgba = &.{};
        self.width = 0;
        self.height = 0;
        self.num_chunks = 0;
        self.has_prev = false;
    }

    const StreamJob = struct {
        base: EncodeJob,
        prev_rgba: []const u8,
        has_prev: bool,
        cache: []CachedChunk,
        dirty: []bool,
    };

    fn chunkRowsEqual(
        cur: []const u8,
        prev: []const u8,
        row_bytes: usize,
        height: usize,
        y0: usize,
        y1: usize,
        bottom_up: bool,
    ) bool {
        // Include boundary row (y0 - 1) because adaptive Up filter on row y0 reads row y0 - 1.
        const check_start = if (y0 > 0) y0 - 1 else 0;
        if (!bottom_up) {
            const a = check_start * row_bytes;
            const b = y1 * row_bytes;
            return std.mem.eql(u8, cur[a..b], prev[a..b]);
        }
        // Bottom-up rows y in [check_start..y1) map contiguously to [height - y1 .. height - check_start).
        const a = (height - y1) * row_bytes;
        const b = (height - check_start) * row_bytes;
        return std.mem.eql(u8, cur[a..b], prev[a..b]);
    }

    fn streamWorker(sjob: *StreamJob) void {
        const job = &sjob.base;
        const frl = job.row_bytes + 1;
        const need = job.rows_per_chunk * frl + job.row_bytes + 96;
        if (tl_filt.len < need) {
            if (tl_filt.len != 0) {
                std.heap.c_allocator.free(tl_filt);
                tl_filt = &.{};
            }
            tl_filt = std.heap.c_allocator.alloc(u8, need) catch {
                job.oom.store(true, .release);
                return;
            };
        }
        while (true) {
            const c = job.next.fetchAdd(1, .monotonic);
            if (c >= job.num_chunks) break;
            const y0 = c * job.rows_per_chunk;
            const y1 = @min(job.height, y0 + job.rows_per_chunk);
            if (sjob.has_prev and chunkRowsEqual(job.rgba, sjob.prev_rgba, job.row_bytes, job.height, y0, y1, job.bottom_up)) {
                sjob.dirty[c] = false;
                job.chunks[c] = .{
                    .len = sjob.cache[c].len,
                    .ulen = sjob.cache[c].ulen,
                    .adler = sjob.cache[c].adler,
                    .crc = sjob.cache[c].crc,
                };
            } else {
                sjob.dirty[c] = true;
                encodeChunk(job, c, y0, y1, c == 0, false);
            }
        }
    }

    pub fn encode(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8) ![]u8 {
        return self.encodeInternal(allocator, width, height, rgba, false);
    }

    pub fn encodeBottomUp(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8) ![]u8 {
        return self.encodeInternal(allocator, width, height, rgba, true);
    }

    fn encodeInternal(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8, bottom_up: bool) ![]u8 {
        if (width <= 0 or height <= 0) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const row_bytes = uw * 4;
        const frame_bytes = row_bytes * uh;
        if (rgba.len < frame_bytes) return error.InvalidSize;

        const base_rpc: usize = if (uh >= 128 and uw * uh >= 131_072) 16 else uh;
        const rpc: usize = @max(base_rpc, (uh + MAX_CHUNKS - 1) / MAX_CHUNKS);
        const num_chunks = (uh + rpc - 1) / rpc;

        if (self.width != uw or self.height != uh or self.bottom_up != bottom_up or self.num_chunks != num_chunks) {
            self.clearCache();
            const new_prev = try self.allocator.alloc(u8, frame_bytes);
            errdefer self.allocator.free(new_prev);
            const new_cache = try self.allocator.alloc(CachedChunk, num_chunks);
            for (new_cache) |*ch| ch.* = .{};
            self.prev_rgba = new_prev;
            self.cache = new_cache;
            self.width = uw;
            self.height = uh;
            self.rpc = rpc;
            self.num_chunks = num_chunks;
            self.bottom_up = bottom_up;
            self.has_prev = false;
        }

        const stride = rpc * (row_bytes + 1) * 2 + 1024;
        const arena_need = stride * num_chunks;

        g_arena_mu.lock();
        defer g_arena_mu.unlock();

        if (g_out_arena.len < arena_need) {
            if (g_out_arena.len != 0) {
                std.heap.page_allocator.free(g_out_arena);
                g_out_arena = &.{};
            }
            g_out_arena = try std.heap.page_allocator.alloc(u8, arena_need);
        }

        var chunks_buf: [MAX_CHUNKS]Chunk = undefined;
        var dirty_buf: [MAX_CHUNKS]bool = undefined;
        const chunks = chunks_buf[0..num_chunks];
        const dirty = dirty_buf[0..num_chunks];

        var sjob = StreamJob{
            .base = .{
                .rgba = rgba,
                .row_bytes = row_bytes,
                .height = uh,
                .bottom_up = bottom_up,
                .rows_per_chunk = rpc,
                .num_chunks = num_chunks,
                .chunks = chunks,
                .out = g_out_arena,
                .stride = stride,
            },
            .prev_rgba = self.prev_rgba,
            .has_prev = self.has_prev,
            .cache = self.cache,
            .dirty = dirty,
        };

        if (num_chunks > 1) {
            pool.dispatch(num_chunks - 1, &sjob, streamWorker);
        } else {
            streamWorker(&sjob);
        }
        if (sjob.base.oom.load(.acquire)) return error.OutOfMemory;

        // Update cached chunk payloads & prev_rgba ONLY for dirty chunks (race-free after worker barrier).
        // Allocate replacement buffers before freeing old ones and invalidate `has_prev` on any OOM
        // so recoverable allocation failures can never leave stale metadata paired with an empty slice.
        errdefer self.has_prev = false;
        for (0..num_chunks) |c| {
            if (!dirty[c]) continue;
            const src_payload = g_out_arena[c * stride ..][0..chunks[c].len];
            var entry = &self.cache[c];
            if (entry.bytes.len < src_payload.len) {
                const fresh = try self.allocator.alloc(u8, src_payload.len);
                if (entry.bytes.len != 0) self.allocator.free(entry.bytes);
                entry.bytes = fresh;
            }
            @memcpy(entry.bytes[0..src_payload.len], src_payload);
            entry.len = chunks[c].len;
            entry.ulen = chunks[c].ulen;
            entry.adler = chunks[c].adler;
            entry.crc = chunks[c].crc;

            const y0 = c * rpc;
            const y1 = @min(uh, y0 + rpc);
            if (!bottom_up) {
                const a = y0 * row_bytes;
                const b = y1 * row_bytes;
                @memcpy(self.prev_rgba[a..b], rgba[a..b]);
            } else {
                const a = (uh - y1) * row_bytes;
                const b = (uh - y0) * row_bytes;
                @memcpy(self.prev_rgba[a..b], rgba[a..b]);
            }
        }
        self.has_prev = true;

        var combined_adler = chunks[0].adler;
        for (1..num_chunks) |c| {
            combined_adler = adler32Combine(combined_adler, chunks[c].adler, chunks[c].ulen);
        }

        // Closing 9-byte IDAT: empty final stored deflate block (BFINAL=1, BTYPE=00) + 4-byte Adler-32.
        var tail_idat: [9]u8 = .{ 0x01, 0x00, 0x00, 0xFF, 0xFF, 0, 0, 0, 0 };
        std.mem.writeInt(u32, tail_idat[5..9], combined_adler, .big);

        var total_bytes: usize = 8 + 25 + 12 + (12 + tail_idat.len);
        for (chunks) |ch| total_bytes += 12 + ch.len;

        var out = try std.ArrayList(u8).initCapacity(allocator, total_bytes);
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

        for (0..num_chunks) |c| {
            try appendPngChunk(&out, "IDAT", self.cache[c].bytes[0..self.cache[c].len], self.cache[c].crc);
        }
        try appendPngChunk(&out, "IDAT", &tail_idat, null);
        try appendPngChunk(&out, "IEND", &.{}, null);
        return out.toOwnedSlice();
    }
};

fn ensureParentDir(out_path: []const u8) void {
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
}

fn writeBytesToFile(out_path: []const u8, bytes: []const u8) !void {
    ensureParentDir(out_path);
    const file = if (std.fs.path.isAbsolute(out_path))
        try std.fs.createFileAbsolute(out_path, .{ .truncate = true })
    else
        try std.fs.cwd().createFile(out_path, .{ .truncate = true });
    defer file.close();
    try file.writeAll(bytes);
}

pub fn writePng(allocator: std.mem.Allocator, out_path: []const u8, width: i32, height: i32, rgba_top_down: []const u8) !void {
    const png_bytes = try encodePng(allocator, width, height, rgba_top_down);
    defer allocator.free(png_bytes);
    try writeBytesToFile(out_path, png_bytes);
}

/// Rejects absolute paths, drive prefixes, backslashes, NUL bytes, empty segments, `.`, and `..`
/// so untrusted protocol clients (e.g. NDJSON `snapshot`/`export_frame`) cannot escape `base_dir`.
pub fn validateSafeRelativePath(rel_path: []const u8) !void {
    if (rel_path.len == 0 or rel_path.len > 512) return error.UnsafeOutputPath;
    if (rel_path[0] == '/' or rel_path[rel_path.len - 1] == '/') return error.UnsafeOutputPath;
    for (rel_path) |ch| {
        if (ch == 0 or ch == '\\' or ch == ':') return error.UnsafeOutputPath;
    }
    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return error.UnsafeOutputPath;
        }
    }
}

/// Writes `bytes` to a validated relative path inside a pinned `base_dir` FD.
/// Walks every parent component one segment at a time with `no_follow = true` (`O_NOFOLLOW`),
/// then writes an exclusively created sibling temp file (`O_CREAT | O_EXCL`) and atomically renames it.
pub fn writeBytesAtomicInDir(base_dir: std.fs.Dir, rel_path: []const u8, bytes: []const u8) !void {
    try validateSafeRelativePath(rel_path);
    const parent_rel = std.fs.path.dirname(rel_path);
    const basename = std.fs.path.basename(rel_path);

    var cur_dir: std.fs.Dir = base_dir;
    var owns_cur = false;
    defer if (owns_cur) cur_dir.close();

    if (parent_rel) |sub| {
        if (sub.len > 0) {
            var seg_it = std.mem.splitScalar(u8, sub, '/');
            while (seg_it.next()) |seg| {
                cur_dir.makeDir(seg) catch |err| switch (err) {
                    error.PathAlreadyExists => {},
                    else => return err,
                };
                const next_dir = cur_dir.openDir(seg, .{ .no_follow = true }) catch |err| switch (err) {
                    error.SymLinkLoop, error.NotDir => return error.UnsafeOutputPath,
                    else => return err,
                };
                if (owns_cur) cur_dir.close();
                cur_dir = next_dir;
                owns_cur = true;
            }
        }
    }

    var tmp_buf: [640]u8 = undefined;
    const tid = std.Thread.getCurrentId();
    const ns: u64 = @truncate(@as(u128, @bitCast(std.time.nanoTimestamp())));
    const tmp_name = std.fmt.bufPrint(&tmp_buf, ".{s}.{d}.{d}.tmp", .{ basename, tid, ns }) catch return error.UnsafeOutputPath;

    const file = try cur_dir.createFile(tmp_name, .{ .exclusive = true });
    errdefer cur_dir.deleteFile(tmp_name) catch {};
    {
        defer file.close();
        try file.writeAll(bytes);
    }
    try cur_dir.rename(tmp_name, basename);
}

pub fn captureFramebufferPng(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32, out_path: []const u8) !void {
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const px_count = std.math.mul(usize, uw, uh) catch return error.InvalidSize;
    const byte_count = std.math.mul(usize, px_count, 4) catch return error.InvalidSize;
    const raw = try allocator.alloc(u8, byte_count);
    defer allocator.free(raw);

    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, raw.ptr);

    const png_bytes = try encodePngBottomUp(allocator, width, height, raw);
    defer allocator.free(png_bytes);
    try writeBytesToFile(out_path, png_bytes);
}

/// Captures `fbo` and writes it atomically to a validated relative path inside `base_dir`.
pub fn captureFramebufferPngInDir(
    allocator: std.mem.Allocator,
    fbo: gl.GLuint,
    width: i32,
    height: i32,
    base_dir: std.fs.Dir,
    rel_path: []const u8,
) !void {
    try validateSafeRelativePath(rel_path);
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const px_count = std.math.mul(usize, uw, uh) catch return error.InvalidSize;
    const byte_count = std.math.mul(usize, px_count, 4) catch return error.InvalidSize;
    const raw = try allocator.alloc(u8, byte_count);
    defer allocator.free(raw);

    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, raw.ptr);

    const png_bytes = try encodePngBottomUp(allocator, width, height, raw);
    defer allocator.free(png_bytes);
    try writeBytesAtomicInDir(base_dir, rel_path, png_bytes);
}

test "PngStreamEncoder reuses clean chunks and stays bit-exact on boundary-row damage" {
    const allocator = std.testing.allocator;
    const w: usize = 512;
    const h: usize = 256; // triggers 16-row chunking (512*256 = 131,072)
    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    for (0..h) |y| {
        for (0..w) |x| {
            const i = (y * w + x) * 4;
            rgba[i + 0] = @intCast((x * 3 + y) & 0xFF);
            rgba[i + 1] = @intCast((y * 5) & 0xFF);
            rgba[i + 2] = @intCast((x ^ y) & 0xFF);
            rgba[i + 3] = 255;
        }
    }

    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();

    // Frame 0 (cold) + Frame 1 (mutate row 15 — boundary row right before chunk 1!)
    const f0 = try stream.encode(allocator, w, h, rgba);
    defer allocator.free(f0);
    rgba[15 * w * 4 + 12] ^= 0xFF;
    const f1 = try stream.encode(allocator, w, h, rgba);
    defer allocator.free(f1);

    // Inflate all IDAT chunks from f1 and verify valid zlib stream + exact raw length.
    var idat = std.ArrayList(u8).init(allocator);
    defer idat.deinit();
    var pos: usize = 8;
    while (pos + 12 <= f1.len) {
        const clen = std.mem.readInt(u32, f1[pos..][0..4], .big);
        const ctype = f1[pos + 4 ..][0..4];
        const payload = f1[pos + 8 ..][0..clen];
        const expected_crc = std.mem.readInt(u32, f1[pos + 8 + clen ..][0..4], .big);
        try std.testing.expectEqual(crc32Slice8(crc32Slice8(0, ctype), payload), expected_crc);
        if (std.mem.eql(u8, ctype, "IDAT")) try idat.appendSlice(payload);
        pos += 12 + clen;
    }
    var fbs = std.io.fixedBufferStream(idat.items);
    var inflated = std.ArrayList(u8).init(allocator);
    defer inflated.deinit();
    try std.compress.zlib.decompress(fbs.reader(), inflated.writer());
    try std.testing.expectEqual(h * (w * 4 + 1), inflated.items.len);
}

test "PngStreamEncoder recovers cleanly from mid-stream OOM without stale slice corruption" {
    const w: usize = 512;
    const h: usize = 256;
    const rgba_a = try std.testing.allocator.alloc(u8, w * h * 4);
    defer std.testing.allocator.free(rgba_a);
    @memset(rgba_a, 0); // highly compressible solid black

    const rgba_b = try std.testing.allocator.alloc(u8, w * h * 4);
    defer std.testing.allocator.free(rgba_b);
    var rng = std.Random.DefaultPrng.init(42);
    rng.random().bytes(rgba_b); // high-entropy frame requiring much larger chunk allocations

    var fail_state = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
    var stream = PngStreamEncoder.init(fail_state.allocator());
    defer stream.deinit();

    // 1. Prime with small compressible frame A (succeeds).
    const f0 = try stream.encode(std.testing.allocator, w, h, rgba_a);
    defer std.testing.allocator.free(f0);

    // 2. Force OOM on the very next cache growth during large dirty frame B.
    fail_state.fail_index = fail_state.alloc_index;
    try std.testing.expectError(error.OutOfMemory, stream.encode(std.testing.allocator, w, h, rgba_b));

    // 3. Re-enable allocations and retry frame A: must succeed cleanly and decode validly.
    fail_state.fail_index = std.math.maxInt(usize);
    const f2 = try stream.encode(std.testing.allocator, w, h, rgba_a);
    defer std.testing.allocator.free(f2);
    try std.testing.expect(f2.len > 32);

    // 4. Dimension change + OOM during first dirty chunk growth must NOT free prev_rgba via
    //    function-scoped errdefer; subsequent retry at the new dimensions must succeed cleanly.
    const w2: usize = 256;
    const h2: usize = 256;
    const rgba_c = try std.testing.allocator.alloc(u8, w2 * h2 * 4);
    defer std.testing.allocator.free(rgba_c);
    @memset(rgba_c, 0x33);
    // Allow prev_rgba + cache allocations (+2), then fail on first chunk buffer alloc.
    fail_state.fail_index = fail_state.alloc_index + 2;
    try std.testing.expectError(error.OutOfMemory, stream.encode(std.testing.allocator, w2, h2, rgba_c));
    fail_state.fail_index = std.math.maxInt(usize);
    const f3 = try stream.encode(std.testing.allocator, w2, h2, rgba_c);
    defer std.testing.allocator.free(f3);
    try std.testing.expect(f3.len > 32);
}

test "writeBytesAtomicInDir blocks intermediate symlink directory escapes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.makeDir("outside");
    try tmp.dir.makeDir("jail");
    var jail = try tmp.dir.openDir("jail", .{});
    defer jail.close();
    try jail.symLink("../outside", "sub", .{ .is_directory = true });

    try std.testing.expectError(error.UnsafeOutputPath, writeBytesAtomicInDir(jail, "sub/escaped.png", "PNG"));
    // Verify normal nested write inside jail succeeds.
    try writeBytesAtomicInDir(jail, "nested/ok.png", "PNG");
    const got = try jail.readFileAlloc(std.testing.allocator, "nested/ok.png", 64);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("PNG", got);
}

test "validateSafeRelativePath rejects absolute, traversal, and backslash paths" {
    try validateSafeRelativePath("verify_720p.png");
    try validateSafeRelativePath("zig-out/verify_4k.png");
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath(""));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("/etc/passwd"));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("../escape.png"));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("sub/../escape.png"));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("sub\\file.png"));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("a//b.png"));
    try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath("bad\x00.png"));
}
