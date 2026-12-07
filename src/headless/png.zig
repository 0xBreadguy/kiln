//! Framebuffer RGBA readback, pixel probing, and ultra-fast pure-Zig parallel PNG encoding
//! (adaptive Sub/Up zero-count row filter, distance-1 run-length + per-chunk dynamic Huffman
//! RFC 1950/1951 deflate, SIMD Adler-32 + combine, slicing-by-8 CRC-32, sRGB tagging, shared worker pool).
const std = @import("std");
const gl = @import("../gfx/gl.zig").c;
const pool = @import("../pool.zig");
const tmp_name = @import("../tmp_name.zig");

fn readFramebufferRaw(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32) ![]u8 {
    if (width <= 0 or height <= 0) return error.InvalidSize;
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
    const px_count = std.math.mul(usize, uw, uh) catch return error.InvalidSize;
    const byte_count = std.math.mul(usize, px_count, 4) catch return error.InvalidSize;
    const raw = try allocator.alloc(u8, byte_count);
    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, fbo);
    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1);
    gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, raw.ptr);
    return raw;
}

/// Reads the full `width x height` RGBA8 framebuffer flipped to top-row-first order.
pub fn readFramebufferRgba(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32) ![]u8 {
    const raw = try readFramebufferRaw(allocator, fbo, width, height);
    defer allocator.free(raw);
    const flipped = try allocator.alloc(u8, raw.len);
    const uw: usize = @intCast(width);
    const uh: usize = @intCast(height);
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
    const VU16 = @Vector(32, u16);
    const VU32 = @Vector(32, u32);
    const weights: VU32 = blk: {
        var w: [32]u32 = undefined;
        for (0..32) |k| w[k] = @intCast(32 - k);
        break :blk w;
    };
    while (i + 32 <= data.len) {
        const chunks = @min((data.len - i) / 32, 173);
        var va_vec: VU16 = @splat(0);
        var vs_vec: VU32 = @splat(0);
        for (0..chunks) |_| {
            const v: VU16 = @intCast(@as(V32, data[i..][0..32].*));
            vs_vec += va_vec;
            va_vec += v;
            i += 32;
        }
        const va_u32: VU32 = va_vec;
        const va: u64 = @reduce(.Add, va_u32);
        const vs: u64 = @reduce(.Add, vs_vec);
        const vb: u64 = @reduce(.Add, va_u32 * weights);
        b = @intCast((@as(u64, b) + @as(u64, chunks) * 32 * @as(u64, a) + 32 * vs + vb) % ADLER_BASE);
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
        while (self.nbits > 0) {
            self.buf[self.pos] = @truncate(self.bits);
            self.pos += 1;
            self.bits >>= 8;
            self.nbits -|= 8;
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

noinline fn buildLengths(counts_in: []const u32, lens: []u8, max_len: u8) void {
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
                return if (ctx.c[a] != ctx.c[b]) ctx.c[a] < ctx.c[b] else a < b;
            }
        };
        std.sort.heap(u16, order[0..m], Ctx{ .c = &counts }, Ctx.less);
        var weight: [576]u64 = undefined;
        var parent: [576]u16 = undefined;
        for (0..m) |i| weight[i] = counts[order[i]];
        var leaf: usize = 0;
        var inode: usize = m;
        var next: usize = m;
        while (next < 2 * m - 1) : (next += 1) {
            var w: u64 = 0;
            inline for (0..2) |_| {
                const idx = if (leaf < m and (inode >= next or weight[leaf] <= weight[inode])) &leaf else &inode;
                w += weight[idx.*];
                parent[idx.*] = @intCast(next);
                idx.* += 1;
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
    var bl_count: [16]u16 = @splat(0);
    for (lens) |l| bl_count[l] += 1;
    bl_count[0] = 0;
    var next_code: [16]u16 = @splat(0);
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

const MAX_CHUNKS: usize = 512;

const Chunk = struct {
    len: usize = 0,
    adler: u32 = 1,
    ulen: usize = 0,
    crc: u32 = 0,
};

const PngLayout = struct {
    width: usize,
    height: usize,
    row_bytes: usize,
    frame_bytes: usize,
    rpc: usize,
    num_chunks: usize,
    stride: usize,
    arena_bytes: usize,

    fn init(width: i32, height: i32, rgba_len: usize) !PngLayout {
        if (width <= 0 or height <= 0) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const row_bytes = std.math.mul(usize, uw, 4) catch return error.InvalidSize;
        const frame_bytes = std.math.mul(usize, row_bytes, uh) catch return error.InvalidSize;
        if (rgba_len < frame_bytes) return error.InvalidSize;
        const base_rpc: usize = if (uh >= 128 and uw * uh >= 131_072) 16 else uh;
        const rpc: usize = @max(base_rpc, (uh + MAX_CHUNKS - 1) / MAX_CHUNKS);
        const num_chunks = (uh + rpc - 1) / rpc;
        const frl = std.math.add(usize, row_bytes, 1) catch return error.InvalidSize;
        const rpc_bytes = std.math.mul(usize, rpc, frl) catch return error.InvalidSize;
        const twice = std.math.mul(usize, rpc_bytes, 2) catch return error.InvalidSize;
        const stride = std.math.add(usize, twice, 1024) catch return error.InvalidSize;
        const arena_bytes = std.math.mul(usize, stride, num_chunks) catch return error.InvalidSize;
        return .{ .width = uw, .height = uh, .row_bytes = row_bytes, .frame_bytes = frame_bytes, .rpc = rpc, .num_chunks = num_chunks, .stride = stride, .arena_bytes = arena_bytes };
    }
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

    fn init(layout: PngLayout, rgba: []const u8, bottom_up: bool, chunks: []Chunk, out: []u8) EncodeJob {
        return .{ .rgba = rgba, .row_bytes = layout.row_bytes, .height = layout.height, .bottom_up = bottom_up, .rows_per_chunk = layout.rpc, .num_chunks = layout.num_chunks, .chunks = chunks, .out = out, .stride = layout.stride };
    }
};

fn ensureScratch(alloc: std.mem.Allocator, buf: *[]u8, need: usize) ![]u8 {
    if (buf.len < need) {
        if (buf.len != 0) {
            alloc.free(buf.*);
            buf.* = &.{};
        }
        buf.* = try alloc.alloc(u8, need);
    }
    return buf.*;
}

// Host PNG encoder worker scratch (not linked into Android API < 29 shared libraries; see README).
// kiln-lint: allow(no-threadlocal)
threadlocal var tl_filt: []u8 = &.{};

fn ensureTlFilt(job: *EncodeJob) bool {
    const need = job.rows_per_chunk * (job.row_bytes + 1) + job.row_bytes + 96;
    _ = ensureScratch(std.heap.c_allocator, &tl_filt, need) catch {
        job.oom.store(true, .release);
        return false;
    };
    return true;
}

fn runChunks(num_chunks: usize, ctx: anytype, oom: *std.atomic.Value(bool), comptime worker: fn (@TypeOf(ctx)) void) !void {
    if (num_chunks > 1) {
        pool.dispatch(num_chunks - 1, ctx, worker);
    } else {
        worker(ctx);
    }
    if (oom.load(.acquire)) return error.OutOfMemory;
}

fn chunkWorker(job: *EncodeJob) void {
    if (!ensureTlFilt(job)) return;
    while (true) {
        const c = job.next.fetchAdd(1, .monotonic);
        if (c >= job.num_chunks) break;
        const y0 = c * job.rows_per_chunk;
        const y1 = @min(job.height, y0 + job.rows_per_chunk);
        encodeChunk(job, c, y0, y1, c == 0, c == job.num_chunks - 1);
    }
}

inline fn visitRle(filt: []const u8, n: usize, visitor: anytype) void {
    var i: usize = 0;
    while (i < n) {
        const b = filt[i];
        visitor.lit(b, 1);
        i += 1;
        if (i < n and filt[i] == b) {
            var run = runLen(filt, i, n);
            if (run >= 3) {
                i += run;
                const full = run / 258;
                if (full > 0) visitor.match(258, full);
                run %= 258;
                if (run >= 3) {
                    visitor.match(run, 1);
                } else if (run > 0) {
                    visitor.lit(b, run);
                }
            }
        }
    }
}

inline fn filterChunkRows(job: *const EncodeJob, y_start: usize, rows: usize, filt: []u8, tmp: []u8) void {
    const rgba = job.rgba;
    const row_bytes = job.row_bytes;
    const frl = row_bytes + 1;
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
}

inline fn emitDeflateChunk(out: []u8, filt: []const u8, n: usize, lens: *const [286]u8, codes: *const [286]u16, is_first: bool, is_last: bool) usize {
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

    const EmitCtx = struct {
        bw: *BitWriter,
        lit_code: [256]u32 = undefined,
        lit_len: [256]u6 = undefined,
        m_code: [259]u32 = undefined,
        m_len: [259]u6 = undefined,
        inline fn lit(s: *@This(), b: u8, rep: usize) void {
            for (0..rep) |_| s.bw.put(s.lit_code[b], s.lit_len[b]);
        }
        inline fn match(s: *@This(), len: usize, rep: usize) void {
            for (0..rep) |_| s.bw.put(s.m_code[len], s.m_len[len]);
        }
    };
    var emit = EmitCtx{ .bw = &bw };
    for (0..256) |sy| {
        emit.lit_code[sy] = codes[sy];
        emit.lit_len[sy] = @intCast(lens[sy]);
    }
    for (3..259) |l| {
        const sy = LEN_SYM[l];
        const sym = 257 + @as(usize, sy);
        const extra: u32 = @intCast(l - LEN_BASE[sy]);
        emit.m_code[l] = @as(u32, codes[sym]) | (extra << @intCast(lens[sym]));
        emit.m_len[l] = @intCast(@as(u32, lens[sym]) + LEN_EXTRA[sy] + 1);
    }

    visitRle(filt, n, &emit);
    bw.put(codes[256], @intCast(lens[256]));
    if (!is_last) {
        bw.put(0, 3);
        bw.alignByte();
        std.mem.writeInt(u32, bw.buf[bw.pos..][0..4], 0xFFFF0000, .little);
        bw.pos += 4;
    } else {
        bw.alignByte();
    }
    return start + bw.pos;
}

fn encodeChunk(job: *EncodeJob, c: usize, y_start: usize, y_end: usize, is_first: bool, is_last: bool) void {
    const rows = y_end - y_start;
    const n = rows * (job.row_bytes + 1);
    const filt = tl_filt[0 .. n + 32];
    const tmp = tl_filt[n + 32 ..][0 .. job.row_bytes + 32];

    filterChunkRows(job, y_start, rows, filt, tmp);
    @memset(filt[n..], 0xA5);

    const ch = &job.chunks[c];
    ch.ulen = n;
    ch.adler = adler32Fast(1, filt[0..n]);

    var lit_counts: [286]u32 = @splat(0);
    const Counter = struct {
        c: *[286]u32,
        inline fn lit(s: @This(), b: u8, rep: usize) void {
            s.c[b] += @intCast(rep);
        }
        inline fn match(s: @This(), len: usize, rep: usize) void {
            s.c[257 + @as(usize, LEN_SYM[len])] += @intCast(rep);
        }
    };
    visitRle(filt, n, Counter{ .c = &lit_counts });
    lit_counts[256] = 1;
    var lens: [286]u8 = undefined;
    buildLengths(&lit_counts, &lens, 15);
    var codes: [286]u16 = undefined;
    canonical(&lens, &codes);

    const out = job.out[c * job.stride ..][0..job.stride];
    ch.len = emitDeflateChunk(out, filt, n, &lens, &codes, is_first, is_last);
    if (!is_last) ch.crc = crc32Slice8(crc32Slice8(0, "IDAT"), out[0..ch.len]);
}

fn appendPngChunk(out: *std.ArrayList(u8), chunk_type: *const [4]u8, payload: []const u8, precomputed_crc: ?u32) void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(payload.len), .big);
    out.appendSliceAssumeCapacity(&len_be);
    out.appendSliceAssumeCapacity(chunk_type);
    out.appendSliceAssumeCapacity(payload);
    const crc_val = precomputed_crc orelse crc32Slice8(crc32Slice8(0, chunk_type), payload);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc_val, .big);
    out.appendSliceAssumeCapacity(&crc_be);
}

var g_arena_mu: std.Io.Mutex = .init;
var g_out_arena: []u8 = &.{};

fn combineChunkAdlers(chunks: []const Chunk) u32 {
    var combined = chunks[0].adler;
    for (chunks[1..]) |ch| {
        combined = adler32Combine(combined, ch.adler, ch.ulen);
    }
    return combined;
}

/// Rendering intent byte carried by the PNG `sRGB` chunk (ISO/IEC 15948 / W3C PNG 2nd Ed. §11.3.3.5).
pub const SrgbIntent = enum(u8) {
    perceptual = 0,
    relative_colorimetric = 1,
    saturation = 2,
    absolute_colorimetric = 3,
};

/// Optional encoding controls for `encodePngWithOptions`, `encodePngBottomUpWithOptions`,
/// and `PngStreamEncoder.initWithOptions`.
pub const EncodeOptions = struct {
    /// When non-null (default `.perceptual`), emits a 13-byte `sRGB` chunk immediately after
    /// `IHDR` so color-managed viewers interpret RGBA8 pixels as standard IEC 61966-2-1 sRGB.
    /// Set to `null` to omit the `sRGB` chunk (untagged RGBA8).
    srgb: ?SrgbIntent = .perceptual,
};

const SRGB_CHUNKS: [4][13]u8 = blk: {
    var chunks: [4][13]u8 = undefined;
    for (0..4) |intent| {
        const payload = [1]u8{@intCast(intent)};
        const crc = crc32Slice8(crc32Slice8(0, "sRGB"), &payload);
        var chunk: [13]u8 = undefined;
        std.mem.writeInt(u32, chunk[0..4], 1, .big);
        @memcpy(chunk[4..8], "sRGB");
        chunk[8] = @intCast(intent);
        std.mem.writeInt(u32, chunk[9..13], crc, .big);
        chunks[intent] = chunk;
    }
    break :blk chunks;
};

comptime {
    // Perceptual intent (0): length=1, type="sRGB", intent=0, IEEE CRC-32=0xAECE1CE9.
    if (!std.mem.eql(u8, &SRGB_CHUNKS[0], "\x00\x00\x00\x01sRGB\x00\xae\xce\x1c\xe9")) {
        @compileError("unexpected sRGB perceptual chunk bytes");
    }
}

fn finishPng(allocator: std.mem.Allocator, layout: PngLayout, chunks: []const Chunk, arena: ?[]const u8, cache: ?[]const PngStreamEncoder.CachedChunk, tail_idat: ?[]const u8, srgb: ?SrgbIntent) ![]u8 {
    var total_bytes: usize = 8 + 25 + (if (srgb != null) @as(usize, 13) else 0) + 12 + if (tail_idat) |t| 12 + t.len else 0;
    for (chunks) |ch| total_bytes += 12 + ch.len;

    var out: std.ArrayList(u8) = try .initCapacity(allocator, total_bytes);
    out.appendSliceAssumeCapacity("\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 6, 0, 0, 0 };
    std.mem.writeInt(u32, ihdr[0..4], @intCast(layout.width), .big);
    std.mem.writeInt(u32, ihdr[4..8], @intCast(layout.height), .big);
    appendPngChunk(&out, "IHDR", &ihdr, null);
    if (srgb) |intent| {
        out.appendSliceAssumeCapacity(&SRGB_CHUNKS[@backingInt(intent)]);
    }
    for (chunks, 0..) |ch, c| {
        const payload = if (arena) |a| a[c * layout.stride ..][0..ch.len] else cache.?[c].bytes[0..cache.?[c].meta.len];
        appendPngChunk(&out, "IDAT", payload, ch.crc);
    }
    if (tail_idat) |t| appendPngChunk(&out, "IDAT", t, null);
    appendPngChunk(&out, "IEND", &.{}, null);
    std.debug.assert(out.items.len == total_bytes);
    return out.toOwnedSliceAssert();
}

fn encodePngInternal(allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8, bottom_up: bool, opts: EncodeOptions) ![]u8 {
    const layout = try PngLayout.init(width, height, rgba.len);
    const io = std.Io.Threaded.global_single_threaded.io();
    g_arena_mu.lockUncancelable(io);
    defer g_arena_mu.unlock(io);

    const arena = try ensureScratch(std.heap.page_allocator, &g_out_arena, layout.arena_bytes);
    var chunks_buf: [MAX_CHUNKS]Chunk = undefined;
    const chunks = chunks_buf[0..layout.num_chunks];
    var job = EncodeJob.init(layout, rgba, bottom_up, chunks, arena);
    try runChunks(layout.num_chunks, &job, &job.oom, chunkWorker);

    // Append 4-byte combined Adler-32 footer to the final chunk's IDAT payload
    const last = &chunks[layout.num_chunks - 1];
    const last_buf = arena[(layout.num_chunks - 1) * layout.stride ..];
    std.mem.writeInt(u32, last_buf[last.len..][0..4], combineChunkAdlers(chunks), .big);
    last.len += 4;
    last.crc = crc32Slice8(crc32Slice8(0, "IDAT"), last_buf[0..last.len]);

    return finishPng(allocator, layout, chunks, arena, null, null, opts.srgb);
}

/// Encodes top-down sRGB RGBA8 pixels into a standard PNG byte slice (tagged with `sRGB` perceptual intent).
pub fn encodePng(allocator: std.mem.Allocator, width: i32, height: i32, rgba_top_down: []const u8) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_top_down, false, .{});
}

/// Encodes top-down RGBA8 pixels into a standard PNG byte slice with explicit `EncodeOptions`.
pub fn encodePngWithOptions(allocator: std.mem.Allocator, width: i32, height: i32, rgba_top_down: []const u8, opts: EncodeOptions) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_top_down, false, opts);
}

/// Encodes bottom-up (OpenGL `glReadPixels`) sRGB RGBA8 pixels directly into a top-down PNG with zero flip copy
/// (tagged with `sRGB` perceptual intent).
pub fn encodePngBottomUp(allocator: std.mem.Allocator, width: i32, height: i32, rgba_bottom_up: []const u8) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_bottom_up, true, .{});
}

/// Encodes bottom-up (OpenGL `glReadPixels`) RGBA8 pixels directly into a top-down PNG with explicit `EncodeOptions`.
pub fn encodePngBottomUpWithOptions(allocator: std.mem.Allocator, width: i32, height: i32, rgba_bottom_up: []const u8, opts: EncodeOptions) ![]u8 {
    return encodePngInternal(allocator, width, height, rgba_bottom_up, true, opts);
}

/// Stateful sequential PNG encoder that caches per-16-row deflate chunks, Adler-32s, and CRCs
/// across frames. Unchanged 16-row bands skip filtering, RLE, Huffman coding, and CRC-32 completely
/// (100% collision-free via exact row comparison against the previous frame).
pub const PngStreamEncoder = struct {
    const CachedChunk = struct {
        bytes: []u8 = &.{},
        meta: Chunk = .{},
    };

    allocator: std.mem.Allocator,
    srgb: ?SrgbIntent = .perceptual,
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

    pub fn initWithOptions(allocator: std.mem.Allocator, opts: EncodeOptions) PngStreamEncoder {
        return .{ .allocator = allocator, .srgb = opts.srgb };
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

    fn rowByteRange(y0: usize, y1: usize, row_bytes: usize, height: usize, bottom_up: bool) [2]usize {
        const lo = if (bottom_up) height - y1 else y0;
        const hi = if (bottom_up) height - y0 else y1;
        return .{ lo * row_bytes, hi * row_bytes };
    }

    fn chunkRowsEqual(cur: []const u8, prev: []const u8, row_bytes: usize, height: usize, y0: usize, y1: usize, bottom_up: bool) bool {
        // Include boundary row (y0 - 1) because adaptive Up filter on row y0 reads row y0 - 1.
        const r = rowByteRange(y0 -| 1, y1, row_bytes, height, bottom_up);
        return std.mem.eql(u8, cur[r[0]..r[1]], prev[r[0]..r[1]]);
    }

    fn streamWorker(sjob: *StreamJob) void {
        const job = &sjob.base;
        if (!ensureTlFilt(job)) return;
        while (true) {
            const c = job.next.fetchAdd(1, .monotonic);
            if (c >= job.num_chunks) break;
            const y0 = c * job.rows_per_chunk;
            const y1 = @min(job.height, y0 + job.rows_per_chunk);
            if (sjob.has_prev and chunkRowsEqual(job.rgba, sjob.prev_rgba, job.row_bytes, job.height, y0, y1, job.bottom_up)) {
                sjob.dirty[c] = false;
                job.chunks[c] = sjob.cache[c].meta;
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
        const layout = try PngLayout.init(width, height, rgba.len);
        if (self.width != layout.width or self.height != layout.height or self.bottom_up != bottom_up or self.num_chunks != layout.num_chunks) {
            self.clearCache();
            const new_prev = try self.allocator.alloc(u8, layout.frame_bytes);
            errdefer self.allocator.free(new_prev);
            const new_cache = try self.allocator.alloc(CachedChunk, layout.num_chunks);
            @memset(new_cache, .{});
            self.prev_rgba = new_prev;
            self.cache = new_cache;
            self.width = layout.width;
            self.height = layout.height;
            self.rpc = layout.rpc;
            self.num_chunks = layout.num_chunks;
            self.bottom_up = bottom_up;
            self.has_prev = false;
        }

        const io = std.Io.Threaded.global_single_threaded.io();
        g_arena_mu.lockUncancelable(io);
        defer g_arena_mu.unlock(io);

        const arena = try ensureScratch(std.heap.page_allocator, &g_out_arena, layout.arena_bytes);
        var chunks_buf: [MAX_CHUNKS]Chunk = undefined;
        var dirty_buf: [MAX_CHUNKS]bool = undefined;
        const chunks = chunks_buf[0..layout.num_chunks];
        const dirty = dirty_buf[0..layout.num_chunks];

        var sjob = StreamJob{
            .base = EncodeJob.init(layout, rgba, bottom_up, chunks, arena),
            .prev_rgba = self.prev_rgba,
            .has_prev = self.has_prev,
            .cache = self.cache,
            .dirty = dirty,
        };
        try runChunks(layout.num_chunks, &sjob, &sjob.base.oom, streamWorker);

        // Update cached chunk payloads & prev_rgba ONLY for dirty chunks (race-free after worker barrier).
        // Allocate replacement buffers before freeing old ones and invalidate `has_prev` on any OOM
        // so recoverable allocation failures can never leave stale metadata paired with an empty slice.
        errdefer self.has_prev = false;
        for (0..layout.num_chunks) |c| {
            if (!dirty[c]) continue;
            const src_payload = arena[c * layout.stride ..][0..chunks[c].len];
            var entry = &self.cache[c];
            if (entry.bytes.len < src_payload.len) {
                const fresh = try self.allocator.alloc(u8, src_payload.len);
                if (entry.bytes.len != 0) self.allocator.free(entry.bytes);
                entry.bytes = fresh;
            }
            @memcpy(entry.bytes[0..src_payload.len], src_payload);
            entry.meta = chunks[c];

            const y0 = c * layout.rpc;
            const y1 = @min(layout.height, y0 + layout.rpc);
            const r = rowByteRange(y0, y1, layout.row_bytes, layout.height, bottom_up);
            @memcpy(self.prev_rgba[r[0]..r[1]], rgba[r[0]..r[1]]);
        }
        self.has_prev = true;

        // Closing 9-byte IDAT: empty final stored deflate block (BFINAL=1, BTYPE=00) + 4-byte Adler-32.
        var tail_idat: [9]u8 = .{ 0x01, 0x00, 0x00, 0xFF, 0xFF, 0, 0, 0, 0 };
        std.mem.writeInt(u32, tail_idat[5..9], combineChunkAdlers(chunks), .big);
        return finishPng(allocator, layout, chunks, null, self.cache, &tail_idat, self.srgb);
    }
};

fn ensureParentDir(io: std.Io, out_path: []const u8) void {
    const dir = std.Io.Dir.path.dirname(out_path) orelse return;
    if (dir.len == 0) return;
    if (std.Io.Dir.path.isAbsolute(dir)) {
        var root = std.Io.Dir.openDirAbsolute(io, "/", .{}) catch return;
        defer root.close(io);
        root.createDirPath(io, std.mem.trimStart(u8, dir, "/")) catch {};
    } else {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }
}

fn writeBytesToFile(out_path: []const u8, bytes: []const u8) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    ensureParentDir(io, out_path);
    const file = if (std.Io.Dir.path.isAbsolute(out_path))
        try std.Io.Dir.createFileAbsolute(io, out_path, .{ .truncate = true })
    else
        try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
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
/// Walks every parent component one segment at a time with `follow_symlinks = false` (`O_NOFOLLOW`),
/// then writes an exclusively created sibling temp file (`O_CREAT | O_EXCL`) and atomically renames it.
pub fn writeBytesAtomicInDir(base_dir: std.Io.Dir, rel_path: []const u8, bytes: []const u8) !void {
    try validateSafeRelativePath(rel_path);
    const io = std.Io.Threaded.global_single_threaded.io();
    const parent_rel = std.Io.Dir.path.dirname(rel_path);
    const basename = std.Io.Dir.path.basename(rel_path);

    var cur_dir: std.Io.Dir = base_dir;
    var owns_cur = false;
    defer if (owns_cur) cur_dir.close(io);

    if (parent_rel) |sub| {
        if (sub.len > 0) {
            var seg_it = std.mem.splitScalar(u8, sub, '/');
            while (seg_it.next()) |seg| {
                cur_dir.createDir(io, seg, .default_dir) catch |err| switch (err) {
                    error.PathAlreadyExists => {},
                    else => return err,
                };
                const next_dir = cur_dir.openDir(io, seg, .{ .follow_symlinks = false }) catch |err| switch (err) {
                    error.SymLinkLoop, error.NotDir => return error.UnsafeOutputPath,
                    else => return err,
                };
                if (owns_cur) cur_dir.close(io);
                cur_dir = next_dir;
                owns_cur = true;
            }
        }
    }

    var tmp_buf: [64]u8 = undefined;
    var tmp_file_name: []const u8 = undefined;
    const file = for (0..16) |_| {
        const sfx = tmp_name.next();
        tmp_file_name = std.fmt.bufPrint(&tmp_buf, ".kiln.{x:0>8}.{x:0>8}.{x:0>16}.tmp", .{
            @as(u32, @truncate(sfx.pid)), sfx.seq, sfx.ns,
        }) catch return error.UnsafeOutputPath;
        break cur_dir.createFile(io, tmp_file_name, .{ .exclusive = true }) catch |err| if (err == error.PathAlreadyExists) continue else return err;
    } else return error.PathAlreadyExists;
    errdefer cur_dir.deleteFile(io, tmp_file_name) catch {};
    {
        defer file.close(io);
        try file.writeStreamingAll(io, bytes);
    }
    try cur_dir.rename(tmp_file_name, cur_dir, basename, io);
}

fn captureFramebufferPngBytes(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32) ![]u8 {
    const raw = try readFramebufferRaw(allocator, fbo, width, height);
    defer allocator.free(raw);
    return encodePngBottomUp(allocator, width, height, raw);
}

pub fn captureFramebufferPng(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32, out_path: []const u8) !void {
    const png_bytes = try captureFramebufferPngBytes(allocator, fbo, width, height);
    defer allocator.free(png_bytes);
    try writeBytesToFile(out_path, png_bytes);
}

/// Captures `fbo` and writes it atomically to a validated relative path inside `base_dir`.
pub fn captureFramebufferPngInDir(allocator: std.mem.Allocator, fbo: gl.GLuint, width: i32, height: i32, base_dir: std.Io.Dir, rel_path: []const u8) !void {
    try validateSafeRelativePath(rel_path);
    const png_bytes = try captureFramebufferPngBytes(allocator, fbo, width, height);
    defer allocator.free(png_bytes);
    try writeBytesAtomicInDir(base_dir, rel_path, png_bytes);
}

fn verifyTestPngChunksAndPixels(
    allocator: std.mem.Allocator,
    png_bytes: []const u8,
    width: usize,
    height: usize,
    expected_top_down_rgba: []const u8,
    expected_srgb: ?SrgbIntent,
) !void {
    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(allocator);
    try verifyTestPngChunks(allocator, png_bytes, width, height, expected_srgb, &idat);
    try verifyTestPngPixels(allocator, idat.items, width, height, expected_top_down_rgba);
}

fn verifyTestPngChunks(
    allocator: std.mem.Allocator,
    png_bytes: []const u8,
    width: usize,
    height: usize,
    expected_srgb: ?SrgbIntent,
    idat: *std.ArrayList(u8),
) !void {
    try std.testing.expect(png_bytes.len >= 8);
    try std.testing.expectEqualStrings("\x89PNG\r\n\x1a\n", png_bytes[0..8]);
    var pos: usize = 8;
    var chunk_idx: usize = 0;
    var saw_srgb = false;
    var saw_idat = false;
    var saw_iend = false;
    while (pos < png_bytes.len) : (chunk_idx += 1) {
        try std.testing.expect(!saw_iend and pos + 12 <= png_bytes.len);
        const clen = std.mem.readInt(u32, png_bytes[pos..][0..4], .big);
        const ctype = png_bytes[pos + 4 ..][0..4];
        try std.testing.expect(pos + 12 + clen <= png_bytes.len);
        const payload = png_bytes[pos + 8 ..][0..clen];
        const crc_stored = std.mem.readInt(u32, png_bytes[pos + 8 + clen ..][0..4], .big);
        try std.testing.expectEqual(std.hash.Crc32.hash(png_bytes[pos + 4 .. pos + 8 + clen]), crc_stored);
        try std.testing.expectEqual(crc32Slice8(crc32Slice8(0, ctype), payload), crc_stored);
        if (chunk_idx == 0) {
            try std.testing.expectEqualStrings("IHDR", ctype);
            try std.testing.expectEqual(@as(u32, 13), clen);
            try std.testing.expectEqual(@as(u32, @intCast(width)), std.mem.readInt(u32, payload[0..4], .big));
            try std.testing.expectEqual(@as(u32, @intCast(height)), std.mem.readInt(u32, payload[4..8], .big));
            try std.testing.expectEqualSlices(u8, &.{ 8, 6, 0, 0, 0 }, payload[8..13]);
        } else if (std.mem.eql(u8, ctype, "sRGB")) {
            const want_intent = expected_srgb orelse return error.UnexpectedSrgbChunk;
            try std.testing.expect(chunk_idx == 1 and !saw_idat and !saw_srgb and clen == 1);
            try std.testing.expectEqual(@backingInt(want_intent), payload[0]);
            if (want_intent == .perceptual) try std.testing.expectEqualStrings("\x00\x00\x00\x01sRGB\x00\xae\xce\x1c\xe9", png_bytes[pos..][0..13]);
            saw_srgb = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try std.testing.expect(if (expected_srgb != null) saw_srgb else (saw_idat or chunk_idx == 1));
            saw_idat = true;
            try idat.appendSlice(allocator, payload);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            try std.testing.expect(clen == 0 and saw_idat);
            saw_iend = true;
        } else return error.UnexpectedPngChunk;
        pos += 12 + clen;
    }
    try std.testing.expect(pos == png_bytes.len and saw_srgb == (expected_srgb != null) and saw_idat and saw_iend);
}

fn verifyTestPngPixels(allocator: std.mem.Allocator, idat: []const u8, width: usize, height: usize, expected_top_down_rgba: []const u8) !void {
    const row_bytes = width * 4;
    var in_r: std.Io.Reader = .fixed(idat);
    var decomp: std.compress.flate.Decompress = .init(&in_r, .zlib, &.{});
    var inflated: std.Io.Writer.Allocating = .init(allocator);
    defer inflated.deinit();
    _ = try decomp.reader.streamRemaining(&inflated.writer);
    const raw_filtered = inflated.written();
    try std.testing.expectEqual(height * (row_bytes + 1), raw_filtered.len);

    const prev = try allocator.alloc(u8, row_bytes);
    defer allocator.free(prev);
    const cur = try allocator.alloc(u8, row_bytes);
    defer allocator.free(cur);
    @memset(prev, 0);

    for (0..height) |y| {
        const src = raw_filtered[y * (row_bytes + 1) ..][0 .. row_bytes + 1];
        const filt = src[1..];
        switch (src[0]) {
            0 => @memcpy(cur, filt),
            1 => for (0..row_bytes) |i| {
                cur[i] = filt[i] +% if (i >= 4) cur[i - 4] else 0;
            },
            2 => for (0..row_bytes) |i| {
                cur[i] = filt[i] +% prev[i];
            },
            else => return error.UnsupportedFilterInTest,
        }
        try std.testing.expectEqualSlices(u8, expected_top_down_rgba[y * row_bytes ..][0..row_bytes], cur);
        @memcpy(prev, cur);
    }
}

test "encodePng and PngStreamEncoder emit sRGB perceptual chunk by default and decode pixel-identically" {
    const allocator = std.testing.allocator;
    const w: usize = 37;
    const h: usize = 29;
    const row_bytes = w * 4;
    const top_down = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(top_down);
    const bottom_up = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(bottom_up);

    for (0..h) |y| {
        for (0..w) |x| {
            const i = (y * w + x) * 4;
            top_down[i..][0..4].* = .{
                @intCast((x * 7 + y * 3) & 0xFF),
                @intCast((y * 11 + 19) & 0xFF),
                @intCast(((x ^ y) * 5) & 0xFF),
                @intCast(200 + ((x + y) % 56)),
            };
        }
        @memcpy(bottom_up[(h - 1 - y) * row_bytes ..][0..row_bytes], top_down[y * row_bytes ..][0..row_bytes]);
    }

    const oneshot_td = try encodePng(allocator, w, h, top_down);
    defer allocator.free(oneshot_td);
    try verifyTestPngChunksAndPixels(allocator, oneshot_td, w, h, top_down, .perceptual);

    const oneshot_bu = try encodePngBottomUp(allocator, w, h, bottom_up);
    defer allocator.free(oneshot_bu);
    try verifyTestPngChunksAndPixels(allocator, oneshot_bu, w, h, top_down, .perceptual);

    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();

    const stream_td = try stream.encode(allocator, w, h, top_down);
    defer allocator.free(stream_td);
    try verifyTestPngChunksAndPixels(allocator, stream_td, w, h, top_down, .perceptual);

    const stream_bu = try stream.encodeBottomUp(allocator, w, h, bottom_up);
    defer allocator.free(stream_bu);
    try verifyTestPngChunksAndPixels(allocator, stream_bu, w, h, top_down, .perceptual);
}

test "EncodeOptions supports all sRGB intents, untagged output, and PngStreamEncoder persistence" {
    const allocator = std.testing.allocator;
    const w: usize = 24;
    const h: usize = 16;
    const row_bytes = w * 4;
    const top_down = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(top_down);
    const bottom_up = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(bottom_up);

    for (0..h) |y| {
        for (0..w) |x| {
            const i = (y * w + x) * 4;
            top_down[i..][0..4].* = .{ @intCast(x * 10), @intCast(y * 15), @intCast((x + y) * 6), 255 };
        }
        @memcpy(bottom_up[(h - 1 - y) * row_bytes ..][0..row_bytes], top_down[y * row_bytes ..][0..row_bytes]);
    }

    const tagged_default = try encodePng(allocator, w, h, top_down);
    defer allocator.free(tagged_default);
    const untagged = try encodePngWithOptions(allocator, w, h, top_down, .{ .srgb = null });
    defer allocator.free(untagged);
    try verifyTestPngChunksAndPixels(allocator, untagged, w, h, top_down, null);
    try std.testing.expectEqual(tagged_default.len - 13, untagged.len);

    const untagged_bu = try encodePngBottomUpWithOptions(allocator, w, h, bottom_up, .{ .srgb = null });
    defer allocator.free(untagged_bu);
    try verifyTestPngChunksAndPixels(allocator, untagged_bu, w, h, top_down, null);

    for ([_]SrgbIntent{ .perceptual, .relative_colorimetric, .saturation, .absolute_colorimetric }) |intent| {
        const png_td = try encodePngWithOptions(allocator, w, h, top_down, .{ .srgb = intent });
        defer allocator.free(png_td);
        try verifyTestPngChunksAndPixels(allocator, png_td, w, h, top_down, intent);

        const png_bu = try encodePngBottomUpWithOptions(allocator, w, h, bottom_up, .{ .srgb = intent });
        defer allocator.free(png_bu);
        try verifyTestPngChunksAndPixels(allocator, png_bu, w, h, top_down, intent);
    }

    var stream = PngStreamEncoder.initWithOptions(allocator, .{ .srgb = .relative_colorimetric });
    defer stream.deinit();
    const s0 = try stream.encode(allocator, w, h, top_down);
    defer allocator.free(s0);
    try verifyTestPngChunksAndPixels(allocator, s0, w, h, top_down, .relative_colorimetric);

    // Dimension change triggers clearCache(); configured sRGB option must persist.
    const small = try allocator.alloc(u8, 8 * 8 * 4);
    defer allocator.free(small);
    @memset(small, 0x7F);
    const s1 = try stream.encode(allocator, 8, 8, small);
    defer allocator.free(s1);
    try verifyTestPngChunksAndPixels(allocator, s1, 8, 8, small, .relative_colorimetric);

    // Switching stream.srgb to null omits the sRGB chunk without needing cache invalidation.
    stream.srgb = null;
    const s2 = try stream.encode(allocator, 8, 8, small);
    defer allocator.free(s2);
    try verifyTestPngChunksAndPixels(allocator, s2, 8, 8, small, null);
    try std.testing.expectEqual(s1.len - 13, s2.len);
}

test "PngStreamEncoder reuses clean chunks and stays bit-exact on boundary-row damage" {
    const allocator = std.testing.allocator;
    const w: usize = 512;
    const h: usize = 256; // triggers 16-row chunking (512*256 = 131,072)
    const row_bytes = w * 4;
    const rgba = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(rgba);
    const flipped = try allocator.alloc(u8, h * row_bytes);
    defer allocator.free(flipped);
    for (0..h) |y| for (0..w) |x| {
        const i = (y * w + x) * 4;
        rgba[i..][0..4].* = .{ @intCast((x * 3 + y) & 0xFF), @intCast((y * 5) & 0xFF), @intCast((x ^ y) & 0xFF), 255 };
    };

    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();

    for ([_]bool{ false, true }) |bottom_up| {
        const f0 = try (if (bottom_up) stream.encodeBottomUp(allocator, w, h, rgba) else stream.encode(allocator, w, h, rgba));
        defer allocator.free(f0);
        // Flip boundary row right before chunk 1 (top-down row 15) and before last chunk (bottom-up row 15 = h-16).
        rgba[15 * row_bytes + 12] ^= 0xFF;
        rgba[(h - 16) * row_bytes + 12] ^= 0xFF;
        const f1 = try (if (bottom_up) stream.encodeBottomUp(allocator, w, h, rgba) else stream.encode(allocator, w, h, rgba));
        defer allocator.free(f1);
        const oneshot = try (if (bottom_up) encodePngBottomUp(allocator, w, h, rgba) else encodePng(allocator, w, h, rgba));
        defer allocator.free(oneshot);

        const expected_top_down: []const u8 = if (bottom_up) blk: {
            for (0..h) |y| {
                @memcpy(flipped[y * row_bytes ..][0..row_bytes], rgba[(h - 1 - y) * row_bytes ..][0..row_bytes]);
            }
            break :blk flipped;
        } else rgba;

        try verifyTestPngChunksAndPixels(allocator, f1, w, h, expected_top_down, .perceptual);
        try verifyTestPngChunksAndPixels(allocator, oneshot, w, h, expected_top_down, .perceptual);
    }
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
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "outside", .default_dir);
    try tmp.dir.createDir(io, "jail", .default_dir);
    var jail = try tmp.dir.openDir(io, "jail", .{ .iterate = true });
    defer jail.close(io);
    try jail.symLink(io, "../outside", "sub", .{ .is_directory = true });

    try std.testing.expectError(error.UnsafeOutputPath, writeBytesAtomicInDir(jail, "sub/escaped.png", "PNG"));
    // Verify normal nested write inside jail succeeds, and file-as-dir / long-name / failed-rename cleanup hold.
    try writeBytesAtomicInDir(jail, "nested/ok.png", "PNG");
    var rbuf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("PNG", try jail.readFile(io, "nested/ok.png", &rbuf));
    try std.testing.expectError(error.UnsafeOutputPath, writeBytesAtomicInDir(jail, "nested/ok.png/child.png", "PNG"));
    const long_name: [240]u8 = @splat('a');
    try writeBytesAtomicInDir(jail, &long_name, "1");
    try writeBytesAtomicInDir(jail, &long_name, "2");
    try std.testing.expectEqualStrings("2", try jail.readFile(io, &long_name, &rbuf));
    try jail.createDir(io, "dir_target", .default_dir);
    if (writeBytesAtomicInDir(jail, "dir_target", "PNG")) |_| return error.ExpectedError else |_| {}
    var it = jail.iterate();
    while (try it.next(io)) |e| try std.testing.expect(!std.mem.startsWith(u8, e.name, ".kiln."));
}

test "validateSafeRelativePath rejects absolute, traversal, and backslash paths" {
    try validateSafeRelativePath("verify_720p.png");
    try validateSafeRelativePath("zig-out/verify_4k.png");
    inline for (.{ "", "/etc/passwd", "../escape.png", "sub/../escape.png", "sub\\file.png", "a//b.png", "bad\x00.png" }) |bad| {
        try std.testing.expectError(error.UnsafeOutputPath, validateSafeRelativePath(bad));
    }
}
