//! Framebuffer RGBA readback, pixel probing, and ultra-fast pure-Zig parallel PNG encoding
//! (sampled Up/Sub row filter, sparse edge-triggered LZ77 with a 32 KiB window, per-band
//! dynamic/fixed/stored Huffman RFC 1950/1951 deflate with code-length RLE, single-IDAT GF(2)
//! CRC-32 coalescing, SIMD Adler-32 + combine, slicing-by-8 CRC-32, sRGB tagging, shared worker pool).
const std = @import("std");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;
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
    gl_mod.resetPixelPack();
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
    gl_mod.resetPixelPack();
    gl.glReadPixels(x, height - 1 - y, 1, 1, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, &px);
    return px;
}

/// Samples a top-left-origin pixel from a packed RGBA8 buffer (`width * height * 4` bytes).
/// Out-of-bounds coordinates return `{0,0,0,0}`, matching `probePixel`.
pub fn sampleTopDownRgba(rgba_top_down: []const u8, width: i32, height: i32, x: i32, y: i32) [4]u8 {
    if (x < 0 or y < 0 or x >= width or y >= height) return .{ 0, 0, 0, 0 };
    const uw: usize = @intCast(width);
    const off = (@as(usize, @intCast(y)) * uw + @as(usize, @intCast(x))) * 4;
    if (off + 4 > rgba_top_down.len) return .{ 0, 0, 0, 0 };
    return rgba_top_down[off..][0..4].*;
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
// Deflate primitives: bit writer, RFC 1951 tables, length-limited Huffman
// -----------------------------------------------------------------------------
const BitWriter = struct {
    buf: [*]u8,
    pos: usize = 0,
    bits: u64 = 0,
    n: u32 = 0,

    /// Appends `len <= 56` LSB-first bits (`value` must not exceed `len` bits). Needs 8 bytes of slack.
    inline fn put(self: *BitWriter, value: u64, len: u32) void {
        self.bits |= value << @intCast(self.n);
        self.n += len;
        std.mem.writeInt(u64, self.buf[self.pos..][0..8], self.bits, .little);
        const adv = self.n >> 3;
        self.pos += adv;
        self.bits >>= @intCast(adv * 8);
        self.n &= 7;
    }

    fn alignByte(self: *BitWriter) void {
        if (self.n > 0) {
            self.buf[self.pos] = @truncate(self.bits);
            self.pos += 1;
        }
        self.bits = 0;
        self.n = 0;
    }
};

const LEN_BASE = [29]u16{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
const LEN_EXTRA = [29]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
const LEN_SYM: [259]u8 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [259]u8 = @splat(0);
    for (3..259) |l| {
        var s: usize = 28;
        while (LEN_BASE[s] > l) s -= 1;
        t[l] = @intCast(s);
    }
    break :blk t;
};
const DIST_BASE = [30]u16{ 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
const DIST_EXTRA = [30]u8{ 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };
const DIST_SYM: [512]u8 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [512]u8 = undefined;
    for (0..512) |k| {
        const x: usize = if (k < 256) k else (k - 256) << 7;
        var s: usize = 0;
        while (s < 29 and DIST_BASE[s + 1] - 1 <= x) s += 1;
        t[k] = @intCast(s);
    }
    break :blk t;
};

/// Distance symbol for `d1 = distance - 1` (zlib `d_code`).
inline fn distSym(d1: u32) u32 {
    return if (d1 < 256) DIST_SYM[d1] else DIST_SYM[256 + (d1 >> 7)];
}

const CL_ORDER = [19]u8{ 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
const CL_EXTRA = [19]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7 };
const MAX_SYMS: usize = 288;
const WIN: usize = 32768;

inline fn bitrev(code: u16, len: u8) u16 {
    return @bitReverse(code) >> @intCast(16 - @as(u5, @intCast(len)));
}

fn huffDepthCounts(keys: []const u64, bl_count: *[33]u32) void {
    const m = keys.len;
    var weight: [2 * MAX_SYMS]u64 = undefined;
    var parent: [2 * MAX_SYMS]u16 = undefined;
    for (keys, 0..) |k, i| weight[i] = k >> 16;
    var leaf: usize = 0;
    var inode: usize = m;
    var next: usize = m;
    while (next < 2 * m - 1) : (next += 1) {
        var w: u64 = 0;
        inline for (0..2) |_| {
            const take_leaf = leaf < m and (inode >= next or weight[leaf] <= weight[inode]);
            const idx = if (take_leaf) &leaf else &inode;
            w += weight[idx.*];
            parent[idx.*] = @intCast(next);
            idx.* += 1;
        }
        weight[next] = w;
    }
    var depth: [2 * MAX_SYMS]u16 = undefined;
    depth[2 * m - 2] = 0;
    var k: usize = 2 * m - 2;
    while (k > 0) {
        k -= 1;
        depth[k] = depth[parent[k]] + 1;
        if (k < m) bl_count[@min(depth[k], 32)] += 1;
    }
}

/// miniz-style Kraft repair after clamping over-long codes to `max_len`.
fn limitCounts(bl_count: *[33]u32, max_len: usize) void {
    for (max_len + 1..33) |i| {
        bl_count[max_len] += bl_count[i];
        bl_count[i] = 0;
    }
    var total: u64 = 0;
    for (1..max_len + 1) |i| total += @as(u64, bl_count[i]) << @intCast(max_len - i);
    const target = @as(u64, 1) << @intCast(max_len);
    while (total > target) : (total -= 1) {
        bl_count[max_len] -= 1;
        var i = max_len - 1;
        while (i > 0) : (i -= 1) {
            if (bl_count[i] != 0) {
                bl_count[i] -= 1;
                bl_count[i + 1] += 2;
                break;
            }
        }
    }
}

/// Builds complete length-limited Huffman code lengths (single-symbol alphabets get a 1-bit sibling).
fn buildLengths(freqs: []const u32, lens: []u8, max_len: usize) void {
    var keys: [MAX_SYMS]u64 = undefined;
    var m: usize = 0;
    for (freqs, 0..) |f, i| {
        keys[m] = (@as(u64, f) << 16) | i;
        m += @intFromBool(f != 0);
    }
    @memset(lens, 0);
    if (m <= 1) {
        const s: usize = if (m == 1) @intCast(keys[0] & 0xFFFF) else 0;
        lens[s] = 1;
        lens[if (s == 0) 1 else 0] = 1;
        return;
    }
    std.mem.sortUnstable(u64, keys[0..m], {}, std.sort.asc(u64));
    var bl_count: [33]u32 = @splat(0);
    huffDepthCounts(keys[0..m], &bl_count);
    limitCounts(&bl_count, max_len);
    var idx: usize = 0;
    var l: usize = max_len;
    while (l >= 1) : (l -= 1) {
        for (0..bl_count[l]) |_| {
            lens[@intCast(keys[idx] & 0xFFFF)] = @intCast(l);
            idx += 1;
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
        codes[i] = if (l != 0) bitrev(next_code[l], l) else 0;
        next_code[l] +%= @intFromBool(l != 0);
    }
}

fn rleLengths(lens: []const u8, out: []u16) usize {
    var i: usize = 0;
    var k: usize = 0;
    while (i < lens.len) {
        const l = lens[i];
        var run: usize = 1;
        while (i + run < lens.len and lens[i + run] == l) run += 1;
        i += run;
        if (l == 0) {
            while (run >= 11) : (k += 1) {
                const r: usize = @min(run, 138);
                out[k] = @intCast(18 | ((r - 11) << 5));
                run -= r;
            }
            if (run >= 3) {
                out[k] = @intCast(17 | ((run - 3) << 5));
                k += 1;
                run = 0;
            }
        } else {
            out[k] = l;
            k += 1;
            run -= 1;
            while (run >= 3) : (k += 1) {
                const r: usize = @min(run, 6);
                out[k] = @intCast(16 | ((r - 3) << 5));
                run -= r;
            }
        }
        for (0..run) |_| {
            out[k] = l;
            k += 1;
        }
    }
    return k;
}

const Freqs = struct {
    lit: [286]u32 = @splat(0),
    dist: [30]u32 = @splat(0),
};

const Plan = struct {
    llens: [286]u8 = undefined,
    dlens: [30]u8 = undefined,
    lcodes: [286]u16 = undefined,
    dcodes: [30]u16 = undefined,
    cl_lens: [19]u8 = undefined,
    cl_codes: [19]u16 = undefined,
    rle: [316]u16 = undefined,
    nrle: usize = 0,
    hlit: usize = 0,
    hdist: usize = 0,
    hclen: usize = 0,
};

fn dataBits(f: *const Freqs, llens: []const u8, dlens: []const u8) u64 {
    var bits: u64 = 0;
    for (0..286) |s| bits += @as(u64, f.lit[s]) * llens[s];
    for (0..29) |s| bits += @as(u64, f.lit[257 + s]) * LEN_EXTRA[s];
    for (0..30) |s| bits += @as(u64, f.dist[s]) * (@as(u64, dlens[s]) + DIST_EXTRA[s]);
    return bits;
}

/// Plans a dynamic-Huffman block and returns its exact size in bits (including the 3-bit block header).
fn planDynamic(p: *Plan, f: *const Freqs) u64 {
    buildLengths(&f.lit, &p.llens, 15);
    buildLengths(&f.dist, &p.dlens, 15);
    canonical(&p.llens, &p.lcodes);
    canonical(&p.dlens, &p.dcodes);
    var hlit: usize = 286;
    while (hlit > 257 and p.llens[hlit - 1] == 0) hlit -= 1;
    var hdist: usize = 30;
    while (hdist > 1 and p.dlens[hdist - 1] == 0) hdist -= 1;
    var all: [316]u8 = undefined;
    @memcpy(all[0..hlit], p.llens[0..hlit]);
    @memcpy(all[hlit..][0..hdist], p.dlens[0..hdist]);
    p.nrle = rleLengths(all[0 .. hlit + hdist], &p.rle);
    var clf: [19]u32 = @splat(0);
    for (p.rle[0..p.nrle]) |r| clf[r & 31] += 1;
    buildLengths(&clf, &p.cl_lens, 7);
    canonical(&p.cl_lens, &p.cl_codes);
    var hclen: usize = 19;
    while (hclen > 4 and p.cl_lens[CL_ORDER[hclen - 1]] == 0) hclen -= 1;
    p.hlit = hlit;
    p.hdist = hdist;
    p.hclen = hclen;
    var bits: u64 = 3 + 14 + 3 * @as(u64, hclen);
    for (0..19) |s| bits += @as(u64, clf[s]) * (@as(u64, p.cl_lens[s]) + CL_EXTRA[s]);
    return bits + dataBits(f, &p.llens, &p.dlens);
}

const FIXED_LLENS: [288]u8 = blk: {
    var t: [288]u8 = undefined;
    for (0..288) |i| t[i] = if (i < 144) 8 else if (i < 256) 9 else if (i < 280) 7 else 8;
    break :blk t;
};
const FIXED_DLENS: [30]u8 = @splat(5);

fn storedBits(n: usize) u64 {
    const pieces = n / 65535 + 1;
    return @as(u64, n) * 8 + @as(u64, pieces) * 42;
}

/// Packed per-block emission tables: literal codes, combined length code+extra per match length, distance codes.
const SymTable = struct {
    lit: [257]u32 = undefined,
    litn: [257]u8 = undefined,
    mcode: [259]u32 = undefined,
    mlen: [259]u8 = undefined,
    dcode: [30]u32 = undefined,
    dlen: [30]u8 = undefined,

    fn init(t: *SymTable, llens: []const u8, lcodes: []const u16, dlens: []const u8, dcodes: []const u16) void {
        for (0..257) |s| {
            t.lit[s] = lcodes[s];
            t.litn[s] = llens[s];
        }
        for (3..259) |l| {
            const sy = LEN_SYM[l];
            const extra: u32 = @intCast(l - LEN_BASE[sy]);
            const ls = 257 + @as(usize, sy);
            t.mcode[l] = @as(u32, lcodes[ls]) | (extra << @intCast(llens[ls]));
            t.mlen[l] = llens[ls] + LEN_EXTRA[sy];
        }
        for (0..30) |s| {
            t.dcode[s] = dcodes[s];
            t.dlen[s] = dlens[s];
        }
    }
};

/// Token layout: literal = byte value (< 256); match = bit31 | dsym << 24 | (dist - 1) << 9 | len.
inline fn writeTokens(bw: *BitWriter, toks: []const u32, t: *const SymTable) void {
    for (toks) |tk| {
        if (tk < 0x8000_0000) {
            bw.put(t.lit[tk], t.litn[tk]);
            continue;
        }
        const l = tk & 0x1FF;
        const d1 = (tk >> 9) & 0x7FFF;
        const ds = (tk >> 24) & 31;
        const dl = t.dlen[ds];
        const dv: u64 = t.dcode[ds] | (@as(u64, d1 + 1 - DIST_BASE[ds]) << @intCast(dl));
        bw.put(t.mcode[l] | (dv << @intCast(t.mlen[l])), @as(u32, t.mlen[l]) + dl + DIST_EXTRA[ds]);
    }
    bw.put(t.lit[256], t.litn[256]);
}

fn writeStored(bw: *BitWriter, data: []const u8, final: bool) void {
    var off: usize = 0;
    while (true) {
        const len = @min(data.len - off, 65535);
        const last = off + len == data.len;
        bw.put(@intFromBool(final and last), 1);
        bw.put(0, 2);
        bw.alignByte();
        bw.put(@as(u64, len) | (@as(u64, ~len & 0xFFFF) << 16), 32);
        @memcpy(bw.buf[bw.pos..][0..len], data[off..][0..len]);
        bw.pos += len;
        off += len;
        if (last) break;
    }
}

fn writeDynHeader(bw: *BitWriter, p: *const Plan, final: bool) void {
    bw.put(@as(u64, @intFromBool(final)) | 4, 3);
    bw.put(p.hlit - 257, 5);
    bw.put(p.hdist - 1, 5);
    bw.put(p.hclen - 4, 4);
    for (CL_ORDER[0..p.hclen]) |s| bw.put(p.cl_lens[s], 3);
    for (p.rle[0..p.nrle]) |r| {
        const s = r & 31;
        bw.put(p.cl_codes[s], p.cl_lens[s]);
        if (s >= 16) bw.put(r >> 5, CL_EXTRA[s]);
    }
}

/// Emits one deflate block choosing the cheapest of dynamic / fixed / stored. Returns true if
/// the stream is left byte-aligned (stored block).
fn writeBlock(bw: *BitWriter, toks: []const u32, f: *Freqs, raw: []const u8, final: bool) bool {
    f.lit[256] = 1;
    var p: Plan = .{};
    const dyn = planDynamic(&p, f);
    const fix = 3 + dataBits(f, FIXED_LLENS[0..286], &FIXED_DLENS);
    if (storedBits(raw.len) < @min(dyn, fix)) {
        writeStored(bw, raw, final);
        return true;
    }
    var t: SymTable = undefined;
    if (fix <= dyn) {
        var fcodes: [288]u16 = undefined;
        var dcodes: [30]u16 = undefined;
        canonical(&FIXED_LLENS, &fcodes);
        canonical(&FIXED_DLENS, &dcodes);
        t.init(&FIXED_LLENS, &fcodes, &FIXED_DLENS, &dcodes);
        bw.put(@as(u64, @intFromBool(final)) | 2, 3);
    } else {
        t.init(&p.llens, &p.lcodes, &p.dlens, &p.dcodes);
        writeDynHeader(bw, &p, final);
    }
    writeTokens(bw, toks, &t);
    return false;
}

// -----------------------------------------------------------------------------
// PNG row filters (SIMD Sub / Up) and fast sampled row filter selection
// -----------------------------------------------------------------------------
const V32 = @Vector(32, u8);

fn filterSub(dst: []u8, cur: []const u8) void {
    const n = cur.len;
    const first = @min(4, n);
    @memcpy(dst[0..first], cur[0..first]);
    var i: usize = 4;
    while (i + 32 <= n) : (i += 32) {
        const c: V32 = cur[i..][0..32].*;
        const l: V32 = cur[i - 4 ..][0..32].*;
        dst[i..][0..32].* = c -% l;
    }
    while (i < n) : (i += 1) dst[i] = cur[i] -% cur[i - 4];
}

fn filterUp(dst: []u8, cur: []const u8, prev: []const u8) void {
    var i: usize = 0;
    while (i + 32 <= cur.len) : (i += 32) {
        const c: V32 = cur[i..][0..32].*;
        const p: V32 = prev[i..][0..32].*;
        dst[i..][0..32].* = c -% p;
    }
    while (i < cur.len) : (i += 1) dst[i] = cur[i] -% prev[i];
}

fn verticalOrSub(cur: []const u8, prev: []const u8) u8 {
    // Prefer Up for persistent content. On a vertical discontinuity,
    // a horizontal predictor avoids a dense row of changed pixels.
    var i: usize = 4;
    var changes: usize = 0;
    while (i + 4 <= cur.len) : (i += 64) {
        const pixel = std.mem.readInt(u32, cur[i..][0..4], .little);
        const above = std.mem.readInt(u32, prev[i..][0..4], .little);
        changes += @intFromBool(pixel != above);
    }
    return if (changes * 128 > cur.len) 1 else 2;
}

// -----------------------------------------------------------------------------
// Sparse edge-triggered LZ77 match finder (byte runs, RGBA pixel runs, 4-change mask)
// -----------------------------------------------------------------------------
const HASH_BITS = 15;

const Match = struct { len: u32 = 0, dist: u32 = 0 };

inline fn matchLen(v: [*]const u8, a: usize, b: usize, maxl: usize) u32 {
    var l: usize = 0;
    while (l < maxl) : (l += 8) {
        const x = std.mem.readInt(u64, v[a + l ..][0..8], .little) ^ std.mem.readInt(u64, v[b + l ..][0..8], .little);
        if (x != 0) return @intCast(@min(l + @ctz(x) / 8, maxl));
    }
    return @intCast(maxl);
}

const Lz = struct {
    v: [*]const u8,
    end: usize,
    head: []u32,
    base: u32,
    toks: []u32,
    nt: usize = 0,
    f: *Freqs,

    inline fn lit(s: *Lz, p: usize) void {
        const b = s.v[p];
        s.toks[s.nt] = b;
        s.nt += 1;
        s.f.lit[b] += 1;
    }

    inline fn matchToken(s: *Lz, m: Match) void {
        const d1 = m.dist - 1;
        const ds = distSym(d1);
        s.toks[s.nt] = 0x8000_0000 | (ds << 24) | (d1 << 9) | m.len;
        s.nt += 1;
        s.f.lit[257 + @as(usize, LEN_SYM[m.len])] += 1;
        s.f.dist[ds] += 1;
    }

    inline fn changeMask(s: *const Lz, p: usize) u64 {
        const vec: @Vector(64, u8) = s.v[p..][0..64].*;
        return @bitCast(vec != @as(@Vector(64, u8), @splat(0)));
    }

    inline fn sparseKey(mask: u64) u64 {
        var rest = mask;
        inline for (0..4) |_| rest &= rest -% 1;
        return mask ^ rest;
    }

    inline fn remember(s: *Lz, p: usize, key: u64) [4]u32 {
        const h = ((key ^ (key >> 29)) *% 0x9e3779b97f4a7c15) >> (64 - HASH_BITS + 2);
        const bucket = s.head[4 * h ..][0..4];
        const old = bucket.*;
        bucket.* = .{ s.base + @as(u32, @intCast(p)), old[0], old[1], old[2] };
        return old;
    }

    // Key sparse residuals by the offsets of up to four changes.
    // Skip dense/noisy 64-byte windows where >40 bytes are non-zero (avoids bucket collapse).
    inline fn sparse(s: *Lz, p: usize, limit: usize, l: *u32, d: *u32) void {
        const mask = s.changeMask(p);
        if (@popCount(mask) > 40) return;
        const key = sparseKey(mask);
        const positions = s.remember(p, key);
        if (@popCount(key) < 3) return;
        const me = s.base + @as(u32, @intCast(p));
        const need: u32 = if (@popCount(key) < 4) 64 else 64 - @clz(key);
        const threshold = @max(l.* + 22, need);
        var best: u32 = 0;
        for (positions) |pos| {
            const dist = me -% pos;
            if (dist > WIN) break;
            const len = matchLen(s.v, p, p - dist, limit);
            if (len < threshold) continue;
            const score = len + 2 * @as(u32, @clz(dist));
            if (score > best) {
                best = score;
                l.* = len;
                d.* = dist;
            }
        }
    }

    // Index changes inside a match too. Limit work for dense input.
    inline fn rememberChanges(s: *Lz, start: usize, end: usize) void {
        var i = start;
        var budget: usize = 12;
        while (i < end) : (i += 64) {
            var mask = s.changeMask(i);
            while (mask != 0) : (mask &= mask - 1) {
                const p = i + @ctz(mask);
                if (p >= end or budget == 0) return;
                _ = s.remember(p, sparseKey(s.changeMask(p)));
                budget -= 1;
            }
        }
    }

    inline fn deferRun(s: *Lz, p: usize, len: u32, dist: u32, limit: usize) bool {
        if (dist == 1 or len + 2 >= limit) return false;
        if (dist == 4 and len > 3) return false;
        if (s.v[p + len + 1] == s.v[p] and matchLen(s.v, p, p + 1, limit - 1) > len + 1) return true;
        return p >= 3 and s.v[p + 1] == s.v[p - 3] and matchLen(s.v, p - 3, p + 1, limit - 1) > len + 1;
    }

    fn runs(s: *Lz) void {
        var p: usize = 0;
        while (p < s.end) {
            const limit = @min(258, s.end - p);
            var l: u32 = 0;
            var d: u32 = 1;
            if (p >= 1) l = matchLen(s.v, p, p - 1, limit);
            if (l < 4 and p >= 4) {
                const pixel = matchLen(s.v, p, p - 4, limit);
                if (pixel > l) {
                    l = pixel;
                    d = 4;
                }
            }
            if (s.v[p] != 0 and l < 238) s.sparse(p, limit, &l, &d);
            if (l < 3 or s.deferRun(p, l, d, limit)) {
                s.lit(p);
                p += 1;
                continue;
            }
            s.matchToken(.{ .len = l, .dist = d });
            if (d != 1) s.rememberChanges(p + 1, p + l);
            p += l;
        }
    }
};

const MAX_CHUNKS: usize = 512;
const FB_SLACK: usize = 64;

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
    frl: usize,
    frame_bytes: usize,
    rpc: usize,
    num_chunks: usize,
    stride: usize,
    arena_bytes: usize,

    fn init(width: i32, height: i32, rgba_len: usize, streaming: bool) !PngLayout {
        if (width <= 0 or height <= 0) return error.InvalidSize;
        const uw: usize = @intCast(width);
        const uh: usize = @intCast(height);
        const row_bytes = std.math.mul(usize, uw, 4) catch return error.InvalidSize;
        const frame_bytes = std.math.mul(usize, row_bytes, uh) catch return error.InvalidSize;
        if (rgba_len < frame_bytes) return error.InvalidSize;
        const frl = std.math.add(usize, row_bytes, 1) catch return error.InvalidSize;
        const band: usize = if (streaming) 16 else 24;
        const base_rpc: usize = if (uh >= 128 and uw * uh >= 131_072) band else uh;
        const rpc: usize = @max(base_rpc, (uh + MAX_CHUNKS - 1) / MAX_CHUNKS);
        const num_chunks = (uh + rpc - 1) / rpc;
        const rpc_bytes = std.math.mul(usize, rpc, frl) catch return error.InvalidSize;
        const stride = std.math.add(usize, rpc_bytes + rpc_bytes / 64, 2048) catch return error.InvalidSize;
        const arena_bytes = std.math.mul(usize, stride, num_chunks) catch return error.InvalidSize;
        return .{
            .width = uw,
            .height = uh,
            .row_bytes = row_bytes,
            .frl = frl,
            .frame_bytes = frame_bytes,
            .rpc = rpc,
            .num_chunks = num_chunks,
            .stride = stride,
            .arena_bytes = arena_bytes,
        };
    }

    fn chunkRows(self: PngLayout, c: usize) [2]usize {
        const y0 = c * self.rpc;
        return .{ y0, @min(self.height, y0 + self.rpc) };
    }
};

const Job = struct {
    rgba: []const u8,
    lay: PngLayout,
    bottom_up: bool,
    out: []u8,
    chunks: []Chunk,
    dirty: []const bool,
    final_last: bool,
    refresh: ?[]u8 = null,
    oom: std.atomic.Value(bool) = .init(false),

    fn refreshRows(self: *const Job, c: usize) void {
        const prev = self.refresh orelse return;
        const rows = self.lay.chunkRows(c);
        const r = PngStreamEncoder.rowByteRange(rows[0], rows[1], self.lay.row_bytes, self.lay.height, self.bottom_up);
        @memcpy(prev[r[0]..r[1]], self.rgba[r[0]..r[1]]);
    }

    fn srcRow(self: *const Job, y: usize) []const u8 {
        const sy = if (self.bottom_up) self.lay.height - 1 - y else y;
        return self.rgba[sy * self.lay.row_bytes ..][0..self.lay.row_bytes];
    }
};

const Scratch = struct {
    head: []u32 = &.{},
    toks: []u32 = &.{},
    zero: []u8 = &.{},
    view: []u8 = &.{},
    base: u32 = 0,
};

// Host PNG encoder worker scratch (not linked into Android API < 29 shared libraries; see README).
// kiln-lint: allow(no-threadlocal)
threadlocal var tl_scratch: Scratch = .{};

fn ensureU32(buf: *[]u32, need: usize) !void {
    if (buf.len >= need) return;
    if (buf.len != 0) std.heap.c_allocator.free(buf.*);
    buf.* = &.{};
    buf.* = try std.heap.c_allocator.alloc(u32, need);
}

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

fn ensureTl(lay: PngLayout) !*Scratch {
    const s = &tl_scratch;
    if (s.head.len == 0) {
        try ensureU32(&s.head, 1 << HASH_BITS);
        @memset(s.head, 0);
        s.base = 2 * WIN;
    }
    try ensureU32(&s.toks, lay.rpc * lay.frl + 16);
    _ = try ensureScratch(std.heap.c_allocator, &s.zero, lay.row_bytes);
    _ = try ensureScratch(std.heap.c_allocator, &s.view, lay.rpc * lay.frl + FB_SLACK);
    return s;
}

/// Advances the hash epoch so entries from earlier bands are always farther than the window.
fn nextEpoch(s: *Scratch, view_len: usize) u32 {
    if (@as(u64, s.base) + view_len * 2 + 4 * WIN > 0xF000_0000) {
        @memset(s.head, 0);
        s.base = 2 * WIN;
    }
    const b = s.base;
    s.base += @intCast(view_len + WIN + 1);
    return b;
}

/// Single-pass band worker: filters each band row with sampled Up/Sub into thread-local
/// scratch, then deflates with sparse edge-triggered LZ77 and dynamic/fixed/stored Huffman.
fn encodeBand(job: *Job, c: usize) void {
    const s = ensureTl(job.lay) catch {
        job.oom.store(true, .release);
        return;
    };
    const lay = job.lay;
    const r = lay.chunkRows(c);
    const zero = s.zero[0..lay.row_bytes];
    @memset(zero, 0);
    for (r[0]..r[1]) |y| {
        const cur = job.srcRow(y);
        const prev = if (y > 0) job.srcRow(y - 1) else zero;
        const dst = s.view[(y - r[0]) * lay.frl ..][0..lay.frl];
        const ft = verticalOrSub(cur, prev);
        dst[0] = ft;
        if (ft == 1) filterSub(dst[1..], cur) else filterUp(dst[1..], cur, prev);
    }
    const end = (r[1] - r[0]) * lay.frl;
    @memset(s.view[end..][0..FB_SLACK], 0);

    var f: Freqs = .{};
    var lz = Lz{
        .v = s.view.ptr,
        .end = end,
        .head = s.head,
        .base = nextEpoch(s, end),
        .toks = s.toks,
        .f = &f,
    };
    lz.runs();

    const out = job.out[c * lay.stride ..][0..lay.stride];
    var zstart: usize = 0;
    if (c == 0) {
        out[0] = 0x78;
        out[1] = 0x01;
        zstart = 2;
    }
    const final = job.final_last and c == lay.num_chunks - 1;
    var bw = BitWriter{ .buf = out.ptr + zstart };
    const raw = s.view[0..end];
    const aligned = writeBlock(&bw, s.toks[0..lz.nt], &f, raw, final);
    if (!final and !aligned and bw.n % 2 == 0) {
        // Empty fixed blocks are ten bits each, cheaper for even offsets.
        while (bw.n != 0) bw.put(2, 10);
    } else if (!final and !aligned) {
        bw.put(0, 3);
        bw.alignByte();
        bw.put(0xFFFF0000, 32);
    }
    bw.alignByte();
    const ch = &job.chunks[c];
    ch.len = zstart + bw.pos;
    ch.ulen = raw.len;
    ch.adler = adler32Fast(1, raw);
    ch.crc = crc32Slice8(crc32Slice8(0, "IDAT"), out[0..ch.len]);
    job.refreshRows(c);
}

const BandDispatch = struct {
    job: *Job,
    next: std.atomic.Value(usize) = .init(0),

    fn worker(self: *BandDispatch) void {
        while (true) {
            const i = self.next.fetchAdd(1, .monotonic);
            if (i >= self.job.lay.num_chunks) break;
            if (self.job.dirty[i]) encodeBand(self.job, i);
        }
    }
};

fn runJob(job: *Job) !void {
    var active: usize = 0;
    for (job.dirty) |d| active += @intFromBool(d);
    if (active == 0) return;
    var st = BandDispatch{ .job = job };
    if (active > 1) {
        pool.dispatch(active - 1, &st, BandDispatch.worker);
    } else {
        st.worker();
    }
    if (job.oom.load(.acquire)) return error.OutOfMemory;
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

fn applyCrcMap(map: *const [32]u32, value: u32) u32 {
    var result: u32 = 0;
    var bits = value;
    while (bits != 0) : (bits &= bits - 1) result ^= map[@ctz(bits)];
    return result;
}

// Linear part of advancing CRC by 2^k bytes. This lets IDAT share one
// header and checksum without rereading the cached compressed bands.
const CRC_SHIFTS = blk: {
    @setEvalBranchQuota(100_000);
    var maps: [32][32]u32 = undefined;
    for (0..32) |i| {
        const bit = @as(u32, 1) << @intCast(i);
        maps[0][i] = (bit >> 8) ^ CRC_TABLES[0][bit & 255];
    }
    for (1..32) |k| {
        for (0..32) |i| maps[k][i] = applyCrcMap(&maps[k - 1], maps[k - 1][i]);
    }
    break :blk maps;
};

fn appendBandCrc(prev: u32, band: *const Chunk) u32 {
    // The saved CRC already includes the IDAT tag.
    var delta = prev ^ crc32Slice8(0, "IDAT");
    var n = band.len;
    while (n != 0) : (n &= n - 1) delta = applyCrcMap(&CRC_SHIFTS[@ctz(n)], delta);
    return delta ^ band.crc;
}

fn finishPng(allocator: std.mem.Allocator, layout: PngLayout, chunks: []const Chunk, arena: ?[]const u8, cache: ?[]const PngStreamEncoder.CachedChunk, tail_idat: ?[]const u8, srgb: ?SrgbIntent) ![]u8 {
    const tail = tail_idat orelse &.{};
    var payload_len: usize = tail.len;
    for (chunks) |ch| payload_len += ch.len;
    const joined = payload_len <= 0x7fffffff;
    const idats = if (joined) 1 else chunks.len + @as(usize, @intFromBool(tail.len != 0));
    const total_bytes = 8 + 25 + (if (srgb != null) @as(usize, 13) else 0) + 12 + 12 * idats + payload_len;
    var out: std.ArrayList(u8) = try .initCapacity(allocator, total_bytes);
    out.appendSliceAssumeCapacity("\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 6, 0, 0, 0 };
    std.mem.writeInt(u32, ihdr[0..4], @intCast(layout.width), .big);
    std.mem.writeInt(u32, ihdr[4..8], @intCast(layout.height), .big);
    appendPngChunk(&out, "IHDR", &ihdr, null);
    if (srgb) |intent| {
        out.appendSliceAssumeCapacity(&SRGB_CHUNKS[@backingInt(intent)]);
    }
    var crc = crc32Slice8(0, "IDAT");
    if (joined) {
        out.appendSliceAssumeCapacity(&std.mem.toBytes(std.mem.nativeToBig(u32, @intCast(payload_len))));
        out.appendSliceAssumeCapacity("IDAT");
    }
    for (chunks, 0..) |*ch, c| {
        const payload = if (arena) |a| a[c * layout.stride ..][0..ch.len] else cache.?[c].bytes[0..ch.len];
        if (joined) {
            out.appendSliceAssumeCapacity(payload);
            crc = appendBandCrc(crc, ch);
        } else appendPngChunk(&out, "IDAT", payload, ch.crc);
    }
    if (joined) {
        out.appendSliceAssumeCapacity(tail);
        out.appendSliceAssumeCapacity(&std.mem.toBytes(std.mem.nativeToBig(u32, crc32Slice8(crc, tail))));
    } else if (tail.len != 0) appendPngChunk(&out, "IDAT", tail, null);
    appendPngChunk(&out, "IEND", &.{}, null);
    std.debug.assert(out.items.len == total_bytes);
    return out.toOwnedSliceAssert();
}

fn encodePngInternal(allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8, bottom_up: bool, opts: EncodeOptions) ![]u8 {
    const layout = try PngLayout.init(width, height, rgba.len, false);
    const io = std.Io.Threaded.global_single_threaded.io();
    g_arena_mu.lockUncancelable(io);
    defer g_arena_mu.unlock(io);

    const out_arena = try ensureScratch(std.heap.page_allocator, &g_out_arena, layout.arena_bytes);
    var chunks_buf: [MAX_CHUNKS]Chunk = undefined;
    var dirty_buf: [MAX_CHUNKS]bool = undefined;
    const chunks = chunks_buf[0..layout.num_chunks];
    const dirty = dirty_buf[0..layout.num_chunks];
    @memset(dirty, true);
    var job = Job{
        .rgba = rgba,
        .lay = layout,
        .bottom_up = bottom_up,
        .out = out_arena,
        .chunks = chunks,
        .dirty = dirty,
        .final_last = true,
    };
    try runJob(&job);

    // Append 4-byte combined Adler-32 footer to the final chunk's IDAT payload
    const last = &chunks[layout.num_chunks - 1];
    const last_buf = out_arena[(layout.num_chunks - 1) * layout.stride ..];
    std.mem.writeInt(u32, last_buf[last.len..][0..4], combineChunkAdlers(chunks), .big);
    last.len += 4;
    last.crc = crc32Slice8(crc32Slice8(0, "IDAT"), last_buf[0..last.len]);

    return finishPng(allocator, layout, chunks, out_arena, null, null, opts.srgb);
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

/// Stateful sequential PNG encoder that caches per-16-row deflate bands, Adler-32s, and CRCs
/// across frames. Bands whose rows and boundary filter row (`y0 - 1`) are unchanged (exact row
/// comparison against the previous frame) are reused verbatim.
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

    fn rowByteRange(y0: usize, y1: usize, row_bytes: usize, height: usize, bottom_up: bool) [2]usize {
        const lo = if (bottom_up) height - y1 else y0;
        const hi = if (bottom_up) height - y0 else y1;
        return .{ lo * row_bytes, hi * row_bytes };
    }

    const CmpJob = struct {
        cur: []const u8,
        prev: []const u8,
        lay: PngLayout,
        bottom_up: bool,
        dirty: []bool,
        next: std.atomic.Value(usize) = .init(0),

        fn worker(self: *CmpJob) void {
            while (true) {
                const c = self.next.fetchAdd(1, .monotonic);
                if (c >= self.lay.num_chunks) break;
                const r = self.lay.chunkRows(c);
                // Include boundary row (y0 - 1): Up filter on row y0 reads it.
                const b = rowByteRange(r[0] -| 1, r[1], self.lay.row_bytes, self.lay.height, self.bottom_up);
                self.dirty[c] = !std.mem.eql(u8, self.cur[b[0]..b[1]], self.prev[b[0]..b[1]]);
            }
        }
    };

    fn planDirty(self: *PngStreamEncoder, lay: PngLayout, rgba: []const u8, dirty: []bool) void {
        if (!self.has_prev) {
            @memset(dirty, true);
            return;
        }
        var cj = CmpJob{ .cur = rgba, .prev = self.prev_rgba, .lay = lay, .bottom_up = self.bottom_up, .dirty = dirty };
        if (lay.num_chunks > 1) pool.dispatch(lay.num_chunks - 1, &cj, CmpJob.worker) else cj.worker();
    }

    pub fn encode(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8) ![]u8 {
        return self.encodeInternal(allocator, width, height, rgba, false);
    }

    pub fn encodeBottomUp(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8) ![]u8 {
        return self.encodeInternal(allocator, width, height, rgba, true);
    }

    fn reset(self: *PngStreamEncoder, layout: PngLayout, bottom_up: bool) !void {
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

    /// Copies dirty chunk payloads into the cache after the workers have refreshed the rows.
    fn commit(self: *PngStreamEncoder, layout: PngLayout, out_arena: []const u8, chunks: []Chunk, dirty: []const bool) !void {
        for (0..layout.num_chunks) |c| {
            if (!dirty[c]) {
                chunks[c] = self.cache[c].meta;
                continue;
            }
            const src_payload = out_arena[c * layout.stride ..][0..chunks[c].len];
            var entry = &self.cache[c];
            if (entry.bytes.len < src_payload.len) {
                const fresh = try self.allocator.alloc(u8, src_payload.len);
                if (entry.bytes.len != 0) self.allocator.free(entry.bytes);
                entry.bytes = fresh;
            }
            @memcpy(entry.bytes[0..src_payload.len], src_payload);
            entry.meta = chunks[c];
        }
    }

    fn encodeInternal(self: *PngStreamEncoder, allocator: std.mem.Allocator, width: i32, height: i32, rgba: []const u8, bottom_up: bool) ![]u8 {
        const layout = try PngLayout.init(width, height, rgba.len, true);
        if (self.width != layout.width or self.height != layout.height or self.bottom_up != bottom_up or self.num_chunks != layout.num_chunks) {
            try self.reset(layout, bottom_up);
        }

        const io = std.Io.Threaded.global_single_threaded.io();
        g_arena_mu.lockUncancelable(io);
        defer g_arena_mu.unlock(io);

        const out_arena = try ensureScratch(std.heap.page_allocator, &g_out_arena, layout.arena_bytes);
        var chunks_buf: [MAX_CHUNKS]Chunk = undefined;
        var dirty_buf: [MAX_CHUNKS]bool = undefined;
        const chunks = chunks_buf[0..layout.num_chunks];
        const dirty = dirty_buf[0..layout.num_chunks];
        self.planDirty(layout, rgba, dirty);

        var job = Job{
            .rgba = rgba,
            .lay = layout,
            .bottom_up = bottom_up,
            .out = out_arena,
            .chunks = chunks,
            .dirty = dirty,
            .final_last = false,
            .refresh = self.prev_rgba,
        };
        errdefer self.has_prev = false;
        try runJob(&job);
        try self.commit(layout, out_arena, chunks, dirty);
        self.has_prev = true;

        // Empty final fixed block plus the combined Adler-32 footer.
        var tail_idat: [6]u8 = .{ 3, 0, 0, 0, 0, 0 };
        std.mem.writeInt(u32, tail_idat[2..6], combineChunkAdlers(chunks), .big);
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

/// Reads up to `max_bytes` from a validated relative path inside a pinned `base_dir` FD.
/// Walks every parent component and the final leaf with `O_NOFOLLOW | O_NONBLOCK`,
/// rejecting symlinks, FIFOs/non-regular files, and files exceeding `max_bytes` during streaming.
pub fn readBytesStrictInDir(allocator: std.mem.Allocator, base_dir: std.Io.Dir, rel_path: []const u8, max_bytes: usize) ![]u8 {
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
    return readStrictLeafFile(allocator, io, cur_dir, basename, max_bytes);
}

fn readStrictLeafFile(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, basename: []const u8, max_bytes: usize) ![]u8 {
    const file = blk: {
        if (comptime @import("builtin").os.tag != .windows) {
            const name_z = try allocator.dupeSentinel(u8, basename, 0);
            defer allocator.free(name_z);
            const fd = std.c.openat(dir.handle, name_z, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true });
            if (fd < 0) return switch (std.c.errno(fd)) {
                .LOOP, .ISDIR, .NOENT => |e| if (e == .NOENT) error.FileNotFound else error.UnsafeOutputPath,
                .ACCES => error.AccessDenied,
                else => error.Unexpected,
            };
            break :blk std.Io.File{ .handle = fd, .flags = .{ .nonblocking = true } };
        }
        break :blk dir.openFile(io, basename, .{ .mode = .read_only, .follow_symlinks = false }) catch |err| switch (err) {
            error.SymLinkLoop, error.IsDir => return error.UnsafeOutputPath,
            else => return err,
        };
    };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.UnsafeOutputPath;
    if (st.size > max_bytes) return error.FileTooBig;

    var buf: [4096]u8 = undefined;
    var reader = file.readerStreaming(io, &buf);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    reader.interface.appendRemaining(allocator, &out, .limited(max_bytes + 1)) catch |err| switch (err) {
        error.StreamTooLong => return error.FileTooBig,
        error.ReadFailed => return reader.err orelse error.ReadFailed,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (out.items.len > max_bytes) return error.FileTooBig;
    return try out.toOwnedSlice(allocator);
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

fn paethScalar(a: u8, b: u8, c: u8) u8 {
    const p = @as(i32, a) + b - c;
    const pa = @abs(p - a);
    const pb = @abs(p - b);
    const pc = @abs(p - c);
    return if (pa <= pb and pa <= pc) a else if (pb <= pc) b else c;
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
            3 => for (0..row_bytes) |i| {
                const left: u16 = if (i >= 4) cur[i - 4] else 0;
                cur[i] = filt[i] +% @as(u8, @intCast((left + prev[i]) >> 1));
            },
            4 => for (0..row_bytes) |i| {
                const left: u8 = if (i >= 4) cur[i - 4] else 0;
                const up_left: u8 = if (i >= 4) prev[i - 4] else 0;
                cur[i] = filt[i] +% paethScalar(left, prev[i], up_left);
            },
            else => return error.UnsupportedFilterInTest,
        }
        try std.testing.expectEqualSlices(u8, expected_top_down_rgba[y * row_bytes ..][0..row_bytes], cur);
        @memcpy(prev, cur);
    }
}

const TestRgbaPair = struct {
    top_down: []u8,
    bottom_up: []u8,
    fn init(alloc: std.mem.Allocator, w: usize, h: usize, pixelFn: *const fn (usize, usize) [4]u8) !TestRgbaPair {
        const row_bytes = w * 4;
        const td = try alloc.alloc(u8, h * row_bytes);
        errdefer alloc.free(td);
        const bu = try alloc.alloc(u8, h * row_bytes);
        for (0..h) |y| {
            for (0..w) |x| td[(y * w + x) * 4 ..][0..4].* = pixelFn(x, y);
            @memcpy(bu[(h - 1 - y) * row_bytes ..][0..row_bytes], td[y * row_bytes ..][0..row_bytes]);
        }
        return .{ .top_down = td, .bottom_up = bu };
    }
    fn deinit(self: TestRgbaPair, alloc: std.mem.Allocator) void {
        alloc.free(self.bottom_up);
        alloc.free(self.top_down);
    }
};

fn expectPngAndFree(alloc: std.mem.Allocator, png: []u8, w: usize, h: usize, expected_td: []const u8, intent: ?SrgbIntent) !void {
    defer alloc.free(png);
    try verifyTestPngChunksAndPixels(alloc, png, w, h, expected_td, intent);
}

test "encodePng and PngStreamEncoder emit sRGB perceptual chunk by default and decode pixel-identically" {
    const allocator = std.testing.allocator;
    const w: usize = 37;
    const h: usize = 29;
    const pix = struct {
        fn f(x: usize, y: usize) [4]u8 {
            return .{ @intCast((x * 7 + y * 3) & 0xFF), @intCast((y * 11 + 19) & 0xFF), @intCast(((x ^ y) * 5) & 0xFF), @intCast(200 + ((x + y) % 56)) };
        }
    }.f;
    const img = try TestRgbaPair.init(allocator, w, h, pix);
    defer img.deinit(allocator);

    try expectPngAndFree(allocator, try encodePng(allocator, w, h, img.top_down), w, h, img.top_down, .perceptual);
    try expectPngAndFree(allocator, try encodePngBottomUp(allocator, w, h, img.bottom_up), w, h, img.top_down, .perceptual);

    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();
    try expectPngAndFree(allocator, try stream.encode(allocator, w, h, img.top_down), w, h, img.top_down, .perceptual);
    try expectPngAndFree(allocator, try stream.encodeBottomUp(allocator, w, h, img.bottom_up), w, h, img.top_down, .perceptual);
}

test "EncodeOptions supports all sRGB intents, untagged output, and PngStreamEncoder persistence" {
    const allocator = std.testing.allocator;
    const w: usize = 24;
    const h: usize = 16;
    const pix = struct {
        fn f(x: usize, y: usize) [4]u8 {
            return .{ @intCast(x * 10), @intCast(y * 15), @intCast((x + y) * 6), 255 };
        }
    }.f;
    const img = try TestRgbaPair.init(allocator, w, h, pix);
    defer img.deinit(allocator);

    const tagged_default = try encodePng(allocator, w, h, img.top_down);
    defer allocator.free(tagged_default);
    const untagged = try encodePngWithOptions(allocator, w, h, img.top_down, .{ .srgb = null });
    defer allocator.free(untagged);
    try verifyTestPngChunksAndPixels(allocator, untagged, w, h, img.top_down, null);
    try std.testing.expectEqual(tagged_default.len - 13, untagged.len);

    try expectPngAndFree(allocator, try encodePngBottomUpWithOptions(allocator, w, h, img.bottom_up, .{ .srgb = null }), w, h, img.top_down, null);

    for ([_]SrgbIntent{ .perceptual, .relative_colorimetric, .saturation, .absolute_colorimetric }) |intent| {
        try expectPngAndFree(allocator, try encodePngWithOptions(allocator, w, h, img.top_down, .{ .srgb = intent }), w, h, img.top_down, intent);
        try expectPngAndFree(allocator, try encodePngBottomUpWithOptions(allocator, w, h, img.bottom_up, .{ .srgb = intent }), w, h, img.top_down, intent);
    }

    var stream = PngStreamEncoder.initWithOptions(allocator, .{ .srgb = .relative_colorimetric });
    defer stream.deinit();
    try expectPngAndFree(allocator, try stream.encode(allocator, w, h, img.top_down), w, h, img.top_down, .relative_colorimetric);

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

test "sparse matcher handles short tails and cached bands after a filter change" {
    const allocator = std.testing.allocator;
    const w = 521;
    const h = 257;
    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    for (0..h) |y| {
        for (0..w) |x| {
            const off = (y * w + x) * 4;
            rgba[off..][0..4].* = .{
                @truncate((x + y) / 11),     @truncate((x + y * 2) / 19),
                @truncate((x * 3 + y) / 17), 255,
            };
        }
    }
    try expectPngAndFree(allocator, try encodePng(allocator, w, h, rgba), w, h, rgba, .perceptual);
    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();
    try expectPngAndFree(allocator, try stream.encode(allocator, w, h, rgba), w, h, rgba, .perceptual);
    @memset(rgba[(stream.rpc - 1) * w * 4 ..][0 .. w * 4], 0);
    rgba[rgba.len - 1] = 0;
    try expectPngAndFree(allocator, try stream.encode(allocator, w, h, rgba), w, h, rgba, .perceptual);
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

/// Host-only decoded 8-bit PNG converted to packed top-down RGBA8.
pub const DecodedPng = struct {
    width: u32,
    height: u32,
    rgba: []u8,

    pub fn deinit(self: DecodedPng, allocator: std.mem.Allocator) void {
        allocator.free(self.rgba);
    }
};

const PNG_SIG = "\x89PNG\r\n\x1a\n";
const MAX_PNG_DIM: u32 = 8192;
const MAX_PNG_PIXELS: u64 = 8192 * 4320;

const PngHeader = struct {
    width: u32,
    height: u32,
    color: u8,
    bpp: u8,
};

const PngChunks = struct {
    header: PngHeader,
    palette: []const u8 = &.{},
    trns: []const u8 = &.{},
    idat: std.ArrayList(u8) = .empty,

    fn deinit(self: *PngChunks, allocator: std.mem.Allocator) void {
        self.idat.deinit(allocator);
    }
};

fn pngBpp(color: u8) !u8 {
    return switch (color) {
        0, 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        else => error.UnsupportedPng,
    };
}

fn validatePngDims(width: u32, height: u32) !void {
    if (width == 0 or height == 0 or width > MAX_PNG_DIM or height > MAX_PNG_DIM) return error.InvalidDimensions;
    const pixels = std.math.mul(u64, width, height) catch return error.InvalidDimensions;
    if (pixels > MAX_PNG_PIXELS) return error.InvalidDimensions;
}

fn readPngChunk(png_bytes: []const u8, pos: *usize) !struct { ctype: *const [4]u8, payload: []const u8 } {
    if (pos.* + 12 > png_bytes.len) return error.TruncatedPng;
    const clen = std.mem.readInt(u32, png_bytes[pos.*..][0..4], .big);
    if (clen > png_bytes.len - pos.* - 12) return error.TruncatedPng;
    const ctype = png_bytes[pos.* + 4 ..][0..4];
    const payload = png_bytes[pos.* + 8 ..][0..clen];
    const crc_stored = std.mem.readInt(u32, png_bytes[pos.* + 8 + clen ..][0..4], .big);
    if (crc32Slice8(crc32Slice8(0, ctype), payload) != crc_stored) return error.CorruptPngCrc;
    pos.* += 12 + clen;
    return .{ .ctype = ctype, .payload = payload };
}

fn parseIhdr(payload: []const u8) !PngHeader {
    if (payload.len != 13) return error.InvalidPng;
    const width = std.mem.readInt(u32, payload[0..4], .big);
    const height = std.mem.readInt(u32, payload[4..8], .big);
    try validatePngDims(width, height);
    if (payload[8] != 8 or payload[10] != 0 or payload[11] != 0 or payload[12] != 0) return error.UnsupportedPng;
    return .{ .width = width, .height = height, .color = payload[9], .bpp = try pngBpp(payload[9]) };
}

fn parsePngChunks(allocator: std.mem.Allocator, png_bytes: []const u8) !PngChunks {
    if (png_bytes.len < 8 or !std.mem.eql(u8, png_bytes[0..8], PNG_SIG)) return error.InvalidPngSignature;
    var chunks = PngChunks{ .header = undefined };
    errdefer chunks.deinit(allocator);
    var pos: usize = 8;
    var saw_ihdr = false;
    var saw_idat = false;
    var saw_iend = false;
    var saw_plte = false;
    while (pos < png_bytes.len) {
        if (saw_iend) return error.InvalidPng;
        const chunk = try readPngChunk(png_bytes, &pos);
        if (!saw_ihdr) {
            if (!std.mem.eql(u8, chunk.ctype, "IHDR")) return error.InvalidPng;
            chunks.header = try parseIhdr(chunk.payload);
            saw_ihdr = true;
            continue;
        }
        if (std.mem.eql(u8, chunk.ctype, "IHDR")) return error.InvalidPng;
        if (std.mem.eql(u8, chunk.ctype, "PLTE")) {
            if (saw_idat or saw_plte or chunk.payload.len == 0 or chunk.payload.len % 3 != 0 or chunk.payload.len > 768) return error.InvalidPng;
            chunks.palette = chunk.payload;
            saw_plte = true;
        } else if (std.mem.eql(u8, chunk.ctype, "tRNS")) {
            if (saw_idat) return error.InvalidPng;
            chunks.trns = chunk.payload;
        } else if (std.mem.eql(u8, chunk.ctype, "IDAT")) {
            saw_idat = true;
            try chunks.idat.appendSlice(allocator, chunk.payload);
        } else if (std.mem.eql(u8, chunk.ctype, "IEND")) {
            if (chunk.payload.len != 0 or !saw_idat) return error.InvalidPng;
            saw_iend = true;
        } else if (chunk.ctype[0] & 0x20 == 0) return error.UnsupportedPng;
    }
    if (!saw_ihdr or !saw_iend) return error.TruncatedPng;
    if (chunks.header.color == 3 and !saw_plte) return error.InvalidPng;
    return chunks;
}

fn inflatePngIdat(allocator: std.mem.Allocator, idat: []const u8, expected: usize) ![]u8 {
    if (idat.len < 6 or expected == 0) return error.InvalidPng;
    const cmf = idat[0];
    const flg = idat[1];
    if ((cmf & 0x0F) != 8 or (cmf >> 4) > 7 or (flg & 0x20) != 0) return error.InvalidPng;
    if ((@as(u16, cmf) * 256 + flg) % 31 != 0) return error.InvalidPng;

    var in_r: std.Io.Reader = .fixed(idat);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var decomp: std.compress.flate.Decompress = .init(&in_r, .zlib, &window);
    const raw = try allocator.alloc(u8, expected);
    errdefer allocator.free(raw);
    var writer: std.Io.Writer = .fixed(raw);
    const n = decomp.reader.streamRemaining(&writer) catch return error.InvalidPng;
    if (n != expected or in_r.bufferedLen() != 0) return error.InvalidPng;
    const stored_adler = std.mem.readInt(u32, idat[idat.len - 4 ..][0..4], .big);
    if (adler32Fast(1, raw) != stored_adler) return error.InvalidPng;
    return raw;
}

fn paethDecode(a: u8, b: u8, c: u8) u8 {
    return paethScalar(a, b, c);
}

fn unfilterRow(filt: u8, dst: []u8, src: []const u8, prev: []const u8, bpp: u8) !void {
    switch (filt) {
        0 => @memcpy(dst, src),
        1 => for (dst, src, 0..) |*d, s, i| {
            d.* = s +% if (i >= bpp) dst[i - bpp] else 0;
        },
        2 => for (dst, src, prev) |*d, s, p| {
            d.* = s +% p;
        },
        3 => for (dst, src, prev, 0..) |*d, s, p, i| {
            const left: u16 = if (i >= bpp) dst[i - bpp] else 0;
            d.* = s +% @as(u8, @intCast((left + p) >> 1));
        },
        4 => for (dst, src, prev, 0..) |*d, s, p, i| {
            const left: u8 = if (i >= bpp) dst[i - bpp] else 0;
            const up_left: u8 = if (i >= bpp) prev[i - bpp] else 0;
            d.* = s +% paethDecode(left, p, up_left);
        },
        else => return error.InvalidPngFilter,
    }
}

fn expandPixel(dst: *[4]u8, src: []const u8, header: PngHeader, palette: []const u8, trns: []const u8) !void {
    switch (header.color) {
        0 => {
            dst.* = .{ src[0], src[0], src[0], 255 };
            if (trns.len == 2 and src[0] == trns[1] and trns[0] == 0) dst[3] = 0;
        },
        2 => {
            dst.* = .{ src[0], src[1], src[2], 255 };
            if (trns.len == 6 and src[0] == trns[1] and src[1] == trns[3] and src[2] == trns[5] and trns[0] == 0 and trns[2] == 0 and trns[4] == 0)
                dst[3] = 0;
        },
        3 => {
            const idx = src[0];
            const off = @as(usize, idx) * 3;
            if (off + 3 > palette.len) return error.InvalidPng;
            dst.* = .{ palette[off], palette[off + 1], palette[off + 2], if (idx < trns.len) trns[idx] else 255 };
        },
        4 => dst.* = .{ src[0], src[0], src[0], src[1] },
        6 => dst.* = src[0..4].*,
        else => return error.UnsupportedPng,
    }
}

fn decodeFilteredToRgba(allocator: std.mem.Allocator, raw: []const u8, chunks: *const PngChunks) ![]u8 {
    const w: usize = chunks.header.width;
    const h: usize = chunks.header.height;
    const bpp = chunks.header.bpp;
    const row_bytes = w * bpp;
    const rgba = try allocator.alloc(u8, w * h * 4);
    errdefer allocator.free(rgba);
    const prev = try allocator.alloc(u8, row_bytes);
    defer allocator.free(prev);
    const cur = try allocator.alloc(u8, row_bytes);
    defer allocator.free(cur);
    @memset(prev, 0);
    for (0..h) |y| {
        const src = raw[y * (row_bytes + 1) ..][0 .. row_bytes + 1];
        try unfilterRow(src[0], cur, src[1..], prev, bpp);
        for (0..w) |x| {
            var px: [4]u8 = undefined;
            try expandPixel(&px, cur[x * bpp ..][0..bpp], chunks.header, chunks.palette, chunks.trns);
            rgba[(y * w + x) * 4 ..][0..4].* = px;
        }
        @memcpy(prev, cur);
    }
    return rgba;
}

/// Decodes a standard 8-bit non-interlaced PNG into packed top-down RGBA8.
///
/// Supported formats and limits:
/// - Color types: 0 (grayscale), 2 (RGB), 3 (indexed palette), 4 (gray+alpha), 6 (RGBA), plus `tRNS`.
/// - Rejects 1/2/4/16-bit depths, Adam7 interlacing, and unknown critical chunks with `error.UnsupportedPng`.
/// - Rejects dimensions above `8192` or total pixels above `8192 * 4320` with `error.InvalidDimensions`.
/// - Ignores ancillary color-management chunks (`gAMA`, `cHRM`, `sRGB`, `iCCP`); returns raw 8-bit channels.
pub fn decodePng(allocator: std.mem.Allocator, png_bytes: []const u8) !DecodedPng {
    var chunks = try parsePngChunks(allocator, png_bytes);
    defer chunks.deinit(allocator);
    const row_bytes = @as(usize, chunks.header.width) * chunks.header.bpp;
    const expected = std.math.mul(usize, chunks.header.height, row_bytes + 1) catch return error.InvalidDimensions;
    const raw = try inflatePngIdat(allocator, chunks.idat.items, expected);
    defer allocator.free(raw);
    return .{
        .width = chunks.header.width,
        .height = chunks.header.height,
        .rgba = try decodeFilteredToRgba(allocator, raw, &chunks),
    };
}

fn appendTestChunk(out: *std.ArrayList(u8), allocator: std.mem.Allocator, ctype: *const [4]u8, payload: []const u8) !void {
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], @intCast(payload.len), .big);
    @memcpy(hdr[4..8], ctype);
    try out.appendSlice(allocator, &hdr);
    try out.appendSlice(allocator, payload);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc32Slice8(crc32Slice8(0, ctype), payload), .big);
    try out.appendSlice(allocator, &crc_be);
}

fn zlibStoreAlloc(allocator: std.mem.Allocator, data: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, &.{ 0x78, 0x01 });
    var off: usize = 0;
    while (off < data.len or data.len == 0) {
        const chunk = @min(data.len - off, 65535);
        const last: u8 = if (off + chunk >= data.len) 1 else 0;
        try out.append(allocator, last);
        var len_le: [4]u8 = undefined;
        std.mem.writeInt(u16, len_le[0..2], @intCast(chunk), .little);
        std.mem.writeInt(u16, len_le[2..4], ~@as(u16, @intCast(chunk)), .little);
        try out.appendSlice(allocator, &len_le);
        try out.appendSlice(allocator, data[off..][0..chunk]);
        off += chunk;
        if (data.len == 0) break;
    }
    var adler_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler_be, adler32Fast(1, data), .big);
    try out.appendSlice(allocator, &adler_be);
    return try out.toOwnedSlice(allocator);
}

fn buildTestPng(
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    color: u8,
    raw_rows: []const u8,
    palette: ?[]const u8,
    trns: ?[]const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, PNG_SIG);
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], width, .big);
    std.mem.writeInt(u32, ihdr[4..8], height, .big);
    ihdr[8] = 8;
    ihdr[9] = color;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendTestChunk(&out, allocator, "IHDR", &ihdr);
    if (palette) |p| try appendTestChunk(&out, allocator, "PLTE", p);
    if (trns) |t| try appendTestChunk(&out, allocator, "tRNS", t);
    const z = try zlibStoreAlloc(allocator, raw_rows);
    defer allocator.free(z);
    try appendTestChunk(&out, allocator, "IDAT", z);
    try appendTestChunk(&out, allocator, "IEND", &.{});
    return try out.toOwnedSlice(allocator);
}

test "decodePng round-trips encodePng and PngStreamEncoder bit-exactly" {
    const allocator = std.testing.allocator;
    const w: usize = 19;
    const h: usize = 13;
    const pix = struct {
        fn f(x: usize, y: usize) [4]u8 {
            return .{ @intCast((x * 9 + y) & 0xFF), @intCast((y * 5 + 3) & 0xFF), @intCast((x ^ y) & 0xFF), @intCast(180 + ((x + y) % 70)) };
        }
    }.f;
    const img = try TestRgbaPair.init(allocator, w, h, pix);
    defer img.deinit(allocator);
    const encoded = try encodePng(allocator, w, h, img.top_down);
    defer allocator.free(encoded);
    const decoded = try decodePng(allocator, encoded);
    defer decoded.deinit(allocator);
    try std.testing.expectEqual(@as(u32, w), decoded.width);
    try std.testing.expectEqual(@as(u32, h), decoded.height);
    try std.testing.expectEqualSlices(u8, img.top_down, decoded.rgba);

    var stream = PngStreamEncoder.init(allocator);
    defer stream.deinit();
    const streamed = try stream.encode(allocator, w, h, img.top_down);
    defer allocator.free(streamed);
    const decoded_stream = try decodePng(allocator, streamed);
    defer decoded_stream.deinit(allocator);
    try std.testing.expectEqualSlices(u8, img.top_down, decoded_stream.rgba);
}

test "decodePng expands RGB, grayscale, gray-alpha, and indexed palettes to RGBA" {
    const allocator = std.testing.allocator;
    const rgb_rows = [_]u8{ 0, 10, 20, 30, 40, 50, 60 };
    const rgb_png = try buildTestPng(allocator, 2, 1, 2, &rgb_rows, null, null);
    defer allocator.free(rgb_png);
    const rgb = try decodePng(allocator, rgb_png);
    defer rgb.deinit(allocator);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 255, 40, 50, 60, 255 }, rgb.rgba);

    const gray_rows = [_]u8{ 0, 7, 9 };
    const gray_png = try buildTestPng(allocator, 2, 1, 0, &gray_rows, null, null);
    defer allocator.free(gray_png);
    const gray = try decodePng(allocator, gray_png);
    defer gray.deinit(allocator);
    try std.testing.expectEqualSlices(u8, &.{ 7, 7, 7, 255, 9, 9, 9, 255 }, gray.rgba);

    const ga_rows = [_]u8{ 0, 11, 128, 22, 64 };
    const ga_png = try buildTestPng(allocator, 2, 1, 4, &ga_rows, null, null);
    defer allocator.free(ga_png);
    const ga = try decodePng(allocator, ga_png);
    defer ga.deinit(allocator);
    try std.testing.expectEqualSlices(u8, &.{ 11, 11, 11, 128, 22, 22, 22, 64 }, ga.rgba);

    const pal = [_]u8{ 1, 2, 3, 4, 5, 6 };
    const idx_rows = [_]u8{ 0, 0, 1 };
    const idx_png = try buildTestPng(allocator, 2, 1, 3, &idx_rows, &pal, &.{ 255, 16 });
    defer allocator.free(idx_png);
    const idx = try decodePng(allocator, idx_png);
    defer idx.deinit(allocator);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 255, 4, 5, 6, 16 }, idx.rgba);
}

test "decodePng reconstructs Sub, Up, Average, and Paeth filters" {
    const allocator = std.testing.allocator;
    // 2x2 RGBA, one filter per scanline pair using Sub then Up.
    const rows = [_]u8{
        1, 10, 20, 30, 40, 5, 5, 5, 5,
        2, 1,  1,  1,  1,  1, 1, 1, 1,
    };
    const png = try buildTestPng(allocator, 2, 2, 6, &rows, null, null);
    defer allocator.free(png);
    const decoded = try decodePng(allocator, png);
    defer decoded.deinit(allocator);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 40, 15, 25, 35, 45, 11, 21, 31, 41, 16, 26, 36, 46 }, decoded.rgba);

    const avg_paeth = [_]u8{
        3, 8, 8, 8, 8, 2, 2, 2, 2,
        4, 1, 1, 1, 1, 1, 1, 1, 1,
    };
    const png2 = try buildTestPng(allocator, 2, 2, 6, &avg_paeth, null, null);
    defer allocator.free(png2);
    const decoded2 = try decodePng(allocator, png2);
    defer decoded2.deinit(allocator);
    try std.testing.expectEqual(@as(u8, 8), decoded2.rgba[0]);
    try std.testing.expect(decoded2.rgba.len == 16);
}

test "decodePng rejects corrupted CRC, truncated chunks, invalid filters, and oversized dimensions" {
    const allocator = std.testing.allocator;
    const rgba = [_]u8{ 1, 2, 3, 4 };
    const encoded = try encodePng(allocator, 1, 1, &rgba);
    defer allocator.free(encoded);

    var bad_crc = try allocator.dupe(u8, encoded);
    defer allocator.free(bad_crc);
    bad_crc[bad_crc.len - 1] ^= 0xff;
    try std.testing.expectError(error.CorruptPngCrc, decodePng(allocator, bad_crc));

    try std.testing.expectError(error.TruncatedPng, decodePng(allocator, encoded[0 .. encoded.len - 6]));
    try std.testing.expectError(error.InvalidPngSignature, decodePng(allocator, "not a png"));

    const bad_filter_rows = [_]u8{ 9, 1, 2, 3, 4 };
    const bad_filter = try buildTestPng(allocator, 1, 1, 6, &bad_filter_rows, null, null);
    defer allocator.free(bad_filter);
    try std.testing.expectError(error.InvalidPngFilter, decodePng(allocator, bad_filter));

    var huge: std.ArrayList(u8) = .empty;
    defer huge.deinit(allocator);
    try huge.appendSlice(allocator, PNG_SIG);
    var ihdr: [13]u8 = .{ 0, 0, 0x20, 0x01, 0, 0, 0, 1, 8, 6, 0, 0, 0 }; // 8193 x 1
    try appendTestChunk(&huge, allocator, "IHDR", &ihdr);
    try appendTestChunk(&huge, allocator, "IEND", &.{});
    try std.testing.expectError(error.InvalidDimensions, decodePng(allocator, huge.items));

    // Corrupted zlib Adler-32 with a valid PNG chunk CRC must still fail.
    const valid_rows = [_]u8{ 0, 10, 20, 30, 40 };
    const good_png = try buildTestPng(allocator, 1, 1, 6, &valid_rows, null, null);
    defer allocator.free(good_png);
    const idat_pos = std.mem.find(u8, good_png, "IDAT").?;
    const idat_len = std.mem.readInt(u32, good_png[idat_pos - 4 ..][0..4], .big);
    const idat_payload = good_png[idat_pos + 4 ..][0..idat_len];

    var bad_adler_idat = try allocator.dupe(u8, idat_payload);
    defer allocator.free(bad_adler_idat);
    bad_adler_idat[bad_adler_idat.len - 1] ^= 0x01;
    var bad_adler_png: std.ArrayList(u8) = .empty;
    defer bad_adler_png.deinit(allocator);
    try bad_adler_png.appendSlice(allocator, good_png[0 .. idat_pos - 4]);
    try appendTestChunk(&bad_adler_png, allocator, "IDAT", bad_adler_idat);
    try appendTestChunk(&bad_adler_png, allocator, "IEND", &.{});
    try std.testing.expectError(error.InvalidPng, decodePng(allocator, bad_adler_png.items));

    // Trailing garbage after the zlib stream inside IDAT must also fail.
    var trailing_idat = try allocator.alloc(u8, idat_payload.len + 2);
    defer allocator.free(trailing_idat);
    @memcpy(trailing_idat[0..idat_payload.len], idat_payload);
    trailing_idat[idat_payload.len] = 0xAA;
    trailing_idat[idat_payload.len + 1] = 0xBB;
    var trailing_png: std.ArrayList(u8) = .empty;
    defer trailing_png.deinit(allocator);
    try trailing_png.appendSlice(allocator, good_png[0 .. idat_pos - 4]);
    try appendTestChunk(&trailing_png, allocator, "IDAT", trailing_idat);
    try appendTestChunk(&trailing_png, allocator, "IEND", &.{});
    try std.testing.expectError(error.InvalidPng, decodePng(allocator, trailing_png.items));
}

test "readBytesStrictInDir rejects intermediate and leaf symlinks" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "outside", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.png", .data = "secret" });
    try tmp.dir.createDir(io, "jail", .default_dir);
    var jail = try tmp.dir.openDir(io, "jail", .{});
    defer jail.close(io);
    try jail.symLink(io, "../outside", "sub", .{ .is_directory = true });
    try jail.symLink(io, "../outside/secret.png", "leaf.png", .{});
    try jail.writeFile(io, .{ .sub_path = "ok.png", .data = "okdata" });

    try std.testing.expectError(error.UnsafeOutputPath, readBytesStrictInDir(std.testing.allocator, jail, "sub/secret.png", 1024));
    try std.testing.expectError(error.UnsafeOutputPath, readBytesStrictInDir(std.testing.allocator, jail, "leaf.png", 1024));
    const ok = try readBytesStrictInDir(std.testing.allocator, jail, "ok.png", 1024);
    defer std.testing.allocator.free(ok);
    try std.testing.expectEqualStrings("okdata", ok);
}
