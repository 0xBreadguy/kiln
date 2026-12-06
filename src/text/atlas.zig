//! Manifest-driven pre-baked glyph atlas (`KLA1` format: LZ4 metadata/kerning +
//! chunked LZ4 `GL_COMPRESSED_R11_EAC` 4x4 blocks with Wyhash integrity check).
//!
//! Runtime features:
//! - Zero `.ttf` bytes and zero `stb_truetype` in target binaries.
//! - Immediate post-upload CPU buffer free & on-demand re-inflate across EGL recreations.
//! - Background `preloadAtlas()` safe before any EGL context exists.
//! - Automatic `eac_r11.decodeImage` -> `GL_R8` fallback when desktop GL lacks `GL_COMPRESSED_R11_EAC`.
//! - Signed quarter-pixel tracking encoded in Clay's `fontId` (bits 0..5 base font, bit 6 flag, bits 8..15 i8).
const std = @import("std");
const builtin = @import("builtin");
const lz4 = @import("kiln-core").text.lz4;
const eac_r11 = @import("eac_r11.zig"); // native superset of kiln-core codec
const gl_mod = @import("../gfx/gl.zig");
const clay = @import("../layout/clay.zig").c;

pub const DEFAULT_ATLAS_W: usize = 2048;
pub const MAX_ATLAS_DIM: usize = 4096;
pub const MAX_FONTS: usize = 64;

// -----------------------------------------------------------------------------
// Font-id tracking encoding (passes through Clay untouched)
// -----------------------------------------------------------------------------
const FONT_BASE_MASK: u16 = 0x3F;
const FONT_TRACK_FLAG: u16 = 0x40;

pub fn trackedPx(base: u16, px: f32) u16 {
    const q_f = std.math.clamp(@round(px * 4.0), -128.0, 127.0);
    const q: i8 = @intFromFloat(q_f);
    const qb: u8 = @bitCast(q);
    return (base & FONT_BASE_MASK) | FONT_TRACK_FLAG | (@as(u16, qb) << 8);
}

pub fn trackedEm(base: u16, size: u16, em: f32) u16 {
    return trackedPx(base, em * @as(f32, @floatFromInt(size)));
}

pub const DecodedFont = struct { base: u16, tracking_px: ?f32 };

pub fn decodeFont(fid: u16) DecodedFont {
    const base = fid & FONT_BASE_MASK;
    if (fid & FONT_TRACK_FLAG == 0) return .{ .base = base, .tracking_px = null };
    const qb: u8 = @truncate(fid >> 8);
    const q: i8 = @bitCast(qb);
    return .{ .base = base, .tracking_px = @as(f32, @floatFromInt(q)) * 0.25 };
}

pub const AutoTrackingFn = *const fn (base_font_id: u16, size: u16) f32;

// -----------------------------------------------------------------------------
// Glyph coverage (ASCII + Latin-1 Supplement + Latin Extended-A + typographic punctuation)
// -----------------------------------------------------------------------------
pub const ASCII_FIRST: u21 = 32;
pub const ASCII_COUNT: usize = 95; // 32..126
const LATIN_FIRST: u21 = 0xA0;
const LATIN_LAST: u21 = 0x17F;
const LATIN_COUNT: usize = LATIN_LAST - LATIN_FIRST + 1; // 224

const EXTRA_CODEPOINTS = [_]u21{
    0x2013, // – en dash
    0x2014, // — em dash
    0x2018, // ‘
    0x2019, // ’
    0x201C, // “
    0x201D, // ”
    0x2022, // • bullet
    0x2026, // … ellipsis
    0x20AC, // €
    0x2122, // ™
};

pub const GLYPHS_PER_FACE: usize = ASCII_COUNT + LATIN_COUNT + EXTRA_CODEPOINTS.len;
pub const FALLBACK_INDEX: usize = '?' - ASCII_FIRST;
pub const KERN_N: usize = ASCII_COUNT;

pub const GlyphSet = std.StaticBitSet(GLYPHS_PER_FACE);

pub fn glyphSetFromUtf8(chars: []const u8) error{ InvalidUtf8, CodepointNotInCoverage, EmptySubset }!GlyphSet {
    if (chars.len == 0) return error.EmptySubset;
    const view = try std.unicode.Utf8View.init(chars);
    var iter = view.iterator();
    var set = GlyphSet.initEmpty();
    set.set(FALLBACK_INDEX);
    while (iter.nextCodepoint()) |cp| set.set(glyphIndexForCodepoint(cp) orelse return error.CodepointNotInCoverage);
    return set;
}

test "UTF-8 glyph subsets deduplicate supported characters and include fallback" {
    const set = try glyphSetFromUtf8("vv é—é");
    try std.testing.expectEqual(@as(usize, 5), set.count());
    for ([_]u21{ 'v', ' ', 'é', '—', '?' }) |cp| try std.testing.expect(set.isSet(glyphIndexForCodepoint(cp).?));
    try std.testing.expectEqual(@as(usize, 1), (try glyphSetFromUtf8("??")).count());
    try std.testing.expectError(error.EmptySubset, glyphSetFromUtf8(""));
    try std.testing.expectError(error.InvalidUtf8, glyphSetFromUtf8("v\xc3"));
    try std.testing.expectError(error.CodepointNotInCoverage, glyphSetFromUtf8("v🍞"));
}

pub fn glyphIndexForCodepoint(cp: u21) ?usize {
    if (cp >= ASCII_FIRST and cp < ASCII_FIRST + ASCII_COUNT) return @intCast(cp - ASCII_FIRST);
    if (cp >= LATIN_FIRST and cp <= LATIN_LAST) return ASCII_COUNT + @as(usize, cp - LATIN_FIRST);
    for (EXTRA_CODEPOINTS, 0..) |extra, idx| {
        if (cp == extra) return ASCII_COUNT + LATIN_COUNT + idx;
    }
    return null;
}

pub fn codepointForIndex(idx: usize) u21 {
    if (idx < ASCII_COUNT) return @intCast(ASCII_FIRST + idx);
    if (idx < ASCII_COUNT + LATIN_COUNT) return @intCast(LATIN_FIRST + (idx - ASCII_COUNT));
    return EXTRA_CODEPOINTS[idx - ASCII_COUNT - LATIN_COUNT];
}

const LATIN1_FOLD = "AAAAAAACEEEEIIII" ++ "DNOOOOO\x00OUUUUY\x00s" ++ "aaaaaaaceeeeiiii" ++ "dnooooo\x00ouuuuy\x00y";
const LATIN_EXT_A_FOLD = "AaAaAaCcCcCcCcDd" ++ "DdEeEeEeEeEeGgGg" ++ "GgGgHhHhIiIiIiIi" ++ "IiIiJjKkkLlLlLlL" ++
    "lLlNnNnNnnNnOoOo" ++ "OoOoRrRrRrSsSsSs" ++ "SsTtTtTtUuUuUuUu" ++ "UuUuWwYyYZzZzZzs";

pub fn kernClass(gi: usize) ?usize {
    if (gi < ASCII_COUNT) return gi;
    const cp = codepointForIndex(gi);
    const base: u8 = if (cp >= 0xC0 and cp <= 0xFF)
        LATIN1_FOLD[cp - 0xC0]
    else if (cp >= 0x100 and cp <= 0x17F)
        LATIN_EXT_A_FOLD[cp - 0x100]
    else switch (cp) {
        0x2018, 0x2019 => '\'',
        0x201C, 0x201D => '"',
        0x2013, 0x2014 => '-',
        0x2026 => '.',
        else => 0,
    };
    if (base == 0) return null;
    return base - ASCII_FIRST;
}

pub const GlyphMetric = struct {
    u0: f32 = 0,
    v0: f32 = 0,
    u1: f32 = 0,
    v1: f32 = 0,
    xoff: f32 = 0,
    yoff: f32 = 0,
    w: f32 = 0,
    h: f32 = 0,
    xadvance: f32 = 0,
};

pub const BakedFace = struct {
    font_id: u16,
    px: f32,
    unit_scale: f32,
    ascent: f32,
    descent: f32,
    line_gap: f32,
    /// Non-negative when all printable ASCII glyphs (32..126) share identical `xadvance`.
    mono_advance: f32 = -1.0,
    glyphs: [GLYPHS_PER_FACE]GlyphMetric = [_]GlyphMetric{.{}} ** GLYPHS_PER_FACE,
};

// -----------------------------------------------------------------------------
// KLA1 container format
// -----------------------------------------------------------------------------
pub const ATLAS_MAGIC = "KLA1";
pub const FACE_RECORD_LEN: usize = 2 + 5 * 4 + GLYPHS_PER_FACE * 10;

pub const AtlasHeader = struct {
    atlas_w: u32,
    atlas_h: u32,
    used_rows: u32,
    font_count: u32,
    face_count: u32,
    overflow_glyphs: u32,
    missing_glyphs: u32,
    compressed_metadata_len: u32 = 0,
    compressed_bitmap_len: u32,
};

pub fn metadataByteLen(font_count: usize, face_count: usize) usize {
    return face_count * FACE_RECORD_LEN + font_count * KERN_N * KERN_N * 2;
}

fn packInt(comptime T: type, value: f32) !T {
    const v = @round(value);
    if (!(v >= @as(f32, @floatFromInt(std.math.minInt(T))) and v <= @as(f32, @floatFromInt(std.math.maxInt(T)))))
        return error.AtlasMetricOutOfRange;
    return @intFromFloat(v);
}

pub fn writeAtlasPrefix(
    allocator: std.mem.Allocator,
    writer: anytype,
    geometry: AtlasHeader,
    faces: []const BakedFace,
    kern: []const [KERN_N * KERN_N]i16,
) !void {
    const meta_len = metadataByteLen(kern.len, faces.len);
    var metadata = try std.ArrayList(u8).initCapacity(allocator, meta_len);
    defer metadata.deinit();
    const out = metadata.writer();
    const aw: f32 = @floatFromInt(geometry.atlas_w);
    const ah: f32 = @floatFromInt(geometry.atlas_h);
    for (faces) |*face| {
        try out.writeInt(u16, face.font_id, .little);
        for ([_]f32{ face.px, face.unit_scale, face.ascent, face.descent, face.line_gap }) |v| try out.writeInt(u32, @bitCast(v), .little);
        for (&face.glyphs) |*g| {
            const advance = try packInt(i16, g.xadvance / face.unit_scale);
            if (@as(u32, @bitCast(@as(f32, @floatFromInt(advance)) * face.unit_scale)) != @as(u32, @bitCast(g.xadvance)))
                return error.AtlasMetricNotExact;
            try out.writeInt(u16, try packInt(u16, g.u0 * aw), .little);
            try out.writeInt(u16, try packInt(u16, g.v0 * ah), .little);
            try out.writeInt(u8, try packInt(u8, g.w), .little);
            try out.writeInt(u8, try packInt(u8, g.h), .little);
            try out.writeInt(i8, try packInt(i8, g.xoff), .little);
            try out.writeInt(i8, try packInt(i8, g.yoff), .little);
            try out.writeInt(i16, advance, .little);
        }
    }
    for (kern) |*table| for (table) |k| try out.writeInt(i16, k, .little);
    if (metadata.items.len != meta_len) return error.BadTextAtlas;

    var compressed = try lz4.compress(allocator, metadata.items);
    defer compressed.deinit();
    var hdr = geometry;
    hdr.font_count = @intCast(kern.len);
    hdr.face_count = @intCast(faces.len);
    hdr.compressed_metadata_len = @intCast(compressed.items.len);
    try writer.writeAll(ATLAS_MAGIC);
    inline for (std.meta.fields(AtlasHeader)) |f| try writer.writeInt(u32, @field(hdr, f.name), .little);
    try writer.writeAll(compressed.items);
}

const BlobReader = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn take(self: *BlobReader, n: usize) ![]const u8 {
        if (self.bytes.len - self.pos < n) return error.BadTextAtlas;
        const s = self.bytes[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }
    fn int(self: *BlobReader, comptime T: type) !T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }
    fn float(self: *BlobReader) !f32 {
        return @bitCast(try self.int(u32));
    }
};

pub const ParsedAtlas = struct {
    header: AtlasHeader,
    metadata: []const u8,
    compressed: []const u8,
};

pub fn parseAtlasBlob(blob: []const u8) !ParsedAtlas {
    var r = BlobReader{ .bytes = blob };
    if (!std.mem.eql(u8, try r.take(4), ATLAS_MAGIC)) return error.BadTextAtlas;
    var hdr: AtlasHeader = undefined;
    inline for (std.meta.fields(AtlasHeader)) |f| @field(hdr, f.name) = try r.int(u32);
    if (hdr.atlas_w == 0 or hdr.atlas_w > MAX_ATLAS_DIM or hdr.atlas_w % 4 != 0 or
        hdr.atlas_h == 0 or hdr.atlas_h > MAX_ATLAS_DIM or hdr.atlas_h % 8 != 0 or
        hdr.used_rows >= hdr.atlas_h or
        hdr.font_count == 0 or hdr.font_count > MAX_FONTS or
        hdr.face_count == 0 or hdr.face_count > 256 or
        hdr.compressed_metadata_len == 0)
        return error.BadTextAtlas;
    const metadata = try r.take(hdr.compressed_metadata_len);
    const compressed = try r.take(hdr.compressed_bitmap_len);
    if (r.pos != blob.len) return error.BadTextAtlas;
    return .{ .header = hdr, .metadata = metadata, .compressed = compressed };
}

pub fn decodeAtlasMetadata(
    allocator: std.mem.Allocator,
    parsed: ParsedAtlas,
    faces: []BakedFace,
    kern: [][KERN_N * KERN_N]i16,
) !void {
    if (faces.len != parsed.header.face_count or kern.len != parsed.header.font_count) return error.BadTextAtlas;
    const meta_len = metadataByteLen(kern.len, faces.len);
    const metadata = try allocator.alloc(u8, meta_len);
    defer allocator.free(metadata);
    try lz4.decompress(parsed.metadata, metadata);
    var r = BlobReader{ .bytes = metadata };
    const aw: f32 = @floatFromInt(parsed.header.atlas_w);
    const ah: f32 = @floatFromInt(parsed.header.atlas_h);
    for (faces) |*face| {
        const font_id = try r.int(u16);
        if (font_id >= parsed.header.font_count) return error.BadTextAtlas;
        const px = try r.float();
        const unit_scale = try r.float();
        const ascent = try r.float();
        const descent = try r.float();
        const line_gap = try r.float();
        if (!std.math.isFinite(px) or px < 1.0 or px > 512.0 or
            !std.math.isFinite(unit_scale) or unit_scale <= 0.0 or unit_scale > 10.0 or
            !std.math.isFinite(ascent) or @abs(ascent) > 2048.0 or
            !std.math.isFinite(descent) or @abs(descent) > 2048.0 or
            !std.math.isFinite(line_gap) or @abs(line_gap) > 2048.0 or
            ascent < descent)
        {
            return error.BadTextAtlas;
        }
        face.* = .{
            .font_id = font_id,
            .px = px,
            .unit_scale = unit_scale,
            .ascent = ascent,
            .descent = descent,
            .line_gap = line_gap,
            .glyphs = undefined,
        };
        for (&face.glyphs) |*g| {
            const x: usize = try r.int(u16);
            const y: usize = try r.int(u16);
            const w: usize = try r.int(u8);
            const h: usize = try r.int(u8);
            const xoff: f32 = @floatFromInt(try r.int(i8));
            const yoff: f32 = @floatFromInt(try r.int(i8));
            const xadv = @as(f32, @floatFromInt(try r.int(i16))) * face.unit_scale;
            if (!std.math.isFinite(xadv) or xadv < 0.0) return error.BadTextAtlas;
            g.* = .{
                .xoff = xoff,
                .yoff = yoff,
                .w = @floatFromInt(w),
                .h = @floatFromInt(h),
                .xadvance = xadv,
            };
            if (w != 0 and h != 0) {
                if (x + w > parsed.header.atlas_w or y + h > parsed.header.used_rows) return error.BadTextAtlas;
                g.u0 = @as(f32, @floatFromInt(x)) / aw;
                g.v0 = @as(f32, @floatFromInt(y)) / ah;
                g.u1 = @as(f32, @floatFromInt(x + w)) / aw;
                g.v1 = @as(f32, @floatFromInt(y + h)) / ah;
            }
        }
    }
    for (kern) |*table| for (table) |*k| {
        k.* = try r.int(i16);
    };
}

pub fn inflateAtlasEac(allocator: std.mem.Allocator, parsed: ParsedAtlas) ![]u8 {
    const eac = try allocator.alloc(u8, eac_r11.byteSize(parsed.header.atlas_w, parsed.header.atlas_h));
    errdefer allocator.free(eac);
    try eac_r11.decompressStream(parsed.compressed, eac);
    return eac;
}

pub fn inflateAtlasBitmap(allocator: std.mem.Allocator, parsed: ParsedAtlas) ![]u8 {
    const eac = try inflateAtlasEac(allocator, parsed);
    defer allocator.free(eac);
    const bitmap = try allocator.alloc(u8, @as(usize, parsed.header.atlas_w) * @as(usize, parsed.header.atlas_h));
    errdefer allocator.free(bitmap);
    try eac_r11.decodeImage(eac, bitmap, parsed.header.atlas_w, parsed.header.atlas_h);
    return bitmap;
}

// Optional background preload (before EGL context exists)
const bitmap_allocator = std.heap.page_allocator;
var preload_mutex: std.Thread.Mutex = .{};
var preloaded: ?struct { blob_ptr: usize, blob_len: usize, eac: []u8 } = null;

pub fn preloadAtlas(blob: []const u8) !void {
    preload_mutex.lock();
    defer preload_mutex.unlock();
    if (preloaded != null) return;
    const parsed = try parseAtlasBlob(blob);
    preloaded = .{
        .blob_ptr = @intFromPtr(blob.ptr),
        .blob_len = blob.len,
        .eac = try inflateAtlasEac(bitmap_allocator, parsed),
    };
}

fn takePreloaded(blob: []const u8) ?[]u8 {
    preload_mutex.lock();
    defer preload_mutex.unlock();
    const ready = preloaded orelse return null;
    if (ready.blob_ptr != @intFromPtr(blob.ptr) or ready.blob_len != blob.len) return null;
    preloaded = null;
    return ready.eac;
}

pub const ColoredVertex = extern struct { pos: [2]f32, uv: [2]f32, color: [4]u8 };

/// Compact instanced glyph payload (36 bytes/glyph vs 80 bytes for 4 expanded vertices).
pub const GlyphInstance = extern struct {
    pos: [4]f32, // x0, y0, x1, y1 in logical coordinates
    uv: [4]f32, // u0, v0, u1, v1 in atlas UVs
    color: [4]u8, // normalized RGBA8
};

pub const InitOptions = struct {
    upload: bool = true,
    use_r11_eac: bool = true,
    auto_tracking: ?AutoTrackingFn = null,
    /// Optional runtime word-space floor (in ems) for proportional fonts loaded from
    /// pre-baked KLA1 blobs (`0.0` uses the baked metrics as-is).
    min_space_em: f32 = 0.0,
};

pub const TextAtlas = struct {
    allocator: std.mem.Allocator,
    source_blob: []const u8,
    tex_id: if (builtin.is_test) u32 else gl_mod.c.GLuint = 0,
    font_count: usize,
    has_kerning: [MAX_FONTS]bool = .{false} ** MAX_FONTS,
    faces: []BakedFace,
    kern: [][KERN_N * KERN_N]i16,
    lookup_stride: usize,
    face_indices: []u8,
    width: usize,
    height: usize,
    used_rows: usize,
    overflow_glyphs: usize,
    missing_glyphs: usize,
    auto_tracking: ?AutoTrackingFn = null,
    inflate_ns: u64 = 0,
    upload_ns: u64 = 0,
    uploaded_compressed: bool = false,

    pub fn init(allocator: std.mem.Allocator, blob: []const u8, opts: InitOptions) !*TextAtlas {
        const parsed = try parseAtlasBlob(blob);
        const self = try allocator.create(TextAtlas);
        errdefer allocator.destroy(self);

        const faces = try allocator.alloc(BakedFace, parsed.header.face_count);
        errdefer allocator.free(faces);
        const kern = try allocator.alloc([KERN_N * KERN_N]i16, parsed.header.font_count);
        errdefer allocator.free(kern);

        try decodeAtlasMetadata(allocator, parsed, faces, kern);

        var max_px: usize = 64;
        for (faces) |*f| max_px = @max(max_px, @as(usize, @intFromFloat(@ceil(f.px))));
        const stride = max_px + 1;
        const face_indices = try allocator.alloc(u8, parsed.header.font_count * stride);
        errdefer allocator.free(face_indices);

        self.* = .{
            .allocator = allocator,
            .source_blob = blob,
            .font_count = parsed.header.font_count,
            .faces = faces,
            .kern = kern,
            .lookup_stride = stride,
            .face_indices = face_indices,
            .width = parsed.header.atlas_w,
            .height = parsed.header.atlas_h,
            .used_rows = parsed.header.used_rows,
            .overflow_glyphs = parsed.header.overflow_glyphs,
            .missing_glyphs = parsed.header.missing_glyphs,
            .auto_tracking = opts.auto_tracking,
        };

        for (self.faces) |*face| {
            const first_adv = face.glyphs[0].xadvance;
            var is_mono = first_adv >= 0.0;
            for (1..ASCII_COUNT) |gi| {
                if (@as(u32, @bitCast(face.glyphs[gi].xadvance)) != @as(u32, @bitCast(first_adv))) {
                    is_mono = false;
                    break;
                }
            }
            face.mono_advance = if (is_mono) first_adv else -1.0;
            if (!is_mono and opts.min_space_em > 0.0 and std.math.isFinite(opts.min_space_em)) {
                const min_adv = opts.min_space_em * face.px;
                // A subset can map space or NBSP to '?'. Keep such aliases metrically identical.
                for ([_]usize{ 0, ASCII_COUNT }) |space_idx| {
                    const space = &face.glyphs[space_idx];
                    if (space.xadvance < min_adv and !std.meta.eql(space.*, face.glyphs[FALLBACK_INDEX])) space.xadvance = min_adv;
                }
            }
        }
        for (0..self.font_count) |fi| {
            var any_kern = false;
            for (self.kern[fi]) |kv| {
                if (kv != 0) {
                    any_kern = true;
                    break;
                }
            }
            self.has_kerning[fi] = any_kern;
            for (0..stride) |sz| {
                self.face_indices[fi * stride + sz] = @intCast(self.nearestFace(fi, @floatFromInt(sz)));
            }
        }

        if (opts.upload) {
            try self.uploadGl(opts.use_r11_eac);
        }
        return self;
    }

    /// Inflates on demand, uploads to GPU (`GL_COMPRESSED_R11_EAC` or `GL_R8` fallback),
    /// and immediately frees the transient CPU buffer so decoded pixels never stay in RSS.
    pub fn uploadGl(self: *TextAtlas, use_r11_eac: bool) !void {
        if (comptime builtin.is_test) return;
        const gl = gl_mod.c;

        var inflate_timer: ?std.time.Timer = std.time.Timer.start() catch null;
        const parsed = try parseAtlasBlob(self.source_blob);
        const eac_bytes = takePreloaded(self.source_blob) orelse try inflateAtlasEac(bitmap_allocator, parsed);
        defer bitmap_allocator.free(eac_bytes);
        if (inflate_timer) |*t| self.inflate_ns = t.read();

        var upload_timer: ?std.time.Timer = std.time.Timer.start() catch null;
        gl.glGenTextures(1, &self.tex_id);
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex_id);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_BASE_LEVEL, 0);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAX_LEVEL, 0);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE);
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE);

        if (use_r11_eac and comptime @hasDecl(gl, "glTexStorage2D")) {
            gl.glTexStorage2D(gl.GL_TEXTURE_2D, 1, gl_mod.GL_COMPRESSED_R11_EAC, @intCast(self.width), @intCast(self.height));
            gl.glCompressedTexSubImage2D(
                gl.GL_TEXTURE_2D,
                0,
                0,
                0,
                @intCast(self.width),
                @intCast(self.height),
                gl_mod.GL_COMPRESSED_R11_EAC,
                @intCast(eac_bytes.len),
                eac_bytes.ptr,
            );
            self.uploaded_compressed = true;
        } else {
            const r8 = try bitmap_allocator.alloc(u8, self.width * self.height);
            defer bitmap_allocator.free(r8);
            try eac_r11.decodeImage(eac_bytes, r8, self.width, self.height);
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1);
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, @intCast(self.width), @intCast(self.height), 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, r8.ptr);
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 4);
            self.uploaded_compressed = false;
        }
        if (upload_timer) |*t| self.upload_ns = t.read();
    }

    pub fn deinitEx(self: *TextAtlas, gl_valid: bool) void {
        if (comptime !builtin.is_test) {
            const gl = gl_mod.c;
            if (self.tex_id != 0 and gl_valid) gl.glDeleteTextures(1, &self.tex_id);
        }
        self.tex_id = 0;
        self.allocator.free(self.face_indices);
        self.allocator.free(self.kern);
        self.allocator.free(self.faces);
        self.allocator.destroy(self);
    }

    pub fn deinit(self: *TextAtlas) void {
        self.deinitEx(true);
    }

    pub const Picked = struct { face: *const BakedFace, scale: f32, tracking: f32, kern_font: usize };

    pub fn pickFace(self: *const TextAtlas, font_id: u16, font_size: u16) Picked {
        const dec = decodeFont(font_id);
        const size = @max(font_size, 8);
        const target_px: f32 = @floatFromInt(size);
        const want_fid: usize = if (dec.base < self.font_count) dec.base else 0;
        const idx = self.face_indices[want_fid * self.lookup_stride + @min(size, self.lookup_stride - 1)];
        const chosen = &self.faces[idx];
        const auto_track: f32 = if (self.auto_tracking) |fn_ptr| fn_ptr(@intCast(want_fid), size) else 0.0;
        return .{
            .face = chosen,
            .scale = target_px / chosen.px,
            .tracking = dec.tracking_px orelse auto_track,
            .kern_font = chosen.font_id,
        };
    }

    /// Face selection uses pixel size alone, independent of baked subset coverage.
    fn nearestFace(self: *const TextAtlas, want_fid: usize, target_px: f32) usize {
        var best_idx: usize = 0;
        var best_diff: f32 = 1e9;
        for (self.faces, 0..) |*f, idx| {
            if (f.font_id != want_fid) continue;
            const raw = f.px - target_px;
            const diff = if (raw >= 0) raw else -raw * 1.6;
            if (diff < best_diff) {
                best_diff = diff;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    fn nextCodepointSafe(bytes: []const u8, idx: *usize) ?u21 {
        if (idx.* >= bytes.len) return null;
        const b0 = bytes[idx.*];
        const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch {
            idx.* += 1;
            return '?';
        };
        if (idx.* + seq_len > bytes.len) {
            idx.* = bytes.len;
            return '?';
        }
        const cp = std.unicode.utf8Decode(bytes[idx.* .. idx.* + seq_len]) catch {
            idx.* += 1;
            return '?';
        };
        idx.* += seq_len;
        return cp;
    }

    fn glyphIndex(cp: u21) usize {
        return glyphIndexForCodepoint(cp) orelse FALLBACK_INDEX;
    }

    const no_kern_row = [_]i16{0} ** KERN_N;

    inline fn nextGlyph(bytes: []const u8, idx: *usize) usize {
        const ascii = bytes[idx.*] -% @as(u8, ASCII_FIRST);
        if (ascii < ASCII_COUNT) {
            idx.* += 1;
            return ascii;
        }
        return glyphIndex(nextCodepointSafe(bytes, idx).?);
    }

    pub const LineMeasure = struct {
        picked: Picked,
        table: *const [KERN_N * KERN_N]i16,
        has_kern: bool = true,
        spacing: f32,
        row: *const [KERN_N]i16 = &no_kern_row,
        advance: f32 = 0,
        truncated: bool = false,

        pub fn extend(line: *LineMeasure, bytes: []const u8) void {
            const face = line.picked.face;
            const scale = line.picked.scale;
            var pen = line.advance;
            if (!line.has_kern and scale == 1.0) {
                if (face.mono_advance >= 0.0) {
                    var all_ascii = true;
                    for (bytes) |b| {
                        if (b < 32 or b > 126) {
                            all_ascii = false;
                            break;
                        }
                    }
                    if (all_ascii) {
                        line.advance = pen + @as(f32, @floatFromInt(bytes.len)) * (face.mono_advance + line.spacing);
                        line.truncated = false;
                        return;
                    }
                }
                var i: usize = 0;
                var last: usize = 0;
                while (i < bytes.len) {
                    last = i;
                    const gi = nextGlyph(bytes, &i);
                    pen += face.glyphs[gi].xadvance + line.spacing;
                }
                line.advance = pen;
                if (bytes.len != 0) {
                    const seq_len = std.unicode.utf8ByteSequenceLength(bytes[last]) catch 1;
                    line.truncated = seq_len > bytes.len - last;
                }
                return;
            }
            var row = line.row;
            var i: usize = 0;
            var last: usize = 0;
            while (i < bytes.len) {
                last = i;
                const gi = nextGlyph(bytes, &i);
                if (line.has_kern) {
                    if (kernClass(gi)) |class| {
                        const units = row[class];
                        if (units != 0) pen += @as(f32, @floatFromInt(units)) * face.unit_scale * scale;
                        row = line.table[class * KERN_N ..][0..KERN_N];
                    } else row = &no_kern_row;
                }
                pen += face.glyphs[gi].xadvance * scale + line.spacing;
            }
            line.advance = pen;
            line.row = row;
            if (bytes.len != 0) {
                const seq_len = std.unicode.utf8ByteSequenceLength(bytes[last]) catch 1;
                line.truncated = seq_len > bytes.len - last;
            }
        }

        pub fn width(line: LineMeasure) f32 {
            return @ceil(@max(line.advance, 0.0));
        }
    };

    pub fn lineMeasure(self: *const TextAtlas, font_id: u16, font_size: u16, letter_spacing: u16) LineMeasure {
        const picked = self.pickFace(font_id, font_size);
        return .{
            .picked = picked,
            .table = &self.kern[picked.kern_font],
            .has_kern = self.has_kerning[picked.kern_font],
            .spacing = @as(f32, @floatFromInt(letter_spacing)) + picked.tracking,
        };
    }

    pub fn naturalLineHeight(self: *const TextAtlas, font_id: u16, font_size: u16) f32 {
        const picked = self.pickFace(font_id, font_size);
        const height = (picked.face.ascent - picked.face.descent) * picked.scale;
        return @ceil(@max(height, @as(f32, @floatFromInt(font_size))));
    }

    pub fn measureText(
        self: *const TextAtlas,
        text: []const u8,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
    ) clay.Clay_Dimensions {
        var line = self.lineMeasure(font_id, font_size, letter_spacing);
        line.extend(text);
        const face = line.picked.face;
        const height = (face.ascent - face.descent) * line.picked.scale;
        return .{ .width = line.width(), .height = @ceil(@max(height, @as(f32, @floatFromInt(font_size)))) };
    }

    /// Clay measures each word and space independently and sums the returned widths;
    /// return exact unrounded advance so multi-word lines don't accumulate per-word `@ceil` inflation.
    pub fn measureCallback(
        text: []const u8,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
        user_data: ?*anyopaque,
    ) clay.Clay_Dimensions {
        const self: *const TextAtlas = @ptrCast(@alignCast(user_data orelse return .{ .width = 0, .height = 20 }));
        var line = self.lineMeasure(font_id, font_size, letter_spacing);
        line.extend(text);
        const face = line.picked.face;
        const height = (face.ascent - face.descent) * line.picked.scale;
        return .{ .width = @max(line.advance, 0.0), .height = @ceil(@max(height, @as(f32, @floatFromInt(font_size)))) };
    }

    pub const InkBounds = struct {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    };

    pub fn appendColoredQuads(
        self: *const TextAtlas,
        verts: *std.ArrayList(ColoredVertex),
        text: []const u8,
        x: f32,
        y: f32,
        box_h: f32,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
        color: [4]f32,
    ) void {
        _ = self.appendColoredQuadsBounded(verts, text, x, y, box_h, font_id, font_size, letter_spacing, color);
    }

    pub fn appendColoredQuadsBounded(
        self: *const TextAtlas,
        verts: *std.ArrayList(ColoredVertex),
        text: []const u8,
        x: f32,
        y: f32,
        box_h: f32,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
        color: [4]f32,
    ) ?InkBounds {
        var rgba: [4]u8 = undefined;
        for (&rgba, color) |*byte, channel| byte.* = @intFromFloat(@round(std.math.clamp(channel, 0.0, 1.0) * 255.0));

        const picked = self.pickFace(font_id, font_size);
        const face = picked.face;
        const scale = picked.scale;
        const ls: f32 = @as(f32, @floatFromInt(letter_spacing)) + picked.tracking;

        const glyph_h = (face.ascent - face.descent) * scale;
        const top_pad = (box_h - glyph_h) * 0.5;
        const baseline_y = @round(y + top_pad + face.ascent * scale);
        var pen_x = @round(x);

        const has_kern = self.has_kerning[picked.kern_font];
        const table = &self.kern[picked.kern_font];
        var row = &no_kern_row;
        const reserved = if (std.math.mul(usize, text.len, 4)) |capacity| blk: {
            verts.ensureUnusedCapacity(capacity) catch break :blk false;
            break :blk true;
        } else |_| false;

        var min_x: f32 = std.math.inf(f32);
        var min_y: f32 = std.math.inf(f32);
        var max_x: f32 = -std.math.inf(f32);
        var max_y: f32 = -std.math.inf(f32);
        var emitted = false;

        var i: usize = 0;
        if (!has_kern and scale == 1.0) {
            while (i < text.len) {
                const gi = nextGlyph(text, &i);
                const g = &face.glyphs[gi];
                if (g.w > 0.0 and g.h > 0.0) {
                    const gx0 = @round(pen_x + g.xoff);
                    const gy0 = baseline_y + @round(g.yoff);
                    const gx1 = gx0 + g.w;
                    const gy1 = gy0 + g.h;
                    if (!reserved) verts.ensureUnusedCapacity(4) catch return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
                    verts.appendSliceAssumeCapacity(&.{
                        .{ .pos = .{ gx0, gy0 }, .uv = .{ g.u0, g.v0 }, .color = rgba },
                        .{ .pos = .{ gx1, gy0 }, .uv = .{ g.u1, g.v0 }, .color = rgba },
                        .{ .pos = .{ gx1, gy1 }, .uv = .{ g.u1, g.v1 }, .color = rgba },
                        .{ .pos = .{ gx0, gy1 }, .uv = .{ g.u0, g.v1 }, .color = rgba },
                    });
                    min_x = @min(min_x, gx0);
                    min_y = @min(min_y, gy0);
                    max_x = @max(max_x, gx1);
                    max_y = @max(max_y, gy1);
                    emitted = true;
                }
                pen_x += g.xadvance + ls;
            }
            return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
        }

        while (i < text.len) {
            const gi = nextGlyph(text, &i);
            if (has_kern) {
                if (kernClass(gi)) |class| {
                    const units = row[class];
                    if (units != 0) pen_x += @as(f32, @floatFromInt(units)) * face.unit_scale * scale;
                    row = table[class * KERN_N ..][0..KERN_N];
                } else row = &no_kern_row;
            }
            const g = &face.glyphs[gi];
            if (g.w > 0.0 and g.h > 0.0) {
                const gx0 = @round(pen_x + g.xoff * scale);
                const gy0 = baseline_y + g.yoff * scale;
                const gx1 = gx0 + g.w * scale;
                const gy1 = gy0 + g.h * scale;
                if (!reserved) verts.ensureUnusedCapacity(4) catch return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
                verts.appendSliceAssumeCapacity(&.{
                    .{ .pos = .{ gx0, gy0 }, .uv = .{ g.u0, g.v0 }, .color = rgba },
                    .{ .pos = .{ gx1, gy0 }, .uv = .{ g.u1, g.v0 }, .color = rgba },
                    .{ .pos = .{ gx1, gy1 }, .uv = .{ g.u1, g.v1 }, .color = rgba },
                    .{ .pos = .{ gx0, gy1 }, .uv = .{ g.u0, g.v1 }, .color = rgba },
                });
                min_x = @min(min_x, gx0);
                min_y = @min(min_y, gy0);
                max_x = @max(max_x, gx1);
                max_y = @max(max_y, gy1);
                emitted = true;
            }
            pen_x += g.xadvance * scale + ls;
        }
        return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
    }

    pub fn appendGlyphInstancesBounded(
        self: *const TextAtlas,
        instances: *std.ArrayList(GlyphInstance),
        text: []const u8,
        x: f32,
        y: f32,
        box_h: f32,
        font_id: u16,
        font_size: u16,
        letter_spacing: u16,
        rgba: [4]u8,
    ) ?InkBounds {
        const picked = self.pickFace(font_id, font_size);
        const face = picked.face;
        const scale = picked.scale;
        const ls: f32 = @as(f32, @floatFromInt(letter_spacing)) + picked.tracking;

        const glyph_h = (face.ascent - face.descent) * scale;
        const top_pad = (box_h - glyph_h) * 0.5;
        const baseline_y = @round(y + top_pad + face.ascent * scale);
        var pen_x = @round(x);

        const has_kern = self.has_kerning[picked.kern_font];
        const table = &self.kern[picked.kern_font];
        var row = &no_kern_row;
        const reserved = blk: {
            instances.ensureUnusedCapacity(text.len) catch break :blk false;
            break :blk true;
        };

        var min_x: f32 = std.math.inf(f32);
        var min_y: f32 = std.math.inf(f32);
        var max_x: f32 = -std.math.inf(f32);
        var max_y: f32 = -std.math.inf(f32);
        var emitted = false;

        var i: usize = 0;
        if (!has_kern and scale == 1.0) {
            while (i < text.len) {
                const gi = nextGlyph(text, &i);
                const g = &face.glyphs[gi];
                if (g.w > 0.0 and g.h > 0.0) {
                    const gx0 = @round(pen_x + g.xoff);
                    const gy0 = baseline_y + @round(g.yoff);
                    const gx1 = gx0 + g.w;
                    const gy1 = gy0 + g.h;
                    if (!reserved) instances.ensureUnusedCapacity(1) catch return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
                    instances.appendAssumeCapacity(.{
                        .pos = .{ gx0, gy0, gx1, gy1 },
                        .uv = .{ g.u0, g.v0, g.u1, g.v1 },
                        .color = rgba,
                    });
                    min_x = @min(min_x, gx0);
                    min_y = @min(min_y, gy0);
                    max_x = @max(max_x, gx1);
                    max_y = @max(max_y, gy1);
                    emitted = true;
                }
                pen_x += g.xadvance + ls;
            }
            return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
        }

        while (i < text.len) {
            const gi = nextGlyph(text, &i);
            if (has_kern) {
                if (kernClass(gi)) |class| {
                    const units = row[class];
                    if (units != 0) pen_x += @as(f32, @floatFromInt(units)) * face.unit_scale * scale;
                    row = table[class * KERN_N ..][0..KERN_N];
                } else row = &no_kern_row;
            }
            const g = &face.glyphs[gi];
            if (g.w > 0.0 and g.h > 0.0) {
                const gx0 = @round(pen_x + g.xoff * scale);
                const gy0 = baseline_y + g.yoff * scale;
                const gx1 = gx0 + g.w * scale;
                const gy1 = gy0 + g.h * scale;
                if (!reserved) instances.ensureUnusedCapacity(1) catch return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
                instances.appendAssumeCapacity(.{
                    .pos = .{ gx0, gy0, gx1, gy1 },
                    .uv = .{ g.u0, g.v0, g.u1, g.v1 },
                    .color = rgba,
                });
                min_x = @min(min_x, gx0);
                min_y = @min(min_y, gy0);
                max_x = @max(max_x, gx1);
                max_y = @max(max_y, gy1);
                emitted = true;
            }
            pen_x += g.xadvance * scale + ls;
        }
        return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
    }
};

test "trackedPx / decodeFont round-trips signed quarter-pixel tracking" {
    const f_neg = trackedPx(2, -1.75);
    const d_neg = decodeFont(f_neg);
    try std.testing.expectEqual(@as(u16, 2), d_neg.base);
    try std.testing.expectApproxEqAbs(@as(f32, -1.75), d_neg.tracking_px.?, 1e-4);

    const f_pos = trackedEm(1, 20, 0.12);
    const d_pos = decodeFont(f_pos);
    try std.testing.expectEqual(@as(u16, 1), d_pos.base);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), d_pos.tracking_px.?, 0.25);

    const f_plain = decodeFont(3);
    try std.testing.expectEqual(@as(u16, 3), f_plain.base);
    try std.testing.expectEqual(@as(?f32, null), f_plain.tracking_px);
}

test "appendGlyphInstancesBounded and monospace O(1) measureText match legacy quad path" {
    const allocator = std.testing.allocator;
    var face = BakedFace{
        .font_id = 0,
        .px = 14.0,
        .unit_scale = 1.0,
        .ascent = 11.0,
        .descent = -3.0,
        .line_gap = 2.0,
        .mono_advance = 8.5,
    };
    for (0..ASCII_COUNT) |i| {
        face.glyphs[i] = .{
            .u0 = @as(f32, @floatFromInt(i)) / 128.0,
            .v0 = 0.25,
            .u1 = @as(f32, @floatFromInt(i + 1)) / 128.0,
            .v1 = 0.5,
            .xoff = 1.0,
            .yoff = -9.0,
            .w = 7.0,
            .h = 10.0,
            .xadvance = 8.5,
        };
    }
    var faces = [_]BakedFace{face};
    var kern = [_][KERN_N * KERN_N]i16{.{0} ** (KERN_N * KERN_N)};
    var face_indices = [_]u8{0} ** 65;
    const atlas = TextAtlas{
        .allocator = allocator,
        .source_blob = &.{},
        .font_count = 1,
        .has_kerning = .{false} ** MAX_FONTS,
        .faces = &faces,
        .kern = &kern,
        .lookup_stride = face_indices.len,
        .face_indices = &face_indices,
        .width = 128,
        .height = 64,
        .used_rows = 32,
        .overflow_glyphs = 0,
        .missing_glyphs = 0,
    };

    const dims = atlas.measureText("C123", 0, 14, 0);
    try std.testing.expectEqual(@as(f32, 34.0), dims.width);

    var verts = std.ArrayList(ColoredVertex).init(allocator);
    defer verts.deinit();
    var insts = std.ArrayList(GlyphInstance).init(allocator);
    defer insts.deinit();

    const color_f = [4]f32{ 230.0 / 255.0, 235.0 / 255.0, 245.0 / 255.0, 1.0 };
    const color_u8 = [4]u8{ 230, 235, 245, 255 };
    const b_verts = atlas.appendColoredQuadsBounded(&verts, "C123", 10.0, 20.0, 24.0, 0, 14, 0, color_f).?;
    const b_insts = atlas.appendGlyphInstancesBounded(&insts, "C123", 10.0, 20.0, 24.0, 0, 14, 0, color_u8).?;
    try std.testing.expectEqual(b_verts, b_insts);
    try std.testing.expectEqual(@as(usize, 4), insts.items.len);
    try std.testing.expectEqual(insts.items.len * 4, verts.items.len);
    for (insts.items, 0..) |g, idx| {
        const v0 = verts.items[idx * 4 + 0];
        const v2 = verts.items[idx * 4 + 2];
        try std.testing.expectEqual(v0.pos[0], g.pos[0]);
        try std.testing.expectEqual(v0.pos[1], g.pos[1]);
        try std.testing.expectEqual(v2.pos[0], g.pos[2]);
        try std.testing.expectEqual(v2.pos[1], g.pos[3]);
        try std.testing.expectEqual(v0.uv[0], g.uv[0]);
        try std.testing.expectEqual(v0.uv[1], g.uv[1]);
        try std.testing.expectEqual(v2.uv[0], g.uv[2]);
        try std.testing.expectEqual(v2.uv[1], g.uv[3]);
        try std.testing.expectEqual(v0.color, g.color);
    }
}

test "decodeAtlasMetadata rejects NaN, Inf, zero, and negative face floats" {
    const allocator = std.testing.allocator;
    const bad_px_values = [_]f32{ std.math.nan(f32), std.math.inf(f32), 0.0, -14.0, 9999.0 };
    for (bad_px_values) |bad_px| {
        const meta_len = metadataByteLen(1, 1);
        const raw = try allocator.alloc(u8, meta_len);
        defer allocator.free(raw);
        @memset(raw, 0);
        // face[0]: font_id=0, px=bad_px, unit_scale=0.01, ascent=10, descent=-2, line_gap=1
        std.mem.writeInt(u16, raw[0..2], 0, .little);
        std.mem.writeInt(u32, raw[2..6], @bitCast(bad_px), .little);
        std.mem.writeInt(u32, raw[6..10], @bitCast(@as(f32, 0.01)), .little);
        std.mem.writeInt(u32, raw[10..14], @bitCast(@as(f32, 10.0)), .little);
        std.mem.writeInt(u32, raw[14..18], @bitCast(@as(f32, -2.0)), .little);
        std.mem.writeInt(u32, raw[18..22], @bitCast(@as(f32, 1.0)), .little);

        var comp = try lz4.compressFast(allocator, raw);
        defer comp.deinit();

        const parsed = ParsedAtlas{
            .header = .{
                .atlas_w = 64,
                .atlas_h = 64,
                .used_rows = 32,
                .font_count = 1,
                .face_count = 1,
                .compressed_metadata_len = @intCast(comp.items.len),
                .compressed_bitmap_len = 0,
                .overflow_glyphs = 0,
                .missing_glyphs = 0,
            },
            .metadata = comp.items,
            .compressed = &.{},
        };
        var faces: [1]BakedFace = undefined;
        var kern: [1][KERN_N * KERN_N]i16 = undefined;
        try std.testing.expectError(error.BadTextAtlas, decodeAtlasMetadata(allocator, parsed, &faces, &kern));
    }
}
