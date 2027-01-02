//! Pre-baked KLA1 coverage and KLA2 hybrid glyph/icon atlases. Both use LZ4
//! metadata and chunked LZ4 `GL_COMPRESSED_R11_EAC` blocks with a Wyhash check.
//!
//! Runtime features:
//! - Zero `.ttf` bytes and zero `stb_truetype` in target binaries.
//! - Immediate post-upload CPU buffer free & on-demand re-inflate across EGL recreations.
//! - Background `preloadAtlas()` safe before any EGL context exists.
//! - Automatic `eac_r11.decodeImage` -> `GL_R8` fallback when desktop GL lacks `GL_COMPRESSED_R11_EAC`.
//! - Signed quarter-pixel tracking encoded in Clay's `fontId` (bits 0..5 base font, bit 6 flag, bits 8..15 i8).
const std = @import("std");
const lz4 = @import("kiln-core").text.lz4;
const eac_r11 = @import("eac_r11.zig"); // native superset of kiln-core codec
const gl_mod = @import("../gfx/gl.zig");
const clay = @import("../layout/clay.zig").c;
const tmp_name = @import("../tmp_name.zig");

pub const DEFAULT_ATLAS_W: usize = 2048;
pub const MAX_ATLAS_DIM: usize = 4096;
pub const MAX_FONTS: usize = 64;
pub const MAX_EXTRA_CODEPOINTS: usize = 4096;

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

pub const GlyphSet = std.bit_set.Static(GLYPHS_PER_FACE);

pub fn glyphSetFromUtf8(chars: []const u8) error{ InvalidUtf8, CodepointNotInCoverage, EmptySubset }!GlyphSet {
    if (chars.len == 0) return error.EmptySubset;
    const view = try std.unicode.Utf8View.init(chars);
    var iter = view.iterator();
    var set: GlyphSet = .empty;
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
    if (gi >= GLYPHS_PER_FACE) return null;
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
    /// Distance in baked texels represented by the full SDF channel range.
    sdf_spread_px: f32 = 0.0,
    /// Non-negative when all printable ASCII glyphs (32..126) share identical `xadvance`.
    mono_advance: f32 = -1.0,
    glyphs: [GLYPHS_PER_FACE]GlyphMetric = @splat(.{}),
    /// Atlas-wide sorted Unicode scalars and this face's corresponding metrics.
    extra_codepoints: []const u32 = &.{},
    extra_glyphs: []const GlyphMetric = &.{},
    /// Glyphs this face really rasterized; the rest (subset exclusions, codepoints missing from the
    /// font) alias the '?' fallback. Derived at load time, not stored in `KLA1`.
    coverage: GlyphSet = .full,

    inline fn metric(face: *const BakedFace, index: usize) *const GlyphMetric {
        return if (index < GLYPHS_PER_FACE) &face.glyphs[index] else &face.extra_glyphs[index - GLYPHS_PER_FACE];
    }

    fn findExtra(face: *const BakedFace, cp: u21) usize {
        const index = std.sort.binarySearch(u32, face.extra_codepoints, @as(u32, cp), codepointOrder) orelse return FALLBACK_INDEX;
        if (std.meta.eql(face.extra_glyphs[index], face.glyphs[FALLBACK_INDEX])) return FALLBACK_INDEX;
        return GLYPHS_PER_FACE + index;
    }

    fn codepointOrder(a: u32, b: u32) std.math.Order {
        return std.math.order(a, b);
    }

    fn bakedCoverage(face: *const BakedFace) GlyphSet {
        var set: GlyphSet = .full;
        const fallback = face.glyphs[FALLBACK_INDEX];
        for (&face.glyphs, 0..) |*g, gi| {
            if (gi != FALLBACK_INDEX and std.meta.eql(g.*, fallback)) set.unset(gi);
        }
        return set;
    }
};

// -----------------------------------------------------------------------------
// KLA1 and KLA2 container formats
// -----------------------------------------------------------------------------
pub const BakedShape = struct {
    name_hash: u64,
    name_offset: u32,
    name_len: u32,
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    /// Dimensions of the sampled rectangle, including SDF padding, in baked texels.
    w: f32,
    h: f32,
    viewbox_w: f32,
    viewbox_h: f32,
    sdf_spread_px: f32,
};

pub const ATLAS_MAGIC = "KLA1";
pub const ATLAS_MAGIC_KLA2 = "KLA2";
pub const MAX_SHAPES = 4096;
pub const MAX_SHAPE_NAME_LEN = 255;
const kla2_version: u32 = 1;
const shape_record_len = 36;
pub const AtlasFormat = enum { kla1, kla2 };

pub const FACE_RECORD_LEN: usize = 2 + 5 * 4 + GLYPHS_PER_FACE * 10;

// Legacy headers have no flags word. Bit 31 of the encoded width announces a
// trailing u32 count, and forces legacy readers to reject the extended width.
// The metadata then starts with count little-endian u32 scalars, followed by
// the usual face records with count additional metrics per face, then kerning.
pub const ATLAS_FLAG_EXTRA_CODEPOINTS: u32 = 1;
const extended_width_bit: u32 = 1 << 31;
const legacy_header_fields = .{
    "atlas_w",        "atlas_h",                 "used_rows",             "font_count", "face_count", "overflow_glyphs",
    "missing_glyphs", "compressed_metadata_len", "compressed_bitmap_len",
};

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
    flags: u32 = 0,
    extra_codepoint_count: u32 = 0,
    format: AtlasFormat = .kla1,
    shape_count: u32 = 0,
    string_len: u32 = 0,

    fn metadataLen(hdr: AtlasHeader) usize {
        const extras = hdr.extra_codepoint_count;
        const legacy = extendedMetadataByteLen(hdr.font_count, hdr.face_count, extras);
        if (hdr.format == .kla1) return legacy;
        return legacy + @as(usize, hdr.face_count) * (4 + (GLYPHS_PER_FACE + extras) * 4) +
            @as(usize, hdr.shape_count) * shape_record_len + hdr.string_len;
    }
};

pub fn metadataByteLen(font_count: usize, face_count: usize) usize {
    return face_count * FACE_RECORD_LEN + font_count * KERN_N * KERN_N * 2;
}

fn extendedMetadataByteLen(font_count: usize, face_count: usize, extra_count: usize) usize {
    return metadataByteLen(font_count, face_count) + extra_count * (4 + face_count * 10);
}

fn validateExtraCodepoint(cp: u32, previous: ?u32) !void {
    if ((previous != null and cp <= previous.?) or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF) or
        glyphIndexForCodepoint(@intCast(cp)) != null) return error.BadTextAtlas;
}

fn packInt(comptime T: type, value: f32) !T {
    const v = @round(value);
    if (!(v >= @as(f32, @floatFromInt(std.math.minInt(T))) and v <= @as(f32, @floatFromInt(std.math.maxInt(T)))))
        return error.AtlasMetricOutOfRange;
    return @intFromFloat(v);
}

pub fn writeAtlasPrefix(allocator: std.mem.Allocator, writer: *std.Io.Writer, geometry: AtlasHeader, faces: []const BakedFace, kern: []const [KERN_N * KERN_N]i16) !void {
    try writeAtlasPrefixWithShapes(allocator, writer, geometry, faces, kern, &.{}, &.{});
}

/// KLA2 uses the nine KLA1 header words without the extended-width bit, followed by
/// version, extra scalar count, shape count and name byte count (all little-endian u32).
/// Its metadata extends the KLA1 face records with spread and wider dimensions/offsets,
/// then appends shape records sorted by (Wyhash, name) and their concatenated UTF-8 names.
pub fn writeAtlasPrefixWithShapes(allocator: std.mem.Allocator, writer: *std.Io.Writer, geometry: AtlasHeader, faces: []const BakedFace, kern: []const [KERN_N * KERN_N]i16, shapes: []const BakedShape, names: []const u8) !void {
    const codepoints = if (faces.len == 0) &.{} else faces[0].extra_codepoints;
    if (codepoints.len > MAX_EXTRA_CODEPOINTS or kern.len > MAX_FONTS or faces.len > 256 or
        shapes.len > MAX_SHAPES or names.len > shapes.len * MAX_SHAPE_NAME_LEN) return error.BadTextAtlas;
    const wide = geometry.format == .kla2;
    if (!wide and shapes.len != 0) return error.BadTextAtlas;
    var hdr = geometry;
    hdr.font_count = @intCast(kern.len);
    hdr.face_count = @intCast(faces.len);
    hdr.extra_codepoint_count = @intCast(codepoints.len);
    hdr.shape_count = @intCast(shapes.len);
    hdr.string_len = @intCast(names.len);
    const meta_len = hdr.metadataLen();
    const metadata = try allocator.alloc(u8, meta_len);
    defer allocator.free(metadata);
    var out: std.Io.Writer = .fixed(metadata);
    const aw: f32 = @floatFromInt(geometry.atlas_w);
    const ah: f32 = @floatFromInt(geometry.atlas_h);
    var previous: ?u32 = null;
    for (codepoints) |cp| {
        try validateExtraCodepoint(cp, previous);
        try out.writeInt(u32, cp, .little);
        previous = cp;
    }
    for (faces) |*face| {
        if (!std.mem.eql(u32, face.extra_codepoints, codepoints) or face.extra_glyphs.len != codepoints.len) return error.BadTextAtlas;
        try out.writeInt(u16, face.font_id, .little);
        for ([_]f32{ face.px, face.unit_scale, face.ascent, face.descent, face.line_gap }) |v| try out.writeInt(u32, @bitCast(v), .little);
        if (wide) try out.writeInt(u32, @bitCast(face.sdf_spread_px), .little);
        if (!wide and face.sdf_spread_px != 0) return error.BadTextAtlas;
        for (&face.glyphs) |*g| try writeMetric(&out, g, face.unit_scale, aw, ah, wide);
        for (face.extra_glyphs) |*g| try writeMetric(&out, g, face.unit_scale, aw, ah, wide);
    }
    for (kern) |*table| for (table) |k| try out.writeInt(i16, k, .little);
    for (shapes) |shape| try writeShape(&out, shape, aw, ah);
    try out.writeAll(names);
    if (out.end != meta_len) return error.BadTextAtlas;

    var compressed = try lz4.compress(allocator, metadata);
    defer compressed.deinit(allocator);
    hdr.compressed_metadata_len = @intCast(compressed.items.len);
    if (!wide and codepoints.len != 0) hdr.atlas_w |= extended_width_bit;
    try writer.writeAll(if (wide) ATLAS_MAGIC_KLA2 else ATLAS_MAGIC);
    inline for (legacy_header_fields) |field_name| try writer.writeInt(u32, @field(hdr, field_name), .little);
    if (wide) {
        for ([_]u32{ kla2_version, hdr.extra_codepoint_count, hdr.shape_count, hdr.string_len }) |value|
            try writer.writeInt(u32, value, .little);
    } else if (codepoints.len != 0) {
        try writer.writeInt(u32, @intCast(codepoints.len), .little);
    }
    try writer.writeAll(compressed.items);
}

fn writeMetric(out: *std.Io.Writer, g: *const GlyphMetric, unit_scale: f32, aw: f32, ah: f32, wide: bool) !void {
    const advance = try packInt(i16, g.xadvance / unit_scale);
    if (@as(u32, @bitCast(@as(f32, @floatFromInt(advance)) * unit_scale)) != @as(u32, @bitCast(g.xadvance)))
        return error.AtlasMetricNotExact;
    try out.writeInt(u16, try packInt(u16, g.u0 * aw), .little);
    try out.writeInt(u16, try packInt(u16, g.v0 * ah), .little);
    if (wide) {
        try out.writeInt(u16, try packInt(u16, g.w), .little);
        try out.writeInt(u16, try packInt(u16, g.h), .little);
        try out.writeInt(i16, try packInt(i16, g.xoff), .little);
        try out.writeInt(i16, try packInt(i16, g.yoff), .little);
    } else {
        try out.writeInt(u8, try packInt(u8, g.w), .little);
        try out.writeInt(u8, try packInt(u8, g.h), .little);
        try out.writeInt(i8, try packInt(i8, g.xoff), .little);
        try out.writeInt(i8, try packInt(i8, g.yoff), .little);
    }
    try out.writeInt(i16, advance, .little);
}

fn writeShape(out: *std.Io.Writer, shape: BakedShape, aw: f32, ah: f32) !void {
    try out.writeInt(u64, shape.name_hash, .little);
    try out.writeInt(u32, shape.name_offset, .little);
    try out.writeInt(u32, shape.name_len, .little);
    for ([_]f32{ shape.u0 * aw, shape.v0 * ah, shape.w, shape.h }) |v|
        try out.writeInt(u16, try packInt(u16, v), .little);
    for ([_]f32{ shape.viewbox_w, shape.viewbox_h, shape.sdf_spread_px }) |v|
        try out.writeInt(u32, @bitCast(v), .little);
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
    const magic = try r.take(4);
    const format: AtlasFormat = if (std.mem.eql(u8, magic, ATLAS_MAGIC)) .kla1 else if (std.mem.eql(u8, magic, ATLAS_MAGIC_KLA2)) .kla2 else return error.BadTextAtlas;
    var hdr: AtlasHeader = undefined;
    inline for (legacy_header_fields) |field_name| @field(hdr, field_name) = try r.int(u32);
    hdr.format = format;
    hdr.flags = 0;
    hdr.extra_codepoint_count = 0;
    hdr.shape_count = 0;
    hdr.string_len = 0;
    try readAtlasHeaderExtension(&r, &hdr);
    if (!validAtlasGeometry(hdr)) return error.BadTextAtlas;
    const metadata = try r.take(hdr.compressed_metadata_len);
    const compressed = try r.take(hdr.compressed_bitmap_len);
    if (r.pos != blob.len) return error.BadTextAtlas;
    if (format == .kla2) {
        try validateLz4Size(metadata, hdr.metadataLen());
        try validateTextureStream(compressed, eac_r11.byteSize(hdr.atlas_w, hdr.atlas_h));
    }
    return .{ .header = hdr, .metadata = metadata, .compressed = compressed };
}

fn readAtlasHeaderExtension(r: *BlobReader, hdr: *AtlasHeader) !void {
    if (hdr.format == .kla2) {
        if (try r.int(u32) != kla2_version) return error.BadTextAtlas;
        hdr.extra_codepoint_count = try r.int(u32);
        hdr.shape_count = try r.int(u32);
        hdr.string_len = try r.int(u32);
        if (hdr.shape_count > MAX_SHAPES or hdr.string_len < hdr.shape_count or
            hdr.string_len > hdr.shape_count * MAX_SHAPE_NAME_LEN) return error.BadTextAtlas;
        if (hdr.face_count < hdr.font_count or hdr.overflow_glyphs != 0) return error.BadTextAtlas;
        const max_missing = @as(u64, hdr.face_count) * (GLYPHS_PER_FACE + @as(u64, hdr.extra_codepoint_count));
        if (hdr.missing_glyphs > max_missing) return error.BadTextAtlas;
    } else if (hdr.atlas_w & extended_width_bit != 0) {
        hdr.atlas_w &= ~extended_width_bit;
        hdr.extra_codepoint_count = try r.int(u32);
        if (hdr.extra_codepoint_count == 0) return error.BadTextAtlas;
    }
    if (hdr.extra_codepoint_count > MAX_EXTRA_CODEPOINTS) return error.BadTextAtlas;
    if (hdr.extra_codepoint_count != 0) hdr.flags = ATLAS_FLAG_EXTRA_CODEPOINTS;
}

fn validAtlasGeometry(hdr: AtlasHeader) bool {
    return hdr.atlas_w > 0 and hdr.atlas_w <= MAX_ATLAS_DIM and hdr.atlas_w % 4 == 0 and
        hdr.atlas_h > 0 and hdr.atlas_h <= MAX_ATLAS_DIM and hdr.atlas_h % 8 == 0 and
        hdr.used_rows < hdr.atlas_h and hdr.font_count > 0 and hdr.font_count <= MAX_FONTS and
        hdr.face_count > 0 and hdr.face_count <= 256 and hdr.compressed_metadata_len != 0;
}

fn lz4Length(r: *BlobReader, nibble: u8, limit: usize) !usize {
    var len: usize = nibble;
    if (nibble == 15) {
        while (true) {
            len += try r.int(u8);
            if (len > limit) return error.BadTextAtlas;
            if (r.bytes[r.pos - 1] != 255) break;
        }
    }
    if (len > limit) return error.BadTextAtlas;
    return len;
}

/// Check the output size without allocating or writing the inflated bytes.
fn validateLz4Size(bytes: []const u8, output_len: usize) !void {
    var r: BlobReader = .{ .bytes = bytes };
    var produced: usize = 0;
    while (r.pos < bytes.len) {
        const token = try r.int(u8);
        const literals = try lz4Length(&r, token >> 4, output_len - produced);
        _ = try r.take(literals);
        produced += literals;
        if (r.pos == bytes.len and produced == output_len) return;
        const offset = try r.int(u16);
        if (offset == 0 or offset > produced or output_len - produced < 4) return error.BadTextAtlas;
        produced += 4 + try lz4Length(&r, token & 15, output_len - produced - 4);
    }
    return error.BadTextAtlas;
}

fn validateTextureStream(bytes: []const u8, output_len: usize) !void {
    if (bytes.len < 8) return error.BadTextAtlas;
    const payload = bytes[0 .. bytes.len - 8];
    const hash = std.mem.readInt(u64, bytes[payload.len..][0..8], .little);
    var r: BlobReader = .{ .bytes = payload };
    var remaining = output_len;
    while (remaining > 0) {
        const packed_len = try r.int(u32);
        const raw = try r.int(u32);
        if (raw != @min(remaining, eac_r11.CHUNK_CAPACITY)) return error.BadTextAtlas;
        try validateLz4Size(try r.take(packed_len), raw);
        remaining -= raw;
    }
    if (r.pos != payload.len or hash != std.hash.Wyhash.hash(0, payload)) return error.BadTextAtlas;
}

fn inRange(v: f32, lo: f32, hi: f32) bool {
    return std.math.isFinite(v) and v >= lo and v <= hi;
}

pub fn decodeAtlasMetadata(allocator: std.mem.Allocator, parsed: ParsedAtlas, faces: []BakedFace, kern: [][KERN_N * KERN_N]i16) !void {
    try decodeAtlasMetadataWithExtras(allocator, parsed, faces, kern, &.{}, &.{});
}

/// The extra buffers must outlive `faces`. Allocate count codepoints and
/// count * face_count metrics using the validated header's extra_codepoint_count.
pub fn decodeAtlasMetadataWithExtras(allocator: std.mem.Allocator, parsed: ParsedAtlas, faces: []BakedFace, kern: [][KERN_N * KERN_N]i16, codepoints: []u32, extra_metrics: []GlyphMetric) !void {
    try decodeMetadata(allocator, parsed, faces, kern, codepoints, extra_metrics, null);
}

pub const ShapeStorage = struct {
    shapes: []BakedShape,
    names: []u8,
};

/// The shape and name buffers must outlive lookups on the decoded atlas.
pub fn decodeAtlasMetadataWithShapes(allocator: std.mem.Allocator, parsed: ParsedAtlas, faces: []BakedFace, kern: [][KERN_N * KERN_N]i16, codepoints: []u32, extra_metrics: []GlyphMetric, storage: ShapeStorage) !void {
    if (storage.shapes.len != parsed.header.shape_count or storage.names.len != parsed.header.string_len)
        return error.BadTextAtlas;
    try decodeMetadata(allocator, parsed, faces, kern, codepoints, extra_metrics, storage);
}

fn decodeMetadata(allocator: std.mem.Allocator, parsed: ParsedAtlas, faces: []BakedFace, kern: [][KERN_N * KERN_N]i16, codepoints: []u32, extra_metrics: []GlyphMetric, storage: ?ShapeStorage) !void {
    const header = parsed.header;
    if (faces.len != header.face_count or faces.len > 256 or kern.len != header.font_count or kern.len > MAX_FONTS or
        codepoints.len != header.extra_codepoint_count or codepoints.len > MAX_EXTRA_CODEPOINTS or
        extra_metrics.len != codepoints.len * faces.len) return error.BadTextAtlas;
    if (header.shape_count > MAX_SHAPES or header.string_len > header.shape_count * MAX_SHAPE_NAME_LEN)
        return error.BadTextAtlas;
    const meta_len = header.metadataLen();
    const metadata = try allocator.alloc(u8, meta_len);
    defer allocator.free(metadata);
    try lz4.decompress(parsed.metadata, metadata);
    var r = BlobReader{ .bytes = metadata };
    var previous: ?u32 = null;
    for (codepoints) |*cp| {
        cp.* = try r.int(u32);
        try validateExtraCodepoint(cp.*, previous);
        previous = cp.*;
    }
    var seen_fonts: std.bit_set.IntegerBitSet(MAX_FONTS) = .empty;
    for (faces, 0..) |*face, i| {
        const metrics = extra_metrics[i * codepoints.len ..][0..codepoints.len];
        face.* = try readFace(&r, header, codepoints, metrics);
        seen_fonts.set(face.font_id);
    }
    if (header.format == .kla2 and seen_fonts.count() != kern.len) return error.BadTextAtlas;
    for (kern) |*table| for (table) |*k| {
        k.* = try r.int(i16);
    };
    if (header.format == .kla2) try readShapes(&r, header, storage);
    if (r.pos != metadata.len) return error.BadTextAtlas;
}

fn readShapes(r: *BlobReader, header: AtlasHeader, storage: ?ShapeStorage) !void {
    var records: BlobReader = .{ .bytes = try r.take(@as(usize, header.shape_count) * shape_record_len) };
    const names = try r.take(header.string_len);
    var next_name: usize = 0;
    var previous_hash: u64 = 0;
    var previous_name: []const u8 = "";
    for (0..header.shape_count) |i| {
        const shape = try readShape(&records, header);
        if (shape.name_offset != next_name or shape.name_len == 0 or
            shape.name_len > MAX_SHAPE_NAME_LEN or shape.name_len > names.len - next_name) return error.BadTextAtlas;
        const name = names[next_name..][0..shape.name_len];
        if (!std.unicode.utf8ValidateSlice(name) or std.mem.findScalar(u8, name, 0) != null or
            std.hash.Wyhash.hash(0, name) != shape.name_hash) return error.BadTextAtlas;
        if (i != 0 and (shape.name_hash < previous_hash or
            (shape.name_hash == previous_hash and std.mem.order(u8, previous_name, name) != .lt))) return error.BadTextAtlas;
        previous_hash = shape.name_hash;
        previous_name = name;
        next_name += shape.name_len;
        if (storage) |out| out.shapes[i] = shape;
    }
    if (next_name != names.len) return error.BadTextAtlas;
    if (storage) |out| @memcpy(out.names, names);
}

fn readShape(r: *BlobReader, header: AtlasHeader) !BakedShape {
    const hash = try r.int(u64);
    const offset = try r.int(u32);
    const len = try r.int(u32);
    const x = try r.int(u16);
    const y = try r.int(u16);
    const w = try r.int(u16);
    const h = try r.int(u16);
    const vw = try r.float();
    const vh = try r.float();
    const spread = try r.float();
    if (!(vw > 0 and vh > 0) or !std.math.isFinite(vw) or !std.math.isFinite(vh) or
        !validSpread(spread) or spread == 0 or w == 0 or h == 0) return error.BadTextAtlas;
    const uv = try rectUv(header, x, y, w, h, true);
    return .{
        .name_hash = hash,
        .name_offset = offset,
        .name_len = len,
        .u0 = uv[0],
        .v0 = uv[1],
        .u1 = uv[2],
        .v1 = uv[3],
        .w = @floatFromInt(w),
        .h = @floatFromInt(h),
        .viewbox_w = vw,
        .viewbox_h = vh,
        .sdf_spread_px = spread,
    };
}

fn validSpread(spread: f32) bool {
    return inRange(spread, 0, MAX_ATLAS_DIM);
}

fn readFace(r: *BlobReader, header: AtlasHeader, codepoints: []const u32, extra_metrics: []GlyphMetric) !BakedFace {
    const font_id = try r.int(u16);
    if (font_id >= header.font_count) return error.BadTextAtlas;
    const px = try r.float();
    const unit_scale = try r.float();
    const ascent = try r.float();
    const descent = try r.float();
    const line_gap = try r.float();
    if (!inRange(px, 1.0, 512.0) or !(unit_scale > 0.0 and unit_scale <= 10.0) or
        !inRange(ascent, -2048.0, 2048.0) or !inRange(descent, -2048.0, 2048.0) or
        !inRange(line_gap, -2048.0, 2048.0) or ascent < descent) return error.BadTextAtlas;
    const spread = if (header.format == .kla2) try r.float() else 0.0;
    if (!validSpread(spread)) return error.BadTextAtlas;
    var face = BakedFace{
        .font_id = font_id,
        .px = px,
        .unit_scale = unit_scale,
        .ascent = ascent,
        .descent = descent,
        .line_gap = line_gap,
        .sdf_spread_px = spread,
        .glyphs = undefined,
        .extra_codepoints = codepoints,
        .extra_glyphs = extra_metrics,
    };
    for (&face.glyphs) |*g| g.* = try readMetric(r, header, unit_scale, spread > 0);
    for (extra_metrics) |*g| g.* = try readMetric(r, header, unit_scale, spread > 0);
    return face;
}

fn readMetric(r: *BlobReader, header: AtlasHeader, unit_scale: f32, sdf: bool) !GlyphMetric {
    const wide = header.format == .kla2;
    const x = try r.int(u16);
    const y = try r.int(u16);
    const w: u16 = if (wide) try r.int(u16) else try r.int(u8);
    const h: u16 = if (wide) try r.int(u16) else try r.int(u8);
    const xoff: i16 = if (wide) try r.int(i16) else try r.int(i8);
    const yoff: i16 = if (wide) try r.int(i16) else try r.int(i8);
    const xadv = @as(f32, @floatFromInt(try r.int(i16))) * unit_scale;
    if (!std.math.isFinite(xadv) or xadv < 0.0) return error.BadTextAtlas;
    var uv: [4]f32 = @splat(0);
    if (w != 0 and h != 0) {
        uv = try rectUv(header, x, y, w, h, sdf);
    } else if (wide and (x != 0 or y != 0 or w > header.atlas_w or h > header.atlas_h)) {
        return error.BadTextAtlas;
    }
    return .{
        .u0 = uv[0],
        .v0 = uv[1],
        .u1 = uv[2],
        .v1 = uv[3],
        .xoff = @floatFromInt(xoff),
        .yoff = @floatFromInt(yoff),
        .w = @floatFromInt(w),
        .h = @floatFromInt(h),
        .xadvance = xadv,
    };
}

fn rectUv(header: AtlasHeader, x: u16, y: u16, w: u16, h: u16, sdf: bool) ![4]f32 {
    const right = @as(usize, x) + w;
    const bottom = @as(usize, y) + h;
    if (right > header.atlas_w or bottom > header.used_rows or (sdf and (x % 4 != 0 or y % 4 != 0)))
        return error.BadTextAtlas;
    const aw: f32 = @floatFromInt(header.atlas_w);
    const ah: f32 = @floatFromInt(header.atlas_h);
    return .{
        @as(f32, @floatFromInt(x)) / aw,
        @as(f32, @floatFromInt(y)) / ah,
        @as(f32, @floatFromInt(right)) / aw,
        @as(f32, @floatFromInt(bottom)) / ah,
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

// Optional background preload (before EGL context exists), kept TLS-free for Android API < 29.
const bitmap_allocator = std.heap.page_allocator;
var preload_lock: std.atomic.Value(bool) = .init(false);
var preloaded: ?struct { blob_ptr: usize, blob_len: usize, eac: []u8 } = null;

inline fn lockPreload() void {
    while (preload_lock.swap(true, .acquire)) std.atomic.spinLoopHint();
}

inline fn unlockPreload() void {
    preload_lock.store(false, .release);
}

pub fn preloadAtlas(blob: []const u8) !void {
    lockPreload();
    const already = preloaded != null;
    unlockPreload();
    if (already) return;

    const parsed = try parseAtlasBlob(blob);
    const eac = try inflateAtlasEac(bitmap_allocator, parsed);

    lockPreload();
    defer unlockPreload();
    if (preloaded != null) {
        bitmap_allocator.free(eac);
        return;
    }
    preloaded = .{
        .blob_ptr = @intFromPtr(blob.ptr),
        .blob_len = blob.len,
        .eac = eac,
    };
}

fn takePreloaded(blob: []const u8) ?[]u8 {
    lockPreload();
    defer unlockPreload();
    const ready = preloaded orelse return null;
    if (ready.blob_ptr != @intFromPtr(blob.ptr) or ready.blob_len != blob.len) return null;
    preloaded = null;
    return ready.eac;
}

pub const ColoredVertex = extern struct { pos: [2]f32, uv: [2]f32, color: [4]u8 };

/// Compact instanced glyph/shape payload (36 bytes/instance).
/// `uv_q` stores quarter-texel atlas coordinates (`[u0*4, v0*4, u1*4, v1*4]`), `meta` holds
/// `[owner_lo, owner_hi, clip_id, group_id]`, and `sdf_px_range` selects bitmap coverage (`0`)
/// vs single-channel SDF (`>0`, screen-space distance spread in pixels).
pub const GlyphInstance = extern struct {
    pos: [4]f32, // x0, y0, x1, y1 in logical coordinates
    uv_q: [4]u16, // quarter-texel atlas coordinates
    color: [4]u8, // normalized RGBA8
    meta: [4]u8 = @splat(0), // [owner_lo, owner_hi, clip_id, group_id]
    sdf_px_range: f32 = 0.0, // 0 = coverage bitmap; >0 = SDF px spread

    pub inline fn packUvQ(tu0: f32, tv0: f32, tu1: f32, tv1: f32, atlas_w: f32, atlas_h: f32) [4]u16 {
        return .{
            quantQuarterTexel(tu0 * atlas_w),
            quantQuarterTexel(tv0 * atlas_h),
            quantQuarterTexel(tu1 * atlas_w),
            quantQuarterTexel(tv1 * atlas_h),
        };
    }

    pub inline fn uvNormalized(self: GlyphInstance, atlas_w: f32, atlas_h: f32) [4]f32 {
        if (atlas_w <= 0 or atlas_h <= 0) return .{ 0, 0, 0, 0 };
        return .{
            (@as(f32, @floatFromInt(self.uv_q[0])) * 0.25) / atlas_w,
            (@as(f32, @floatFromInt(self.uv_q[1])) * 0.25) / atlas_h,
            (@as(f32, @floatFromInt(self.uv_q[2])) * 0.25) / atlas_w,
            (@as(f32, @floatFromInt(self.uv_q[3])) * 0.25) / atlas_h,
        };
    }

    pub inline fn ownerId(self: GlyphInstance) u16 {
        return @as(u16, self.meta[0]) | (@as(u16, self.meta[1]) << 8);
    }

    pub inline fn setMeta(self: *GlyphInstance, owner_id: u16, clip_id: u8, group_id: u8) void {
        self.meta = .{ @truncate(owner_id), @truncate(owner_id >> 8), clip_id, group_id };
    }
};

fn quantQuarterTexel(texels: f32) u16 {
    const q = std.math.clamp(@round(texels * 4.0), 0.0, 65535.0);
    return @intFromFloat(q);
}

comptime {
    if (@sizeOf(GlyphInstance) != 36) @compileError("GlyphInstance must stay exactly 36 bytes");
}

pub const InitOptions = struct {
    /// `true` uploads the atlas texture (needs a current GL context); `false` keeps metrics only.
    /// Passing comptime-known options with `false` also keeps every GL symbol out of the link.
    upload: bool = true,
    use_r11_eac: bool = true,
    auto_tracking: ?AutoTrackingFn = null,
    /// Optional runtime word-space floor (in ems) for proportional fonts loaded from
    /// pre-baked KLA1 blobs (`0.0` uses the baked metrics as-is).
    min_space_em: f32 = 0.0,
};

/// One glyph in visual order. Offsets and advance are in logical pixels, with positive
/// y_offset pointing down. Codepoints identify baked glyphs (including extra codepoints).
pub const ShapedGlyph = struct {
    codepoint: u32,
    x_offset: f32 = 0,
    y_offset: f32 = 0,
    x_advance: f32,
};

pub const TextAtlas = struct {
    allocator: std.mem.Allocator,
    source_blob: []const u8,
    tex_id: gl_mod.c.GLuint = 0,
    /// Set by `uploadGl()`, so metrics-only atlases never reference GL symbols.
    delete_texture: ?*const fn (*TextAtlas) void = null,
    font_count: usize,
    has_kerning: [MAX_FONTS]bool = @splat(false),
    faces: []BakedFace,
    extra_codepoints: []const u32 = &.{},
    extra_glyphs: []const GlyphMetric = &.{},
    shapes: []const BakedShape = &.{},
    shape_names: []const u8 = &.{},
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

    /// Inline so a comptime-known `opts.upload == false` never analyzes `uploadGl()`.
    pub inline fn init(allocator: std.mem.Allocator, blob: []const u8, opts: InitOptions) !*TextAtlas {
        const self = try initMetrics(allocator, blob, opts);
        if (opts.upload) {
            errdefer self.deinitEx(false); // a failed upload leaves no texture behind
            try self.uploadGl(opts.use_r11_eac);
        }
        return self;
    }

    fn initMetrics(allocator: std.mem.Allocator, blob: []const u8, opts: InitOptions) !*TextAtlas {
        const parsed = try parseAtlasBlob(blob);
        const self = try allocator.create(TextAtlas);
        errdefer allocator.destroy(self);

        const faces = try allocator.alloc(BakedFace, parsed.header.face_count);
        errdefer allocator.free(faces);
        const kern = try allocator.alloc([KERN_N * KERN_N]i16, parsed.header.font_count);
        errdefer allocator.free(kern);

        const codepoints = try allocator.alloc(u32, parsed.header.extra_codepoint_count);
        errdefer allocator.free(codepoints);
        const metrics = try allocator.alloc(GlyphMetric, codepoints.len * faces.len);
        errdefer allocator.free(metrics);
        const shapes = try allocator.alloc(BakedShape, parsed.header.shape_count);
        errdefer allocator.free(shapes);
        const names = try allocator.alloc(u8, parsed.header.string_len);
        errdefer allocator.free(names);
        try decodeAtlasMetadataWithShapes(allocator, parsed, faces, kern, codepoints, metrics, .{ .shapes = shapes, .names = names });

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
            .extra_codepoints = codepoints,
            .extra_glyphs = metrics,
            .shapes = shapes,
            .shape_names = names,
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

        self.initLookup(opts.min_space_em);
        return self;
    }

    fn initLookup(self: *TextAtlas, min_space_em: f32) void {
        for (self.faces) |*face| {
            face.coverage = face.bakedCoverage(); // before `min_space_em` edits any advance
            const first_adv = face.glyphs[0].xadvance;
            var is_mono = first_adv >= 0.0;
            for (1..ASCII_COUNT) |gi| {
                if (@as(u32, @bitCast(face.glyphs[gi].xadvance)) != @as(u32, @bitCast(first_adv))) {
                    is_mono = false;
                    break;
                }
            }
            face.mono_advance = if (is_mono) first_adv else -1.0;
            if (!is_mono and min_space_em > 0.0 and std.math.isFinite(min_space_em)) {
                const min_adv = min_space_em * face.px;
                // A subset can map space or NBSP to '?'. Keep such aliases metrically identical.
                for ([_]usize{ 0, ASCII_COUNT }) |space_idx| {
                    const space = &face.glyphs[space_idx];
                    if (space.xadvance < min_adv and !std.meta.eql(space.*, face.glyphs[FALLBACK_INDEX])) space.xadvance = min_adv;
                }
            }
        }
        for (0..self.font_count) |fi| {
            self.has_kerning[fi] = std.mem.findNone(i16, &self.kern[fi], &.{0}) != null;
            for (0..self.lookup_stride) |sz| self.face_indices[fi * self.lookup_stride + sz] = @intCast(self.nearestFace(fi, @floatFromInt(sz)));
        }
    }

    /// Inflates on demand, uploads to GPU (`GL_COMPRESSED_R11_EAC` or `GL_R8` fallback),
    /// and immediately frees the transient CPU buffer so decoded pixels never stay in RSS.
    /// Returns `error.NoGlContext` when no GL context is current. Meant for the first upload and for a
    /// recreated context: the previous `tex_id` died with its context, so it is dropped, not deleted.
    pub fn uploadGl(self: *TextAtlas, use_r11_eac: bool) !void {
        const gl = gl_mod.c;
        if (gl_mod.getString(gl.GL_VERSION).len == 0) return error.NoGlContext;

        const t_inflate = tmp_name.monotonicNs();
        const parsed = try parseAtlasBlob(self.source_blob);
        const eac_bytes = takePreloaded(self.source_blob) orelse try inflateAtlasEac(bitmap_allocator, parsed);
        defer bitmap_allocator.free(eac_bytes);
        self.inflate_ns = tmp_name.monotonicNs() -| t_inflate;

        const t_upload = tmp_name.monotonicNs();
        // Cold path: drop earlier errors (bounded, a lost context never clears) so ours is detectable.
        for (0..8) |_| if (gl.glGetError() == gl.GL_NO_ERROR) break;
        gl.glGenTextures(1, &self.tex_id);
        self.delete_texture = deleteTexture;
        errdefer deleteTexture(self);
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex_id);
        inline for (.{
            .{ gl.GL_TEXTURE_BASE_LEVEL, 0 },               .{ gl.GL_TEXTURE_MAX_LEVEL, 0 },
            .{ gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR },    .{ gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR },
            .{ gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE }, .{ gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE },
        }) |p| gl.glTexParameteri(gl.GL_TEXTURE_2D, p[0], @intCast(p[1]));

        gl_mod.resetPixelUnpack();
        if ((comptime @hasDecl(gl, "glTexStorage2D")) and use_r11_eac) {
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
        if (gl.glGetError() != gl.GL_NO_ERROR) return error.GlAtlasUploadFailed;
        self.upload_ns = tmp_name.monotonicNs() -| t_upload;
    }

    fn deleteTexture(self: *TextAtlas) void {
        gl_mod.c.glDeleteTextures(1, &self.tex_id);
        self.tex_id = 0;
    }

    pub fn deinitEx(self: *TextAtlas, gl_valid: bool) void {
        if (gl_valid) if (self.delete_texture) |delete| delete(self);
        self.allocator.free(self.face_indices);
        self.allocator.free(self.kern);
        self.allocator.free(self.faces);
        self.allocator.free(self.extra_glyphs);
        self.allocator.free(self.extra_codepoints);
        self.allocator.free(self.shapes);
        self.allocator.free(self.shape_names);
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

    /// `pickFace` for drawing at `dpr` device px per logical px: prefers the baked face nearest
    /// `font_size * dpr`, with `scale` still mapping it to logical px. Faces missing a glyph the 1x
    /// face has are skipped, so a digits-only display size never turns HiDPI text into '?'.
    /// Measure with `pickFace` / `measureText`: layout must not depend on `dpr`.
    pub fn pickFaceForDpr(self: *const TextAtlas, font_id: u16, font_size: u16, dpr: f32) Picked {
        var picked = self.pickFace(font_id, font_size);
        const density = sanitizeDpr(dpr);
        if (density == 1.0) return picked;
        const base = picked.face;
        const logical_px = picked.scale * base.px;
        const target_px = logical_px * density;
        const slot: usize = @min(@as(usize, @intFromFloat(@round(target_px))), self.lookup_stride - 1);
        picked.face = &self.faces[self.face_indices[@as(usize, base.font_id) * self.lookup_stride + slot]];
        if (!compatibleFace(picked.face, base)) {
            picked.face = base;
            for (self.faces) |*f| {
                if (compatibleFace(f, base) and faceDistance(f.px, target_px) < faceDistance(picked.face.px, target_px))
                    picked.face = f;
            }
        }
        picked.scale = logical_px / picked.face.px;
        return picked;
    }

    fn compatibleFace(candidate: *const BakedFace, base: *const BakedFace) bool {
        return candidate.font_id == base.font_id and (candidate.sdf_spread_px > 0) == (base.sdf_spread_px > 0) and
            candidate.coverage.supersetOf(base.coverage);
    }

    /// Density below 1x, NaN, or infinity draws like 1x; the cap keeps pixel math in range.
    fn sanitizeDpr(dpr: f32) f32 {
        return if (std.math.isFinite(dpr)) std.math.clamp(dpr, 1.0, 16.0) else 1.0;
    }

    /// Shrinking a larger face looks better than stretching a smaller one.
    fn faceDistance(px: f32, target_px: f32) f32 {
        return if (px >= target_px) px - target_px else (target_px - px) * 1.6;
    }

    /// Face selection uses pixel size alone, independent of baked subset coverage.
    fn nearestFace(self: *const TextAtlas, want_fid: usize, target_px: f32) usize {
        var best_idx: usize = 0;
        var best_diff: f32 = 1e9;
        for (self.faces, 0..) |*f, idx| {
            if (f.font_id != want_fid) continue;
            const diff = faceDistance(f.px, target_px);
            if (diff < best_diff) {
                best_diff = diff;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    /// Decodes the codepoint at `idx` and steps past it exactly like measuring and drawing do: an
    /// invalid byte yields '?' and advances by one, an incomplete trailing sequence yields one '?'.
    pub fn nextCodepointSafe(bytes: []const u8, idx: *usize) ?u21 {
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

    const no_kern_row: [KERN_N]i16 = @splat(0);

    inline fn nextGlyph(face: *const BakedFace, bytes: []const u8, idx: *usize) usize {
        const ascii = bytes[idx.*] -% @as(u8, ASCII_FIRST);
        if (ascii < ASCII_COUNT) {
            idx.* += 1;
            return ascii;
        }
        const cp = nextCodepointSafe(bytes, idx).?;
        return glyphIndexForCodepoint(cp) orelse face.findExtra(cp);
    }

    inline fn stepKern(table: *const [KERN_N * KERN_N]i16, row: **const [KERN_N]i16, gi: usize, kern_scale: f32) f32 {
        if (kernClass(gi)) |class| {
            const units = row.*[class];
            row.* = table[class * KERN_N ..][0..KERN_N];
            if (units != 0) return @as(f32, @floatFromInt(units)) * kern_scale;
        } else row.* = &no_kern_row;
        return 0.0;
    }

    pub const LineMeasure = struct {
        picked: Picked,
        table: *const [KERN_N * KERN_N]i16,
        has_kern: bool = true,
        spacing: f32,
        row: *const [KERN_N]i16 = &no_kern_row,
        advance: f32 = 0,
        truncated: bool = false,
        /// Fixed-pitch faces count ASCII glyphs and sum only the rest, so a line measures the same
        /// however many `extend()` calls built it.
        mono_glyphs: usize = 0,
        mono_rest: f32 = 0,

        inline fn incomplete(bytes: []const u8, index: usize) bool {
            return (std.unicode.utf8ByteSequenceLength(bytes[index]) catch 1) > bytes.len - index;
        }

        inline fn scan(line: *LineMeasure, bytes: []const u8, comptime unscaled: bool, comptime hold_incomplete: bool) usize {
            const face = line.picked.face;
            const scale = line.picked.scale;
            const kern_scale = if (unscaled) face.unit_scale else face.unit_scale * scale;
            const has_kern = line.has_kern;
            var pen = line.advance;
            var row = line.row;
            var i: usize = 0;
            var last: usize = 0;
            while (i < bytes.len) {
                last = i;
                const gi = nextGlyph(face, bytes, &i);
                if (hold_incomplete and i == bytes.len and incomplete(bytes, last)) {
                    i = last;
                    break;
                }
                if (has_kern) pen += stepKern(line.table, &row, gi, kern_scale);
                const adv = face.metric(gi).xadvance;
                pen += (if (unscaled) adv else adv * scale) + line.spacing;
            }
            line.advance = pen;
            line.row = row;
            if (bytes.len != 0) line.truncated = !hold_incomplete and incomplete(bytes, last);
            return i;
        }

        fn extendMono(line: *LineMeasure, bytes: []const u8, comptime hold_incomplete: bool) usize {
            const face = line.picked.face;
            var i: usize = 0;
            var all_ascii = true;
            for (bytes) |b| if (b < 32 or b > 126) {
                all_ascii = false;
                break;
            };
            if (all_ascii) {
                i = bytes.len;
                line.mono_glyphs += bytes.len;
                if (bytes.len != 0) line.truncated = false;
            } else {
                var last: usize = 0;
                while (i < bytes.len) {
                    last = i;
                    const gi = nextGlyph(face, bytes, &i);
                    if (hold_incomplete and i == bytes.len and incomplete(bytes, last)) {
                        i = last;
                        break;
                    }
                    if (gi < ASCII_COUNT) line.mono_glyphs += 1 else line.mono_rest += face.metric(gi).xadvance + line.spacing;
                }
                line.truncated = !hold_incomplete and incomplete(bytes, last);
            }
            line.advance = @as(f32, @floatFromInt(line.mono_glyphs)) * (face.mono_advance + line.spacing) + line.mono_rest;
            return i;
        }

        inline fn extendImpl(line: *LineMeasure, bytes: []const u8, comptime hold_incomplete: bool) usize {
            const unscaled = line.picked.scale == 1.0;
            if (!line.has_kern and unscaled and line.picked.face.mono_advance >= 0.0) return line.extendMono(bytes, hold_incomplete);
            return if (unscaled) line.scan(bytes, true, hold_incomplete) else line.scan(bytes, false, hold_incomplete);
        }

        pub fn extend(line: *LineMeasure, bytes: []const u8) void {
            _ = line.extendImpl(bytes, false);
        }

        /// Appends the chunk through the last complete glyph and returns the number
        /// of bytes consumed. Retain a trailing incomplete sequence for the next chunk.
        pub fn extendComplete(line: *LineMeasure, bytes: []const u8) usize {
            return line.extendImpl(bytes, true);
        }

        pub fn width(line: LineMeasure) f32 {
            return @ceil(@max(line.advance, 0.0));
        }
    };

    pub fn lineMeasure(self: *const TextAtlas, font_id: u16, font_size: u16, letter_spacing: u16) LineMeasure {
        const picked = self.pickFace(font_id, font_size);
        return .{ .picked = picked, .table = &self.kern[picked.kern_font], .has_kern = self.has_kerning[picked.kern_font], .spacing = @as(f32, @floatFromInt(letter_spacing)) + picked.tracking };
    }

    fn lineHeight(picked: Picked, font_size: u16) f32 {
        return @ceil(@max((picked.face.ascent - picked.face.descent) * picked.scale, @as(f32, @floatFromInt(font_size))));
    }

    fn measureRaw(self: *const TextAtlas, text: []const u8, font_id: u16, font_size: u16, letter_spacing: u16) clay.Clay_Dimensions {
        var line = self.lineMeasure(font_id, font_size, letter_spacing);
        line.extend(text);
        return .{ .width = @max(line.advance, 0.0), .height = lineHeight(line.picked, font_size) };
    }

    pub fn naturalLineHeight(self: *const TextAtlas, font_id: u16, font_size: u16) f32 {
        return lineHeight(self.pickFace(font_id, font_size), font_size);
    }

    pub fn measureText(self: *const TextAtlas, text: []const u8, font_id: u16, font_size: u16, letter_spacing: u16) clay.Clay_Dimensions {
        var dims = self.measureRaw(text, font_id, font_size, letter_spacing);
        dims.width = @ceil(dims.width);
        return dims;
    }

    /// Clay measures each word and space independently and sums the returned widths;
    /// return exact unrounded advance so multi-word lines don't accumulate per-word `@ceil` inflation.
    pub fn measureCallback(text: []const u8, font_id: u16, font_size: u16, letter_spacing: u16, user_data: ?*anyopaque) clay.Clay_Dimensions {
        const self: *const TextAtlas = @ptrCast(@alignCast(user_data orelse return .{ .width = 0, .height = 20 }));
        return self.measureRaw(text, font_id, font_size, letter_spacing);
    }

    pub const InkBounds = struct { x0: f32, y0: f32, x1: f32, y1: f32 };

    /// Returns the UTF-8 lookup name for a shape from this atlas.
    pub fn shapeName(self: *const TextAtlas, shape: *const BakedShape) []const u8 {
        return self.shape_names[shape.name_offset..][0..shape.name_len];
    }

    pub fn findShape(self: *const TextAtlas, name: []const u8) ?*const BakedShape {
        if (name.len == 0 or name.len > MAX_SHAPE_NAME_LEN) return null;
        const hash = std.hash.Wyhash.hash(0, name);
        var lo: usize = 0;
        var hi = self.shapes.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const shape = &self.shapes[mid];
            const order = if (hash == shape.name_hash)
                std.mem.order(u8, name, self.shapeName(shape))
            else
                std.math.order(hash, shape.name_hash);
            switch (order) {
                .lt => hi = mid,
                .gt => lo = mid + 1,
                .eq => return shape,
            }
        }
        return null;
    }

    /// Appends a padded icon quad in logical coordinates. Its inside/edge is sampled
    /// with the same SDF shader used by display text.
    pub fn appendShapeInstance(self: *const TextAtlas, allocator: std.mem.Allocator, instances: *std.ArrayList(GlyphInstance), name: []const u8, x: f32, y: f32, w: f32, h: f32, rgba: [4]u8, dpr: f32) ?InkBounds {
        const shape = self.findShape(name) orelse return null;
        const x1 = x + w;
        const y1 = y + h;
        if (!std.math.isFinite(x) or !std.math.isFinite(y) or !std.math.isFinite(x1) or
            !std.math.isFinite(y1) or x1 <= x or y1 <= y) return null;
        const range = shape.sdf_spread_px * @min(w / shape.w, h / shape.h) * dpr;
        if (!std.math.isFinite(range) or range <= 0) return null;
        instances.append(allocator, .{
            .pos = .{ x, y, x1, y1 },
            .uv_q = GlyphInstance.packUvQ(shape.u0, shape.v0, shape.u1, shape.v1, @floatFromInt(self.width), @floatFromInt(self.height)),
            .color = rgba,
            .sdf_px_range = range,
        }) catch return null;
        return .{ .x0 = x, .y0 = y, .x1 = x1, .y1 = y1 };
    }

    /// Appends pre-positioned glyphs in caller-supplied order. The run uses the
    /// normal text baseline within box_h and preserves fractional positions and
    /// signed advances. Callers supply kerning, tracking and shaping offsets.
    pub fn appendShapedGlyphs(self: *const TextAtlas, allocator: std.mem.Allocator, instances: *std.ArrayList(GlyphInstance), glyphs: []const ShapedGlyph, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, rgba: [4]u8, raw_dpr: f32) ?InkBounds {
        const dpr = sanitizeDpr(raw_dpr);
        const picked = self.pickFaceForDpr(font_id, font_size, dpr);
        const face = picked.face;
        const scale = picked.scale;
        const baseline = y + (box_h + (face.ascent + face.descent) * scale) * 0.5;
        const aw: f32 = @floatFromInt(self.width);
        const ah: f32 = @floatFromInt(self.height);
        const sdf_range = face.sdf_spread_px * scale * dpr;
        var pen_x = x;
        var min_x: f32 = std.math.inf(f32);
        var min_y: f32 = std.math.inf(f32);
        var max_x: f32 = -std.math.inf(f32);
        var max_y: f32 = -std.math.inf(f32);
        var emitted = false;
        for (glyphs) |glyph| {
            const cp: u21 = if (glyph.codepoint <= 0x10FFFF) @intCast(glyph.codepoint) else '?';
            const g = face.metric(glyphIndexForCodepoint(cp) orelse face.findExtra(cp));
            const gx = pen_x + glyph.x_offset + g.xoff * scale;
            const gy = baseline + glyph.y_offset + g.yoff * scale;
            pen_x += glyph.x_advance;
            if (g.w == 0 or g.h == 0) continue;
            instances.ensureUnusedCapacity(allocator, 1) catch break;
            instances.items.len += writeGlyph(.glyph_instances, instances.items.ptr + instances.items.len, g, aw, ah, gx, gy, gx + g.w * scale, gy + g.h * scale, rgba, sdf_range, &min_x, &min_y, &max_x, &max_y, &emitted);
        }
        return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
    }

    const EmitTarget = enum {
        colored_quads,
        glyph_instances,
        fn stride(comptime self: EmitTarget) usize {
            return if (self == .colored_quads) 4 else 1;
        }
    };

    fn ListForTarget(comptime target: EmitTarget) type {
        return if (target == .colored_quads) std.ArrayList(ColoredVertex) else std.ArrayList(GlyphInstance);
    }

    inline fn writeGlyph(
        comptime target: EmitTarget,
        dst: anytype,
        g: *const GlyphMetric,
        atlas_w: f32,
        atlas_h: f32,
        gx0: f32,
        gy0: f32,
        gx1: f32,
        gy1: f32,
        rgba: [4]u8,
        sdf_px_range: f32,
        min_x: *f32,
        min_y: *f32,
        max_x: *f32,
        max_y: *f32,
        emitted: *bool,
    ) usize {
        switch (target) {
            .colored_quads => dst[0..4].* = .{
                .{ .pos = .{ gx0, gy0 }, .uv = .{ g.u0, g.v0 }, .color = rgba },
                .{ .pos = .{ gx1, gy0 }, .uv = .{ g.u1, g.v0 }, .color = rgba },
                .{ .pos = .{ gx1, gy1 }, .uv = .{ g.u1, g.v1 }, .color = rgba },
                .{ .pos = .{ gx0, gy1 }, .uv = .{ g.u0, g.v1 }, .color = rgba },
            },
            .glyph_instances => dst[0] = .{
                .pos = .{ gx0, gy0, gx1, gy1 },
                .uv_q = GlyphInstance.packUvQ(g.u0, g.v0, g.u1, g.v1, atlas_w, atlas_h),
                .color = rgba,
                .sdf_px_range = sdf_px_range,
            },
        }
        min_x.* = @min(min_x.*, gx0);
        min_y.* = @min(min_y.*, gy0);
        max_x.* = @max(max_x.*, gx1);
        max_y.* = @max(max_y.*, gy1);
        emitted.* = true;
        return target.stride();
    }

    /// Rounds a logical coordinate to the device pixel grid.
    inline fn snapPx(v: f32, dpr: f32) f32 {
        return if (dpr == 1.0) @round(v) else @round(v * dpr) / dpr;
    }

    noinline fn emitGlyphsGeneral(
        comptime target: EmitTarget,
        allocator: std.mem.Allocator,
        out: *ListForTarget(target),
        face: *const BakedFace,
        atlas_w: f32,
        atlas_h: f32,
        table: *const [KERN_N * KERN_N]i16,
        has_kern: bool,
        reserved: bool,
        text: []const u8,
        start_pen_x: f32,
        baseline_y: f32,
        ls: f32,
        scale: f32,
        dpr: f32,
        rgba: [4]u8,
    ) ?InkBounds {
        const kern_scale = face.unit_scale * scale;
        const sdf_px_range = face.sdf_spread_px * scale * dpr;
        var pen_x = start_pen_x;
        var row = &no_kern_row;
        var min_x: f32 = std.math.inf(f32);
        var min_y: f32 = std.math.inf(f32);
        var max_x: f32 = -std.math.inf(f32);
        var max_y: f32 = -std.math.inf(f32);
        var emitted = false;
        var i: usize = 0;

        while (i < text.len) {
            const gi = nextGlyph(face, text, &i);
            if (has_kern) pen_x += stepKern(table, &row, gi, kern_scale);
            const g = face.metric(gi);
            if (g.w > 0.0 and g.h > 0.0) {
                const gx0 = snapPx(pen_x + g.xoff * scale, dpr);
                const gy0 = snapPx(baseline_y + g.yoff * scale, dpr);
                if (!reserved) {
                    out.ensureUnusedCapacity(allocator, target.stride()) catch
                        return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
                }
                out.items.len += writeGlyph(target, out.items.ptr + out.items.len, g, atlas_w, atlas_h, gx0, gy0, gx0 + g.w * scale, gy0 + g.h * scale, rgba, sdf_px_range, &min_x, &min_y, &max_x, &max_y, &emitted);
            }
            pen_x += g.xadvance * scale + ls;
        }
        return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
    }

    fn appendTextBounded(self: *const TextAtlas, comptime target: EmitTarget, allocator: std.mem.Allocator, out: *ListForTarget(target), text: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, rgba: [4]u8, raw_dpr: f32) ?InkBounds {
        if (text.len == 0) return null;
        const dpr = sanitizeDpr(raw_dpr);
        const picked = self.pickFaceForDpr(font_id, font_size, dpr);
        const face = picked.face;
        const scale = picked.scale;
        const atlas_w: f32 = @floatFromInt(self.width);
        const atlas_h: f32 = @floatFromInt(self.height);
        const table = &self.kern[picked.kern_font];
        const has_kern = self.has_kerning[picked.kern_font];
        const top_pad = (box_h - (face.ascent - face.descent) * scale) * 0.5;
        var pen_x = snapPx(x, dpr);
        const baseline_y = snapPx(y + top_pad + face.ascent * scale, dpr);
        const ls = @as(f32, @floatFromInt(letter_spacing)) + picked.tracking;
        const reserved = if (std.math.mul(usize, text.len, target.stride())) |cap| blk: {
            if (out.capacity - out.items.len < cap) out.ensureUnusedCapacity(allocator, cap) catch break :blk false;
            break :blk true;
        } else |_| false;
        if (!has_kern and scale == 1.0 and dpr == 1.0 and reserved) {
            const base = out.items.ptr + out.items.len;
            var count: usize = 0;
            var min_x: f32 = std.math.inf(f32);
            var min_y: f32 = std.math.inf(f32);
            var max_x: f32 = -std.math.inf(f32);
            var max_y: f32 = -std.math.inf(f32);
            var emitted = false;
            var i: usize = 0;
            while (i < text.len) {
                const g = face.metric(nextGlyph(face, text, &i));
                if (g.w > 0.0 and g.h > 0.0) {
                    const gx0 = @round(pen_x + g.xoff);
                    const gy0 = baseline_y + @round(g.yoff);
                    count += writeGlyph(target, base + count, g, atlas_w, atlas_h, gx0, gy0, gx0 + g.w, gy0 + g.h, rgba, face.sdf_spread_px, &min_x, &min_y, &max_x, &max_y, &emitted);
                }
                pen_x += g.xadvance + ls;
            }
            out.items.len += count;
            return if (emitted) .{ .x0 = min_x, .y0 = min_y, .x1 = max_x, .y1 = max_y } else null;
        }
        return emitGlyphsGeneral(target, allocator, out, face, atlas_w, atlas_h, table, has_kern, reserved, text, pen_x, baseline_y, ls, scale, dpr, rgba);
    }

    pub fn appendColoredQuads(self: *const TextAtlas, allocator: std.mem.Allocator, verts: *std.ArrayList(ColoredVertex), text: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, color: [4]f32) void {
        _ = self.appendColoredQuadsBounded(allocator, verts, text, x, y, box_h, font_id, font_size, letter_spacing, color);
    }

    pub fn appendColoredQuadsBounded(self: *const TextAtlas, allocator: std.mem.Allocator, verts: *std.ArrayList(ColoredVertex), text: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, color: [4]f32) ?InkBounds {
        var rgba: [4]u8 = undefined;
        for (&rgba, color) |*byte, channel| byte.* = @intFromFloat(@round(std.math.clamp(channel, 0.0, 1.0) * 255.0));
        return self.appendTextBounded(.colored_quads, allocator, verts, text, x, y, box_h, font_id, font_size, letter_spacing, rgba, 1.0);
    }

    pub fn appendGlyphInstancesBounded(self: *const TextAtlas, allocator: std.mem.Allocator, instances: *std.ArrayList(GlyphInstance), text: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, rgba: [4]u8) ?InkBounds {
        return self.appendGlyphInstancesBoundedDpr(allocator, instances, text, x, y, box_h, font_id, font_size, letter_spacing, rgba, 1.0);
    }

    /// `appendGlyphInstancesBounded` for a framebuffer with `dpr` device px per logical px: samples the
    /// face `pickFaceForDpr` chooses and snaps glyphs to device pixels. Positions stay logical and
    /// advances match `measureText`, so text never reflows with density. `dpr <= 1` is identical to
    /// `appendGlyphInstancesBounded`.
    pub fn appendGlyphInstancesBoundedDpr(self: *const TextAtlas, allocator: std.mem.Allocator, instances: *std.ArrayList(GlyphInstance), text: []const u8, x: f32, y: f32, box_h: f32, font_id: u16, font_size: u16, letter_spacing: u16, rgba: [4]u8, dpr: f32) ?InkBounds {
        return self.appendTextBounded(.glyph_instances, allocator, instances, text, x, y, box_h, font_id, font_size, letter_spacing, rgba, dpr);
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
    var kern = [_][KERN_N * KERN_N]i16{@splat(0)};
    var face_indices: [65]u8 = @splat(0);
    const atlas = TextAtlas{
        .allocator = allocator,
        .source_blob = &.{},
        .font_count = 1,
        .has_kerning = @splat(false),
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

    var verts: std.ArrayList(ColoredVertex) = .empty;
    defer verts.deinit(allocator);
    var insts: std.ArrayList(GlyphInstance) = .empty;
    defer insts.deinit(allocator);

    const color_f = [4]f32{ 230.0 / 255.0, 235.0 / 255.0, 245.0 / 255.0, 1.0 };
    const color_u8 = [4]u8{ 230, 235, 245, 255 };
    const b_verts = atlas.appendColoredQuadsBounded(allocator, &verts, "C123", 10.0, 20.0, 24.0, 0, 14, 0, color_f).?;
    const b_insts = atlas.appendGlyphInstancesBounded(allocator, &insts, "C123", 10.0, 20.0, 24.0, 0, 14, 0, color_u8).?;
    try std.testing.expectEqual(b_verts, b_insts);
    try std.testing.expectEqual(@as(usize, 4), insts.items.len);
    try std.testing.expectEqual(insts.items.len * 4, verts.items.len);
    for (insts.items, 0..) |g, idx| {
        const v0 = verts.items[idx * 4 + 0];
        const v2 = verts.items[idx * 4 + 2];
        try std.testing.expectEqual(v0.pos, g.pos[0..2].*);
        try std.testing.expectEqual(v2.pos, g.pos[2..4].*);
        const uv = g.uvNormalized(@floatFromInt(atlas.width), @floatFromInt(atlas.height));
        try std.testing.expectEqual(v0.uv, uv[0..2].*);
        try std.testing.expectEqual(v2.uv, uv[2..4].*);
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
        defer comp.deinit(allocator);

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

test "KLA1 extended metadata round-trips a supplementary-plane glyph" {
    const allocator = std.testing.allocator;
    const bread: GlyphMetric = .{
        .u0 = 0.125,
        .v0 = 0.25,
        .u1 = 0.25,
        .v1 = 0.375,
        .w = 8,
        .h = 8,
        .yoff = -8,
        .xadvance = 12,
    };
    const face: BakedFace = .{
        .font_id = 0,
        .px = 16,
        .unit_scale = 1,
        .ascent = 12,
        .descent = -4,
        .line_gap = 0,
        .extra_codepoints = &.{'🍞'},
        .extra_glyphs = &.{bread},
    };
    var blob: std.Io.Writer.Allocating = .init(allocator);
    defer blob.deinit();
    try writeAtlasPrefix(allocator, &blob.writer, .{
        .atlas_w = 64,
        .atlas_h = 64,
        .used_rows = 32,
        .font_count = 1,
        .face_count = 1,
        .overflow_glyphs = 0,
        .missing_glyphs = 0,
        .compressed_bitmap_len = 0,
    }, &.{face}, &.{@splat(0)});
    const atlas = try TextAtlas.init(allocator, blob.written(), .{ .upload = false });
    defer atlas.deinit();
    try std.testing.expectEqual(@as(f32, 12), atlas.measureText("🍞", 0, 16, 0).width);
    var insts: std.ArrayList(GlyphInstance) = .empty;
    defer insts.deinit(allocator);
    _ = atlas.appendGlyphInstancesBounded(allocator, &insts, "🍞", 0, 0, 16, 0, 16, 0, @splat(255));
    try std.testing.expectEqual(@as(usize, 1), insts.items.len);
    try std.testing.expectEqual([4]f32{ bread.u0, bread.v0, bread.u1, bread.v1 }, insts.items[0].uvNormalized(@floatFromInt(atlas.width), @floatFromInt(atlas.height)));

    const damaged = try allocator.dupe(u8, blob.written());
    defer allocator.free(damaged);
    std.mem.writeInt(u32, damaged[40..44], MAX_EXTRA_CODEPOINTS + 1, .little);
    try std.testing.expectError(error.BadTextAtlas, parseAtlasBlob(damaged));
    std.mem.writeInt(u32, damaged[40..44], 0, .little);
    try std.testing.expectError(error.BadTextAtlas, parseAtlasBlob(damaged));
}
