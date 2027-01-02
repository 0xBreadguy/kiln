//! Manifest-driven host build tool: rasterizes fonts with `stb_truetype` and emits a
//! KLA1 coverage or KLA2 hybrid glyph/icon atlas (LZ4 metadata + chunked LZ4 `GL_COMPRESSED_R11_EAC` + Wyhash).
//!
//! Trust boundary: build-time host tool for trusted project font assets (never linked into target
//! runtime binaries). Structural SFNT bounds are pre-validated before `stbtt_InitFont`, but
//! untrusted third-party fonts should still be pre-sanitized with OTS or baked inside a sandbox.
//!
//! Run with `--help` for the CLI or use the consumer helper in build.zig.
//!
//! `--scales 1,2` also bakes every size of that font (subset sizes included) at 2x, so
//! `TextAtlas.pickFaceForDpr` has a native face to draw from on HiDPI displays.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const atlas_mod = kiln.text.atlas;
const eac_r11 = kiln.text.eac_r11;

const debug_mode = builtin.mode == .debug or builtin.mode == .safe;
pub const std_options: std.Options = .{
    .allow_stack_tracing = debug_mode,
    .networking = false,
    .signal_stack_size = if (debug_mode) 1 << 18 else null,
};

const stb = struct {
    pub const stbtt__buf = extern struct {
        data: ?[*]u8,
        cursor: c_int,
        size: c_int,
    };

    pub const stbtt_fontinfo = extern struct {
        userdata: ?*anyopaque,
        data: ?[*]u8,
        fontstart: c_int,
        numGlyphs: c_int,
        loca: c_int,
        head: c_int,
        glyf: c_int,
        hhea: c_int,
        hmtx: c_int,
        vhea: c_int,
        vmtx: c_int,
        kern: c_int,
        gpos: c_int,
        svg: c_int,
        index_map: c_int,
        indexToLocFormat: c_int,
        cff: stbtt__buf,
        charstrings: stbtt__buf,
        gsubrs: stbtt__buf,
        subrs: stbtt__buf,
        fontdicts: stbtt__buf,
        fdselect: stbtt__buf,
    };

    pub const Vertex = extern struct {
        x: i16,
        y: i16,
        cx: i16,
        cy: i16,
        cx1: i16,
        cy1: i16,
        kind: u8,
        padding: u8,

        fn position(x: i16, y: i16, scale: f64) Point {
            return .{ @as(f64, @floatFromInt(x)) * scale, -@as(f64, @floatFromInt(y)) * scale };
        }
    };

    pub extern fn stbtt_GetCodepointShape(info: *const stbtt_fontinfo, codepoint: c_int, vertices: *?[*]Vertex) callconv(.c) c_int;
    pub extern fn stbtt_FreeShape(info: *const stbtt_fontinfo, vertices: [*]Vertex) callconv(.c) void;
    pub extern fn stbtt_InitFont(info: *stbtt_fontinfo, data: [*]const u8, offset: c_int) callconv(.c) c_int;
    pub extern fn stbtt_FindGlyphIndex(info: *const stbtt_fontinfo, unicode_codepoint: c_int) callconv(.c) c_int;
    pub extern fn stbtt_ScaleForMappingEmToPixels(info: *const stbtt_fontinfo, pixels: f32) callconv(.c) f32;
    pub extern fn stbtt_GetFontVMetrics(info: *const stbtt_fontinfo, ascent: ?*c_int, descent: ?*c_int, lineGap: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_GetGlyphHMetrics(info: *const stbtt_fontinfo, glyph_index: c_int, advanceWidth: ?*c_int, leftSideBearing: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_GetGlyphKernAdvance(info: *const stbtt_fontinfo, glyph1: c_int, glyph2: c_int) callconv(.c) c_int;
    pub extern fn stbtt_GetGlyphBitmapBox(font: *const stbtt_fontinfo, glyph: c_int, scale_x: f32, scale_y: f32, ix0: ?*c_int, iy0: ?*c_int, ix1: ?*c_int, iy1: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_MakeGlyphBitmap(info: *const stbtt_fontinfo, output: [*]u8, out_w: c_int, out_h: c_int, out_stride: c_int, scale_x: f32, scale_y: f32, glyph: c_int) callconv(.c) void;
    pub extern fn stbtt_GetCodepointSDF(info: *const stbtt_fontinfo, scale: f32, codepoint: c_int, padding: c_int, onedge_value: u8, pixel_dist_scale: f32, width: *c_int, height: *c_int, xoff: *c_int, yoff: *c_int) callconv(.c) ?[*]u8;
    pub extern fn stbtt_FreeSDF(bitmap: [*]u8, userdata: ?*anyopaque) callconv(.c) void;
};

comptime {
    const P = @sizeOf(?*anyopaque);
    if (@sizeOf(stb.stbtt__buf) != P + 8 or @offsetOf(stb.stbtt__buf, "cursor") != P) @compileError("stbtt__buf ABI mismatch");
    if (@sizeOf(stb.stbtt_fontinfo) != 8 * P + 104 or @offsetOf(stb.stbtt_fontinfo, "head") != 2 * P + 12 or
        @offsetOf(stb.stbtt_fontinfo, "cff") != 2 * P + 56 or @offsetOf(stb.stbtt_fontinfo, "fdselect") != 7 * P + 96)
    {
        @compileError("stbtt_fontinfo ABI mismatch");
    }
}

const KERN_N = atlas_mod.KERN_N;
const GLYPHS_PER_FACE = atlas_mod.GLYPHS_PER_FACE;

const FaceInput = struct { px: f32, subset: ?atlas_mod.GlyphSet = null, sdf: bool = false };
const FontInput = struct { path: []const u8, faces: std.ArrayList(FaceInput), subset: ?atlas_mod.GlyphSet = null, scales: ?[]const f32 = null };

const BakedSpec = struct { font_id: u16, px: f32, glyphs: atlas_mod.GlyphSet, sdf: bool };
const BakeFormat = enum { auto, kla1, kla2 };

const Rect = struct {
    w: u16,
    h: u16,
    pixels: []const u8,
    sdf: bool = false,
    x: u16 = 0,
    y: u16 = 0,
    parent: ?struct { index: usize, dx: u16, dy: u16 } = null,
};

const FillRule = enum { nonzero, evenodd };
const IconInput = struct {
    name: []const u8,
    source: []const u8,
    file: bool,
    viewbox_w: f32,
    viewbox_h: f32,
    size_px: u16,
    stroke_width: f32,
    fill_rule: FillRule,
    spread_px: f32,

    fn hash(icon: IconInput) u64 {
        return std.hash.Wyhash.hash(0, icon.name);
    }

    fn lessThan(_: void, a: IconInput, b: IconInput) bool {
        return if (a.hash() == b.hash()) std.mem.lessThan(u8, a.name, b.name) else a.hash() < b.hash();
    }
};

fn parseFont(allocator: std.mem.Allocator, path: []const u8, sizes_str: []const u8) !FontInput {
    if (path.len == 0) return error.InvalidFontSpec;
    var faces: std.ArrayList(FaceInput) = .empty;
    if (sizes_str.len != 0) {
        for (try parseSizes(allocator, sizes_str)) |px| try faces.append(allocator, .{ .px = px });
    }
    return .{ .path = path, .faces = faces };
}

fn parseSizes(allocator: std.mem.Allocator, sizes_str: []const u8) ![]const f32 {
    var sizes: std.ArrayList(f32) = .empty;
    var it = std.mem.splitScalar(u8, sizes_str, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const sz = try std.fmt.parseFloat(f32, trimmed);
        if (!std.math.isFinite(sz) or sz < 6.0 or sz > 512.0) return error.InvalidFontSize;
        try sizes.append(allocator, sz);
    }
    if (sizes.items.len == 0) return error.InvalidFontSpec;
    return sizes.items;
}

fn parseScales(allocator: std.mem.Allocator, scales_str: []const u8) ![]const f32 {
    var scales: std.ArrayList(f32) = .empty;
    var it = std.mem.splitScalar(u8, scales_str, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const scale = try std.fmt.parseFloat(f32, trimmed);
        if (!std.math.isFinite(scale) or scale <= 0.0) return error.InvalidScale;
        try scales.append(allocator, scale);
    }
    if (scales.items.len == 0) return error.InvalidScale;
    return scales.items;
}

/// Replaces `font.faces` with every face at every scale, rounded to whole px (a scale of exactly 1
/// keeps the size as written). Sizes that collide bake once with the union of their glyphs, so a
/// scaled face always covers the face it was scaled from.
fn expandScales(allocator: std.mem.Allocator, font: *FontInput) !void {
    const scales = font.scales orelse return;
    if (scales.len == 1 and scales[0] == 1.0) return;
    var out: std.ArrayList(FaceInput) = .empty;
    for (scales) |scale| for (font.faces.items) |face| {
        const px = if (scale == 1.0) face.px else @round(face.px * scale);
        if (px < 6.0 or px > 512.0) return error.InvalidFontSize;
        const glyphs = face.subset orelse font.subset orelse atlas_mod.GlyphSet.full;
        for (out.items) |*prev| {
            if (prev.px != px or prev.sdf != face.sdf) continue;
            prev.subset.?.setUnion(glyphs);
            break;
        } else try out.append(allocator, .{ .px = px, .subset = glyphs, .sdf = face.sdf });
    };
    font.faces = out;
}

fn readBe(comptime T: type, blob: []const u8, off: usize) T {
    return std.mem.readInt(T, blob[off..][0..@sizeOf(T)], .big);
}

fn checkedAdd(a: usize, b: usize) error{InvalidFontFile}!usize {
    return std.math.add(usize, a, b) catch error.InvalidFontFile;
}

fn checkedMul(a: usize, b: usize) error{InvalidFontFile}!usize {
    return std.math.mul(usize, a, b) catch error.InvalidFontFile;
}

fn requireBounds(off: usize, len: usize, limit: usize) error{InvalidFontFile}!void {
    if ((try checkedAdd(off, len)) > limit) return error.InvalidFontFile;
}

/// Validates a `cmap` subtable against `cm_len` for all formats understood by `stbtt_FindGlyphIndex`.
fn validateCmapSubtable(blob: []const u8, cm_off: usize, cm_len: usize, sub_off: usize) !void {
    try requireBounds(sub_off, 4, cm_len);
    const base = cm_off + sub_off;
    switch (readBe(u16, blob, base)) {
        0 => {
            const bytes: usize = readBe(u16, blob, base + 2);
            if (bytes < 6) return error.InvalidFontFile;
            try requireBounds(sub_off, bytes, cm_len);
        },
        4 => {
            try requireBounds(sub_off, 14, cm_len);
            const seg_count_x2: usize = readBe(u16, blob, base + 6);
            if (seg_count_x2 < 2 or (seg_count_x2 & 1) != 0) return error.InvalidFontFile;
            const segcount = seg_count_x2 >> 1;
            try requireBounds(sub_off, try checkedAdd(16, segcount * 8), cm_len);

            var sr: usize = readBe(u16, blob, base + 8) >> 1;
            const entry_selector: usize = readBe(u16, blob, base + 10);
            const range_shift: usize = readBe(u16, blob, base + 12) >> 1;
            if (range_shift >= segcount or entry_selector > 16) return error.InvalidFontFile;
            var hi = range_shift;
            for (0..entry_selector) |_| {
                sr >>= 1;
                if (sr == 0) return error.InvalidFontFile;
                hi += sr;
                if (hi >= segcount) return error.InvalidFontFile;
            }

            const end_off = base + 14;
            const start_off = end_off + segcount * 2 + 2;
            const range_off = start_off + segcount * 4;
            for (0..segcount) |s| {
                const last = readBe(u16, blob, end_off + s * 2);
                const start = readBe(u16, blob, start_off + s * 2);
                if (start > last) return error.InvalidFontFile;
                const id_range_off: usize = readBe(u16, blob, range_off + s * 2);
                if (id_range_off != 0) {
                    const entry_rel = sub_off + 14 + segcount * 6 + 2 + s * 2;
                    const span = @as(usize, last - start) * 2;
                    try requireBounds(try checkedAdd(entry_rel, id_range_off), try checkedAdd(span, 2), cm_len);
                }
            }
        },
        6 => {
            try requireBounds(sub_off, 10, cm_len);
            const count: usize = readBe(u16, blob, base + 8);
            try requireBounds(sub_off + 10, count * 2, cm_len);
        },
        12, 13 => {
            try requireBounds(sub_off, 16, cm_len);
            const ngroups: usize = readBe(u32, blob, base + 12);
            if (ngroups > std.math.maxInt(i32)) return error.InvalidFontFile;
            try requireBounds(sub_off + 16, try checkedMul(ngroups, 12), cm_len);
        },
        else => return error.InvalidFontFile,
    }
}

const TableTag = enum { head, hhea, maxp, cmap, hmtx, loca, glyf, cff, kern };
const TABLE_MAP = std.StaticStringMap(TableTag).initComptime(.{
    .{ "head", .head }, .{ "hhea", .hhea }, .{ "maxp", .maxp },
    .{ "cmap", .cmap }, .{ "hmtx", .hmtx }, .{ "loca", .loca },
    .{ "glyf", .glyf }, .{ "CFF ", .cff },  .{ "kern", .kern },
});

/// Pre-validates SFNT header, unique table directory tags, core table bounds (`head`, `hhea`,
/// `maxp`, `cmap` formats 0/4/6/12/13, `hmtx`, `loca` monotonicity/containment in `glyf`,
/// `kern`) against `blob.len` before handing bytes to length-unaware `stbtt_InitFont`.
/// Note: `glyf`/composite glyph bodies and CFF/GPOS internals inside `stb_truetype` remain
/// length-unbounded; untrusted third-party fonts must be pre-sanitized with OTS or baked in a sandbox.
fn validateSfntBounds(blob: []const u8) !void {
    if (blob.len < 12 or blob.len > std.math.maxInt(i32)) return error.InvalidFontFile;
    const sfnt_ver = readBe(u32, blob, 0);
    const valid_ver = sfnt_ver == 0x00010000 or std.mem.eql(u8, blob[0..4], "OTTO") or std.mem.eql(u8, blob[0..4], "true") or std.mem.eql(u8, blob[0..4], "typ1");
    if (!valid_ver) return error.InvalidFontFile;

    const num_tables: usize = readBe(u16, blob, 4);
    if (num_tables == 0 or num_tables > 256) return error.InvalidFontFile;
    try requireBounds(12, try checkedMul(num_tables, 16), blob.len);

    const TableSlice = struct { off: usize, len: usize };
    var seen_tags: [256][4]u8 = undefined;
    var tables = std.EnumArray(TableTag, ?TableSlice).initFill(null);

    for (0..num_tables) |i| {
        const rec_off = 12 + i * 16;
        const tag = blob[rec_off..][0..4].*;
        // Reject duplicate SFNT table tags so an earlier unvalidated record cannot shadow a later one.
        for (seen_tags[0..i]) |prev| {
            if (std.mem.eql(u8, &prev, &tag)) return error.InvalidFontFile;
        }
        seen_tags[i] = tag;

        const off: usize = readBe(u32, blob, rec_off + 8);
        const len: usize = readBe(u32, blob, rec_off + 12);
        try requireBounds(off, len, blob.len);
        if (TABLE_MAP.get(&tag)) |kind| tables.set(kind, .{ .off = off, .len = len });
    }

    const h = tables.get(.head) orelse return error.InvalidFontFile;
    const hh = tables.get(.hhea) orelse return error.InvalidFontFile;
    const mp = tables.get(.maxp) orelse return error.InvalidFontFile;
    const cm = tables.get(.cmap) orelse return error.InvalidFontFile;
    const hm = tables.get(.hmtx) orelse return error.InvalidFontFile;
    if (h.len < 54 or hh.len < 36 or mp.len < 6 or cm.len < 4) return error.InvalidFontFile;

    if (readBe(u16, blob, h.off + 18) == 0) return error.InvalidFontFile;
    const num_glyphs: usize = readBe(u16, blob, mp.off + 4);
    const num_hmetrics: usize = readBe(u16, blob, hh.off + 34);
    if (num_glyphs == 0 or num_hmetrics == 0 or num_hmetrics > num_glyphs) return error.InvalidFontFile;
    if (hm.len < num_hmetrics * 4 + (num_glyphs - num_hmetrics) * 2) return error.InvalidFontFile;

    // Validate cmap encoding directory and every subtable stbtt_InitFont can select.
    const cmap_tables: usize = readBe(u16, blob, cm.off + 2);
    try requireBounds(4, try checkedMul(cmap_tables, 8), cm.len);
    var selected_sub: ?usize = null;
    var symbol_sub: ?usize = null;
    for (0..cmap_tables) |ci| {
        const rec_off = cm.off + 4 + ci * 8;
        const platform_id = readBe(u16, blob, rec_off);
        const encoding_id = readBe(u16, blob, rec_off + 2);
        const sub_off: usize = readBe(u32, blob, rec_off + 4);
        try requireBounds(sub_off, 4, cm.len);
        if (platform_id == 3 and (encoding_id == 1 or encoding_id == 10)) {
            selected_sub = sub_off;
        } else if (platform_id == 3 and encoding_id == 0) {
            symbol_sub = sub_off;
        } else if (platform_id == 0) {
            selected_sub = sub_off;
        }
    }
    const active_cmap_sub = selected_sub orelse symbol_sub orelse return error.InvalidFontFile;
    try validateCmapSubtable(blob, cm.off, cm.len, active_cmap_sub);

    if (tables.get(.glyf)) |gl| {
        const lc = tables.get(.loca) orelse return error.InvalidFontFile;
        const idx_fmt = readBe(i16, blob, h.off + 50);
        const entry_sz: usize = if (idx_fmt == 0) 2 else if (idx_fmt == 1) 4 else return error.InvalidFontFile;
        if (lc.len < try checkedMul(num_glyphs + 1, entry_sz)) return error.InvalidFontFile;
        // Validate monotonicity and containment of every `loca` entry inside `glyf`.
        var prev_off: usize = 0;
        for (0..num_glyphs + 1) |gi| {
            const g_off: usize = if (idx_fmt == 0) @as(usize, readBe(u16, blob, lc.off + gi * 2)) * 2 else readBe(u32, blob, lc.off + gi * 4);
            if (g_off > gl.len or (gi > 0 and g_off < prev_off)) return error.InvalidFontFile;
            prev_off = g_off;
        }
    } else if (tables.get(.cff) == null) {
        return error.InvalidFontFile;
    }

    // Validate OpenType format-0 `kern` subtable bounds if `stbtt__GetGlyphKernInfoAdvance` will read it.
    if (tables.get(.kern)) |kr| {
        if (kr.len < 4) return error.InvalidFontFile;
        if (readBe(u16, blob, kr.off + 2) >= 1) {
            if (kr.len < 10) return error.InvalidFontFile;
            if (readBe(u16, blob, kr.off + 8) == 1) {
                if (kr.len < 18) return error.InvalidFontFile;
                const n_pairs: usize = readBe(u16, blob, kr.off + 10);
                try requireBounds(18, n_pairs * 6, kr.len);
            }
        }
    }
}

const USAGE_FMT =
    \\usage: kiln-bake-atlas --out <out.bin> [--width 2048] [--max-height 2048] [--min-space-em 0.27] [--extra-codepoints <utf8>] \
    \\  (--font <path.ttf>:<sz1,sz2,...> | --font-file <path.ttf> [--sizes <sz1,sz2,...>]) \
    \\  [--sdf-sizes <sizes>] [--subset <chars>] [--subset-sizes <sizes> <chars>] [--scales <s1,s2,...>] ...
    \\  [--format auto|kla1|kla2] [--sdf-spread <px>]
    \\  [--svg-icon <name> <viewbox-w> <viewbox-h> <size-px> <stroke-width> <nonzero|evenodd> <spread-px> <path-data>] ...
    \\  [--svg-icon-file <name> <viewbox-w> <viewbox-h> <size-px> <stroke-width> <nonzero|evenodd> <spread-px> <file>] ...
    \\limits: width in 4..{d} (mult of 4), max-height in 8..{d} (mult of 8), fonts <= {d}, total faces <= 256
    \\
;

fn writeStdout(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [512]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}

fn nextArg(args: []const []const u8, i: *usize) ![]const u8 {
    if (i.* + 1 >= args.len) return error.InvalidArguments;
    i.* += 1;
    return args[i.*];
}

fn findGlyphIndexChecked(info: *const stb.stbtt_fontinfo, cp: c_int) !c_int {
    const gid = stb.stbtt_FindGlyphIndex(info, cp);
    if (gid < 0 or gid >= info.numGlyphs) return error.InvalidFontFile;
    return gid;
}

fn fitsGlyphMetrics(comptime U: type, comptime I: type, w: usize, h: usize, x: c_int, y: c_int) bool {
    return w <= std.math.maxInt(U) and h <= std.math.maxInt(U) and x >= std.math.minInt(I) and
        x <= std.math.maxInt(I) and y >= std.math.minInt(I) and y <= std.math.maxInt(I);
}

fn sdfPadding(spread: f32) c_int {
    return @as(c_int, @intFromFloat(@ceil(spread))) + 2;
}

fn parseSpread(raw: []const u8) !f32 {
    const spread = try std.fmt.parseFloat(f32, raw);
    if (!(spread >= 1 and spread <= 64)) return error.InvalidSdfSpread;
    return spread;
}

fn parseIcon(args: []const []const u8, i: *usize, file: bool) !IconInput {
    const name = try nextArg(args, i);
    const vw = try std.fmt.parseFloat(f32, try nextArg(args, i));
    const vh = try std.fmt.parseFloat(f32, try nextArg(args, i));
    const size = try std.fmt.parseInt(u16, try nextArg(args, i), 10);
    const stroke = try std.fmt.parseFloat(f32, try nextArg(args, i));
    const rule = std.meta.stringToEnum(FillRule, try nextArg(args, i)) orelse return error.InvalidSvgFillRule;
    const spread = try parseSpread(try nextArg(args, i));
    const source = try nextArg(args, i);
    if (name.len == 0 or name.len > atlas_mod.MAX_SHAPE_NAME_LEN or
        !std.unicode.utf8ValidateSlice(name) or std.mem.findScalar(u8, name, 0) != null or
        !(vw > 0 and vh > 0 and std.math.isFinite(vw) and std.math.isFinite(vh)) or
        !(stroke >= 0 and stroke <= @max(vw, vh)) or size == 0 or size > atlas_mod.MAX_ATLAS_DIM)
        return error.InvalidSvgIcon;
    return .{
        .name = name,
        .source = source,
        .file = file,
        .viewbox_w = vw,
        .viewbox_h = vh,
        .size_px = size,
        .stroke_width = stroke,
        .fill_rule = rule,
        .spread_px = spread,
    };
}

fn addExtraCodepoints(allocator: std.mem.Allocator, dest: *std.ArrayList(u32), chars: []const u8) !void {
    const view = try std.unicode.Utf8View.init(chars);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (atlas_mod.glyphIndexForCodepoint(cp) == null) try dest.append(allocator, cp);
    }
}

fn sortExtraCodepoints(codepoints: []u32) ![]const u32 {
    std.mem.sort(u32, codepoints, {}, std.sort.asc(u32));
    var count: usize = 0;
    for (codepoints) |cp| {
        if (count != 0 and codepoints[count - 1] == cp) continue;
        codepoints[count] = cp;
        count += 1;
    }
    if (count > atlas_mod.MAX_EXTRA_CODEPOINTS) return error.TooManyExtraCodepoints;
    return codepoints[0..count];
}

fn internCoverageGlyph(allocator: std.mem.Allocator, interned: *std.StringHashMap(usize), rects: *std.ArrayList(Rect), info: *const stb.stbtt_fontinfo, glyph_id: c_int, scale: f32, w: usize, h: usize) !usize {
    const key = try allocator.alloc(u8, 4 + w * h);
    std.mem.writeInt(u16, key[0..2], @intCast(w), .little);
    std.mem.writeInt(u16, key[2..4], @intCast(h), .little);
    const pixels = key[4..];
    @memset(pixels, 0);
    stb.stbtt_MakeGlyphBitmap(info, pixels.ptr, @intCast(w), @intCast(h), @intCast(w), scale, scale, glyph_id);
    const entry = try interned.getOrPut(key);
    if (!entry.found_existing) {
        entry.value_ptr.* = rects.items.len;
        try rects.append(allocator, .{ .w = @intCast(w), .h = @intCast(h), .pixels = pixels });
    } else {
        allocator.free(key);
    }
    return entry.value_ptr.*;
}

fn bakeGlyphSdf(allocator: std.mem.Allocator, info: *const stb.stbtt_fontinfo, scale: f32, cp: c_int, spread: f32, pad: c_int, w: usize, h: usize, x: c_int, y: c_int) ![]const u8 {
    // CFF contains cubic outlines, which stb_truetype's SDF routine skips.
    if (info.glyf == 0) return bakeCubicGlyphSdf(allocator, info, scale, cp, spread, w, h, x, y);
    var dims: [4]c_int = undefined;
    // stb truncates to u8. Centering at 128 yields round(127.5 + signed_distance * 255 / spread).
    const pixels = stb.stbtt_GetCodepointSDF(info, scale, cp, pad, 128, 255 / spread, &dims[0], &dims[1], &dims[2], &dims[3]) orelse
        return error.GlyphSdfFailed;
    defer stb.stbtt_FreeSDF(pixels, info.userdata);
    if (dims[0] != w or dims[1] != h or dims[2] != x or dims[3] != y) return error.GlyphSdfFailed;
    return allocator.dupe(u8, pixels[0 .. w * h]);
}

fn bakeCubicGlyphSdf(allocator: std.mem.Allocator, info: *const stb.stbtt_fontinfo, scale: f32, cp: c_int, spread: f32, w: usize, h: usize, x: c_int, y: c_int) ![]const u8 {
    var vertices: ?[*]stb.Vertex = null;
    const count = stb.stbtt_GetCodepointShape(info, cp, &vertices);
    const outline = vertices orelse return error.GlyphSdfFailed;
    defer stb.stbtt_FreeShape(info, outline);
    if (count <= 0) return error.GlyphSdfFailed;

    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    var path: SvgPath = .{ .allocator = scratch.allocator(), .fill = true };
    const delta: Point = .{ @floatFromInt(x), @floatFromInt(y) };
    for (outline[0..@intCast(count)]) |v| {
        const p = stb.Vertex.position(v.x, v.y, scale) - delta;
        switch (v.kind) {
            1 => try path.moveTo(p),
            2 => try path.lineTo(p),
            3 => try path.quadraticTo(stb.Vertex.position(v.cx, v.cy, scale) - delta, p),
            4 => try path.cubicTo(stb.Vertex.position(v.cx, v.cy, scale) - delta, stb.Vertex.position(v.cx1, v.cy1, scale) - delta, p, 0),
            else => return error.GlyphSdfFailed,
        }
    }
    try path.finish(false);
    const pieces = try bakeBoundary(path.allocator, path.edges.items, .nonzero, 0);
    const pixels = try allocator.alloc(u8, w * h);
    rasterPath(pixels, w, &path, pieces, .nonzero, 0, spread);
    return pixels;
}

pub fn main(init: std.process.Init.Minimal) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const args = try init.args.toSlice(allocator);
    var out_path: ?[]const u8 = null;
    var atlas_w: usize = atlas_mod.DEFAULT_ATLAS_W;
    var max_h: usize = atlas_mod.DEFAULT_ATLAS_W;
    var min_space_em: f32 = 0.27;
    var fonts: std.ArrayList(FontInput) = .empty;
    var extra: std.ArrayList(u32) = .empty;
    var icons: std.ArrayList(IconInput) = .empty;
    var format: BakeFormat = .auto;
    var sdf_spread: f32 = 6.0;

    var arg_i: usize = 1;
    while (arg_i < args.len) : (arg_i += 1) {
        const a = args[arg_i];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try writeStdout(io, USAGE_FMT, .{ atlas_mod.MAX_ATLAS_DIM, atlas_mod.MAX_ATLAS_DIM, atlas_mod.MAX_FONTS });
            return;
        } else if (std.mem.eql(u8, a, "--out")) {
            out_path = try nextArg(args, &arg_i);
        } else if (std.mem.eql(u8, a, "--width")) {
            atlas_w = try std.fmt.parseInt(usize, try nextArg(args, &arg_i), 10);
        } else if (std.mem.eql(u8, a, "--max-height")) {
            max_h = try std.fmt.parseInt(usize, try nextArg(args, &arg_i), 10);
        } else if (std.mem.eql(u8, a, "--min-space-em")) {
            const v = try nextArg(args, &arg_i);
            min_space_em = try std.fmt.parseFloat(f32, v);
            if (!std.math.isFinite(min_space_em) or min_space_em < 0.0 or min_space_em > 2.0) {
                std.debug.print("invalid --min-space-em: {s} (expected finite float in 0..2)\n", .{v});
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, a, "--format")) {
            format = std.meta.stringToEnum(BakeFormat, try nextArg(args, &arg_i)) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--sdf-spread")) {
            sdf_spread = try parseSpread(try nextArg(args, &arg_i));
        } else if (std.mem.eql(u8, a, "--sdf-sizes")) {
            if (fonts.items.len == 0) return error.SdfSizesWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            for (try parseSizes(allocator, try nextArg(args, &arg_i))) |px| {
                for (font.faces.items) |face| {
                    if (face.px == px) return error.DuplicateSdfSize;
                }
                try font.faces.append(allocator, .{ .px = px, .sdf = true });
            }
        } else if (std.mem.eql(u8, a, "--svg-icon") or std.mem.eql(u8, a, "--svg-icon-file")) {
            if (icons.items.len >= atlas_mod.MAX_SHAPES) return error.TooManySvgIcons;
            try icons.append(allocator, try parseIcon(args, &arg_i, std.mem.eql(u8, a, "--svg-icon-file")));
        } else if (std.mem.eql(u8, a, "--extra-codepoints")) {
            try addExtraCodepoints(allocator, &extra, try nextArg(args, &arg_i));
        } else if (std.mem.eql(u8, a, "--font")) {
            const spec = try nextArg(args, &arg_i);
            const colon = std.mem.findScalarLast(u8, spec, ':') orelse return error.InvalidFontSpec;
            try fonts.append(allocator, try parseFont(allocator, spec[0..colon], spec[colon + 1 ..]));
        } else if (std.mem.eql(u8, a, "--font-file")) {
            const fpath = try nextArg(args, &arg_i);
            const sizes = if (arg_i + 1 < args.len and std.mem.eql(u8, args[arg_i + 1], "--sizes")) blk: {
                arg_i += 1;
                break :blk try nextArg(args, &arg_i);
            } else "";
            try fonts.append(allocator, try parseFont(allocator, fpath, sizes));
        } else if (std.mem.eql(u8, a, "--subset")) {
            if (fonts.items.len == 0) return error.SubsetWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            if (font.subset != null) return error.DuplicateSubset;
            font.subset = try atlas_mod.glyphSetFromUtf8(try nextArg(args, &arg_i));
        } else if (std.mem.eql(u8, a, "--subset-sizes")) {
            if (fonts.items.len == 0) return error.SubsetWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            const sizes_str = try nextArg(args, &arg_i);
            const subset = try atlas_mod.glyphSetFromUtf8(try nextArg(args, &arg_i));
            for (try parseSizes(allocator, sizes_str)) |px| {
                var matched = false;
                for (font.faces.items) |*face| {
                    if (face.px != px) continue;
                    if (face.subset != null) return error.DuplicateSubsetSize;
                    face.subset = subset;
                    matched = true;
                }
                if (!matched) try font.faces.append(allocator, .{ .px = px, .subset = subset });
            }
        } else if (std.mem.eql(u8, a, "--scales")) {
            if (fonts.items.len == 0) return error.ScalesWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            if (font.scales != null) return error.DuplicateScales;
            font.scales = try parseScales(allocator, try nextArg(args, &arg_i));
        } else {
            std.debug.print("unknown arg: {s}\n", .{a});
            return error.InvalidArguments;
        }
    }

    if (out_path == null or
        fonts.items.len == 0 or
        fonts.items.len > atlas_mod.MAX_FONTS or
        atlas_w < 4 or atlas_w > atlas_mod.MAX_ATLAS_DIM or atlas_w % 4 != 0 or
        max_h < 8 or max_h > atlas_mod.MAX_ATLAS_DIM or max_h % 8 != 0)
    {
        std.debug.print(USAGE_FMT, .{ atlas_mod.MAX_ATLAS_DIM, atlas_mod.MAX_ATLAS_DIM, atlas_mod.MAX_FONTS });
        return error.InvalidArguments;
    }

    var needs_kla2 = icons.items.len != 0;
    const extra_codepoints = try sortExtraCodepoints(extra.items);
    const glyph_count = GLYPHS_PER_FACE + extra_codepoints.len;
    const font_count = fonts.items.len;
    const blobs = try allocator.alloc([]u8, font_count);
    const infos = try allocator.alloc(stb.stbtt_fontinfo, font_count);
    const font_min_space_units = try allocator.alloc(c_int, font_count);
    var specs: std.ArrayList(BakedSpec) = .empty;

    for (fonts.items) |*font| try expandScales(allocator, font);
    for (fonts.items, 0..) |f, fi| {
        blobs[fi] = try std.Io.Dir.cwd().readFileAlloc(io, f.path, allocator, .limited(32 * 1024 * 1024));
        try validateSfntBounds(blobs[fi]);
        if (stb.stbtt_InitFont(&infos[fi], blobs[fi].ptr, 0) == 0) return error.FontInitFailed;

        // Detect monospaced fonts (all printable ASCII 32..126 share identical raw advance)
        // so `--min-space-em` never perturbs fixed-pitch column alignment.
        var is_mono = true;
        var first_adv: c_int = -1;
        for (0..atlas_mod.ASCII_COUNT) |gi| {
            const gid = try findGlyphIndexChecked(&infos[fi], @intCast(atlas_mod.ASCII_FIRST + gi));
            var hm: [2]c_int = .{ 0, 0 };
            stb.stbtt_GetGlyphHMetrics(&infos[fi], gid, &hm[0], &hm[1]);
            if (gi == 0) first_adv = hm[0] else if (hm[0] != first_adv) {
                is_mono = false;
                break;
            }
        }
        // Read exact unitsPerEm directly from SFNT `head` table (+18, big-endian u16)
        // to avoid floating-point UPM drift across baked sizes of the same font.
        const head_off: usize = @intCast(infos[fi].head);
        const upm: u16 = if (head_off + 20 <= blobs[fi].len) readBe(u16, blobs[fi], head_off + 18) else 1000;
        font_min_space_units[fi] = if (!is_mono and min_space_em > 0.0 and upm > 0)
            @min(@as(c_int, std.math.maxInt(i16)), @as(c_int, @intFromFloat(@round(min_space_em * @as(f32, @floatFromInt(upm))))))
        else
            0;

        if (f.faces.items.len == 0) return error.InvalidFontSpec;
        for (f.faces.items) |face| {
            if (specs.items.len >= 256) return error.InvalidArguments;
            needs_kla2 = needs_kla2 or face.sdf;
            try specs.append(allocator, .{ .font_id = @intCast(fi), .px = face.px, .glyphs = face.subset orelse f.subset orelse atlas_mod.GlyphSet.full, .sdf = face.sdf });
        }
    }

    if (format == .kla1 and needs_kla2) return error.Kla2FeaturesRequireKla2;

    // Kerning tables
    const kern = try allocator.alloc([KERN_N * KERN_N]i16, font_count);
    for (0..font_count) |fi| {
        var ids: [KERN_N]c_int = undefined;
        for (0..KERN_N) |a| ids[a] = try findGlyphIndexChecked(&infos[fi], @intCast(atlas_mod.ASCII_FIRST + a));
        for (0..KERN_N) |a| {
            for (0..KERN_N) |b| {
                const k: c_int = if (a == 0 or b == 0 or ids[a] == 0 or ids[b] == 0)
                    0
                else
                    stb.stbtt_GetGlyphKernAdvance(&infos[fi], ids[a], ids[b]);
                kern[fi][a * KERN_N + b] = @intCast(std.math.clamp(k, -32768, 32767));
            }
        }
    }

    const faces = try allocator.alloc(atlas_mod.BakedFace, specs.items.len);
    const glyph_rect = try allocator.alloc(?usize, glyph_count * faces.len);
    @memset(glyph_rect, null);
    const extra_metrics = try allocator.alloc(atlas_mod.GlyphMetric, extra_codepoints.len * faces.len);
    var rects: std.ArrayList(Rect) = .empty;
    var interned = std.StringHashMap(usize).init(allocator);
    var missing_glyphs: usize = 0;

    for (specs.items, 0..) |spec, face_idx| {
        const refs = glyph_rect[face_idx * glyph_count ..][0..glyph_count];
        const metrics = extra_metrics[face_idx * extra_codepoints.len ..][0..extra_codepoints.len];
        const face = &faces[face_idx];
        const info = &infos[spec.font_id];
        const scale = stb.stbtt_ScaleForMappingEmToPixels(info, spec.px);
        var vm: [3]c_int = .{ 0, 0, 0 };
        stb.stbtt_GetFontVMetrics(info, &vm[0], &vm[1], &vm[2]);
        face.* = .{
            .font_id = spec.font_id,
            .px = spec.px,
            .unit_scale = scale,
            .ascent = @as(f32, @floatFromInt(vm[0])) * scale,
            .descent = @as(f32, @floatFromInt(vm[1])) * scale,
            .line_gap = @as(f32, @floatFromInt(vm[2])) * scale,
            .sdf_spread_px = if (spec.sdf) sdf_spread else 0,
            .extra_codepoints = extra_codepoints,
            .extra_glyphs = metrics,
        };
        var sdf_refs: std.AutoHashMapUnmanaged(c_int, usize) = .empty;
        for (0..glyph_count) |gi| {
            const base = gi < GLYPHS_PER_FACE;
            if (base and !spec.glyphs.isSet(gi)) continue;
            const cp = if (base) atlas_mod.codepointForIndex(gi) else @as(u21, @intCast(extra_codepoints[gi - GLYPHS_PER_FACE]));
            const metric = if (base) &face.glyphs[gi] else &metrics[gi - GLYPHS_PER_FACE];
            var raster_cp: c_int = @intCast(cp);
            var glyph_id = try findGlyphIndexChecked(info, raster_cp);
            if (glyph_id == 0) {
                if (gi == atlas_mod.FALLBACK_INDEX and spec.glyphs.count() < GLYPHS_PER_FACE) return error.MissingSubsetFallback;
                if (cp == 0xAD) {
                    // Missing soft hyphen: emit an invisible zero-advance glyph instead of '?'.
                    metric.* = .{};
                    continue;
                }
                if (cp != 0xA0) missing_glyphs += 1;
                raster_cp = if (cp == 0xA0) ' ' else '?';
                glyph_id = try findGlyphIndexChecked(info, raster_cp);
            }
            var hm: [2]c_int = .{ 0, 0 };
            stb.stbtt_GetGlyphHMetrics(info, glyph_id, &hm[0], &hm[1]);
            if ((cp == ' ' or cp == 0xA0) and hm[0] < font_min_space_units[spec.font_id]) hm[0] = font_min_space_units[spec.font_id];
            var box: [4]c_int = .{ 0, 0, 0, 0 };
            stb.stbtt_GetGlyphBitmapBox(info, glyph_id, scale, scale, &box[0], &box[1], &box[2], &box[3]);
            const bw = @max(0, box[2] - box[0]);
            const bh = @max(0, box[3] - box[1]);
            const pad = if (spec.sdf and bw > 0 and bh > 0) sdfPadding(sdf_spread) else 0;
            const gw: usize = @intCast(bw + 2 * pad);
            const gh: usize = @intCast(bh + 2 * pad);
            const xoff = box[0] - pad;
            const yoff = box[1] - pad;
            if (!fitsGlyphMetrics(u16, i16, gw, gh, xoff, yoff)) return error.AtlasMetricOutOfRange;
            if (!fitsGlyphMetrics(u8, i8, gw, gh, xoff, yoff)) {
                if (format == .kla1) {
                    std.debug.print("glyph exceeds KLA1 metric limits in {s} @ {d}px (U+{X:0>4})\n", .{ fonts.items[spec.font_id].path, spec.px, cp });
                    return error.AtlasMetricOutOfRange;
                }
                needs_kla2 = true;
            }
            metric.* = .{
                .xoff = @floatFromInt(xoff),
                .yoff = @floatFromInt(yoff),
                .w = @floatFromInt(gw),
                .h = @floatFromInt(gh),
                .xadvance = @as(f32, @floatFromInt(hm[0])) * scale,
            };
            if (gw == 0 or gh == 0) continue;
            if (gw + 1 >= atlas_w or gh + 1 >= max_h) return error.AtlasOverflow;
            if (spec.sdf) {
                const ref = try sdf_refs.getOrPut(allocator, glyph_id);
                if (!ref.found_existing) {
                    const pixels = try bakeGlyphSdf(allocator, info, scale, raster_cp, sdf_spread, pad, gw, gh, xoff, yoff);
                    ref.value_ptr.* = rects.items.len;
                    try rects.append(allocator, .{ .w = @intCast(gw), .h = @intCast(gh), .pixels = pixels, .sdf = true });
                }
                refs[gi] = ref.value_ptr.*;
            } else {
                refs[gi] = try internCoverageGlyph(allocator, &interned, &rects, info, glyph_id, scale, gw, gh);
            }
        }
        // Alias after rasterization: even slots before '?' share its exact metrics and packed rect.
        // An excluded soft hyphen keeps its default invisible, zero-advance record.
        for (0..GLYPHS_PER_FACE) |gi| {
            if (spec.glyphs.isSet(gi) or atlas_mod.codepointForIndex(gi) == 0xAD) continue;
            face.glyphs[gi] = face.glyphs[atlas_mod.FALLBACK_INDEX];
            refs[gi] = refs[atlas_mod.FALLBACK_INDEX];
        }
    }

    const atlas_format: atlas_mod.AtlasFormat = if (format == .kla2 or needs_kla2) .kla2 else .kla1;
    std.mem.sort(IconInput, icons.items, {}, IconInput.lessThan);
    const shape_rect_start = rects.items.len;
    for (icons.items, 0..) |icon, i| {
        if (i != 0 and std.mem.eql(u8, icons.items[i - 1].name, icon.name)) return error.DuplicateSvgIcon;
        try rects.append(allocator, try bakeIcon(allocator, io, icon, atlas_w, max_h));
    }

    // Sub-rectangle glyph deduplication (transparent-ring preserved).
    const Span = struct { rect: usize, x: u16, y: u16, next: ?usize };
    var spans: std.ArrayList(Span) = .empty;
    var heads = std.AutoHashMap(u64, usize).init(allocator);
    for (rects.items, 0..) |r, i| {
        if (r.sdf) continue;
        for (0..r.h) |y| {
            const row = r.pixels[y * r.w ..][0..r.w];
            var x: usize = 0;
            while (std.mem.findNonePos(u8, row, x, &.{0})) |start| {
                x = std.mem.findScalarPos(u8, row, start, 0) orelse row.len;
                const hash = std.hash.Wyhash.hash(0, row[start..x]);
                const head = try heads.getOrPut(hash);
                try spans.append(allocator, .{ .rect = i, .x = @intCast(start), .y = @intCast(y), .next = if (head.found_existing) head.value_ptr.* else null });
                head.value_ptr.* = spans.items.len - 1;
            }
        }
    }
    for (rects.items) |*r| {
        if (r.sdf) continue;
        const first = std.mem.findNone(u8, r.pixels, &.{0}) orelse continue;
        const sx = first % r.w;
        const sy = first / r.w;
        const row = r.pixels[sy * r.w ..][0..r.w];
        const end = std.mem.findScalarPos(u8, row, sx, 0) orelse row.len;
        var next = heads.get(std.hash.Wyhash.hash(0, row[sx..end]));
        candidates: while (next) |index| {
            const span = spans.items[index];
            next = span.next;
            const parent = &rects.items[span.rect];
            if (parent.h < r.h or parent.w < r.w or (parent.h == r.h and parent.w == r.w) or span.x < sx or span.y < sy) continue;
            const dx: usize = span.x - sx;
            const dy: usize = span.y - sy;
            const right = dx + r.w;
            const bottom = dy + r.h;
            if (right > parent.w or bottom > parent.h) continue;
            for (dy -| 1..@min(parent.h, bottom + 1)) |y| {
                const p = parent.pixels[y * parent.w ..][0..parent.w];
                if (y < dy or y >= bottom) {
                    if (std.mem.findNone(u8, p[dx -| 1..@min(parent.w, right + 1)], &.{0}) != null) continue :candidates;
                } else {
                    if ((dx != 0 and p[dx - 1] != 0) or (right != parent.w and p[right] != 0)) continue :candidates;
                    if (!std.mem.eql(u8, p[dx..right], r.pixels[(y - dy) * r.w ..][0..r.w])) continue :candidates;
                }
            }
            r.parent = .{ .index = span.rect, .dx = @intCast(dx), .dy = @intCast(dy) };
            break;
        }
    }

    // Bottom-left skyline with a zero gutter. SDF footprints reserve whole EAC blocks
    // so a coverage rect can never enter a partially occupied SDF block.
    const order = try allocator.alloc(usize, rects.items.len);
    for (order, 0..) |*index, i| index.* = i;
    std.sort.heap(usize, order, rects.items, struct {
        fn lt(all: []const Rect, lhs: usize, rhs: usize) bool {
            const a = all[lhs];
            const b = all[rhs];
            if (a.h != b.h) return a.h > b.h;
            if (a.w != b.w) return a.w > b.w;
            return lhs < rhs;
        }
    }.lt);

    const skyline = try allocator.alloc(u16, atlas_w);
    @memset(skyline, 1);
    var used_rows: usize = 0;
    for (order) |i| {
        const r = &rects.items[i];
        if (r.parent) |ref| {
            const parent = rects.items[ref.index];
            r.x = parent.x + ref.dx;
            r.y = parent.y + ref.dy;
            continue;
        }
        const alignment: u16 = if (r.sdf) 4 else 1;
        const span = std.mem.alignForward(usize, @as(usize, r.w) + 1, alignment);
        var best_y: u16 = @intCast(max_h);
        var best_x: usize = 0;
        var x: usize = alignment;
        while (x + span <= atlas_w) : (x += alignment) {
            if (!r.sdf and x != 1 and skyline[x] >= skyline[x - 1]) continue;
            var y = skyline[x];
            for (skyline[x + 1 .. x + span]) |height| {
                y = @max(y, height);
                if (y >= best_y) break;
            }
            y = std.mem.alignForward(u16, y, alignment);
            if (y < best_y) {
                best_y = y;
                best_x = x;
                if (y == alignment) break;
            }
        }
        const next_row = std.mem.alignForward(usize, @as(usize, best_y) + r.h + 1, alignment);
        if (next_row > max_h) return error.AtlasOverflow;
        r.x = @intCast(best_x);
        r.y = best_y;
        @memset(skyline[best_x..][0..span], @intCast(next_row));
        used_rows = @max(used_rows, @as(usize, best_y) + r.h);
    }

    const atlas_height = std.mem.alignForward(usize, used_rows + 1, 8);
    if (atlas_height > max_h or atlas_height > atlas_mod.MAX_ATLAS_DIM) return error.AtlasOverflow;
    const bitmap = try allocator.alloc(u8, atlas_w * atlas_height);
    @memset(bitmap, 0);
    for (rects.items) |r| {
        if (r.parent != null) continue;
        for (0..r.h) |y| {
            const dst = (@as(usize, r.y) + y) * atlas_w + r.x;
            @memcpy(bitmap[dst..][0..r.w], r.pixels[y * r.w ..][0..r.w]);
        }
    }

    const aw: f32 = @floatFromInt(atlas_w);
    const ah: f32 = @floatFromInt(atlas_height);
    for (faces, 0..) |*face, i| {
        const refs = glyph_rect[i * glyph_count ..][0..glyph_count];
        const metrics = extra_metrics[i * extra_codepoints.len ..][0..extra_codepoints.len];
        for (refs, 0..) |ref, gi| {
            const r = rects.items[ref orelse continue];
            const g = if (gi < GLYPHS_PER_FACE) &face.glyphs[gi] else &metrics[gi - GLYPHS_PER_FACE];
            g.u0 = @as(f32, @floatFromInt(r.x)) / aw;
            g.v0 = @as(f32, @floatFromInt(r.y)) / ah;
            g.u1 = @as(f32, @floatFromInt(@as(usize, r.x) + r.w)) / aw;
            g.v1 = @as(f32, @floatFromInt(@as(usize, r.y) + r.h)) / ah;
        }
    }

    const shapes = try allocator.alloc(atlas_mod.BakedShape, icons.items.len);
    var names: std.ArrayList(u8) = .empty;
    for (icons.items, shapes, rects.items[shape_rect_start..]) |icon, *shape, r| {
        shape.* = .{
            .name_hash = icon.hash(),
            .name_offset = @intCast(names.items.len),
            .name_len = @intCast(icon.name.len),
            .u0 = @as(f32, @floatFromInt(r.x)) / aw,
            .v0 = @as(f32, @floatFromInt(r.y)) / ah,
            .u1 = @as(f32, @floatFromInt(@as(usize, r.x) + r.w)) / aw,
            .v1 = @as(f32, @floatFromInt(@as(usize, r.y) + r.h)) / ah,
            .w = @floatFromInt(r.w),
            .h = @floatFromInt(r.h),
            .viewbox_w = icon.viewbox_w,
            .viewbox_h = icon.viewbox_h,
            .sdf_spread_px = icon.spread_px,
        };
        try names.appendSlice(allocator, icon.name);
    }

    const eac = try eac_r11.encodeImage(allocator, bitmap, atlas_w, atlas_height);
    const decoded_r8 = try allocator.alloc(u8, bitmap.len);
    try eac_r11.decodeImage(eac, decoded_r8, atlas_w, atlas_height);
    const stats = eac_r11.measureQuality(bitmap, decoded_r8);
    if (stats.zero_leaks != 0) return error.AtlasEacZeroLeak;
    if (stats.rmse > 3.5) return error.AtlasEacQualityExceeded;
    const compressed = try eac_r11.compressStream(allocator, eac);

    var blob: std.Io.Writer.Allocating = .init(allocator);
    defer blob.deinit();
    try atlas_mod.writeAtlasPrefixWithShapes(allocator, &blob.writer, .{
        .format = atlas_format,
        .atlas_w = @intCast(atlas_w),
        .atlas_h = @intCast(atlas_height),
        .used_rows = @intCast(used_rows),
        .font_count = @intCast(font_count),
        .face_count = @intCast(faces.len),
        .overflow_glyphs = 0,
        .missing_glyphs = @intCast(missing_glyphs),
        .compressed_bitmap_len = @intCast(compressed.len),
    }, faces, kern, shapes, names.items);
    try blob.writer.writeAll(compressed);

    // Self-verify round-trip through runtime decoder before writing to disk.
    const parsed = try atlas_mod.parseAtlasBlob(blob.written());
    const check_eac = try atlas_mod.inflateAtlasEac(allocator, parsed);
    if (!std.mem.eql(u8, check_eac, eac)) return error.AtlasRoundTripMismatch;
    const check_faces = try allocator.alloc(atlas_mod.BakedFace, faces.len);
    const check_kern = try allocator.alloc([KERN_N * KERN_N]i16, font_count);
    const check_codepoints = try allocator.alloc(u32, extra_codepoints.len);
    const check_metrics = try allocator.alloc(atlas_mod.GlyphMetric, extra_metrics.len);
    const check_shapes = try allocator.alloc(atlas_mod.BakedShape, shapes.len);
    const check_names = try allocator.alloc(u8, names.items.len);
    try atlas_mod.decodeAtlasMetadataWithShapes(allocator, parsed, check_faces, check_kern, check_codepoints, check_metrics, .{
        .shapes = check_shapes,
        .names = check_names,
    });
    if (!std.mem.eql(u32, check_codepoints, extra_codepoints) or !std.mem.eql(u8, check_names, names.items))
        return error.AtlasRoundTripMismatch;
    for (shapes, check_shapes) |expected, actual| {
        if (!std.meta.eql(expected, actual)) return error.AtlasRoundTripMismatch;
    }

    var out_file = if (std.Io.Dir.path.isAbsolute(out_path.?))
        try std.Io.Dir.createFileAbsolute(io, out_path.?, .{})
    else
        try std.Io.Dir.cwd().createFile(io, out_path.?, .{});
    defer out_file.close(io);
    try out_file.writeStreamingAll(io, blob.written());

    try writeStdout(io, "[kiln-bake-atlas] {s} {d}x{d} ({d} fonts, {d} faces, {d} KiB EAC -> {d} KiB LZ4, rmse={d:.3}/255, zero_leaks={d})\n", .{ if (atlas_format == .kla2) "KLA2" else "KLA1", atlas_w, atlas_height, font_count, faces.len, eac.len / 1024, compressed.len / 1024, stats.rmse, stats.zero_leaks });
}

// SVG geometry is flattened in output texels, so tolerance is independent of viewbox scale.
const Point = @Vector(2, f64);
const flatten_tolerance = 0.125;
const max_path_edges = 4096;
const tau = 2.0 * std.math.pi;
const geom_epsilon = 1e-8;

fn dot(a: Point, b: Point) f64 {
    return @reduce(.Add, a * b);
}

fn cross(a: Point, b: Point) f64 {
    return a[0] * b[1] - a[1] * b[0];
}

fn equalPoint(a: Point, b: Point) bool {
    return @reduce(.And, a == b);
}

fn perp(a: Point) Point {
    return .{ -a[1], a[0] };
}

const Edge = struct {
    a: Point,
    b: Point,

    fn at(e: Edge, t: f64) Point {
        return e.a + (e.b - e.a) * @as(Point, @splat(t));
    }

    fn project(e: Edge, p: Point) f64 {
        const d = e.b - e.a;
        const n = dot(d, d);
        return if (n == 0) 0 else dot(p - e.a, d) / n;
    }

    fn distanceSquared(e: Edge, p: Point) f64 {
        const delta = p - e.at(std.math.clamp(e.project(p), 0, 1));
        return dot(delta, delta);
    }
};

const SvgPath = struct {
    allocator: std.mem.Allocator,
    edges: std.ArrayList(Edge) = .empty,
    fill: bool,
    current: Point = @splat(0),
    start: Point = @splat(0),
    control: Point = @splat(0),
    open: bool = false,
    has_edges: bool = false,

    fn lineTo(path: *SvgPath, p: Point) !void {
        if (!path.open) {
            path.open = true;
            path.start = path.current;
        }
        if (path.edges.items.len == max_path_edges) return error.SvgPathTooComplex;
        if (!equalPoint(path.current, p) or !path.fill) {
            try path.edges.append(path.allocator, .{ .a = path.current, .b = p });
            path.has_edges = true;
        }
        path.current = p;
    }

    fn finish(path: *SvgPath, close: bool) !void {
        if (!path.open) return;
        if ((close or path.fill) and path.has_edges and !equalPoint(path.current, path.start))
            try path.lineTo(path.start);
        path.current = path.start;
        path.open = false;
        path.has_edges = false;
    }

    fn moveTo(path: *SvgPath, p: Point) !void {
        try path.finish(false);
        path.current = p;
        path.start = p;
        path.open = true;
    }

    fn cubicTo(path: *SvgPath, p1: Point, p2: Point, p3: Point, depth: u8) !void {
        const p0 = path.current;
        const chord: Edge = .{ .a = p0, .b = p3 };
        const error_squared = @max(chord.distanceSquared(p1), chord.distanceSquared(p2));
        if (error_squared <= flatten_tolerance * flatten_tolerance) return path.lineTo(p3);
        if (depth == 16) return error.SvgPathTooComplex;
        const half: Point = @splat(0.5);
        const a = (p0 + p1) * half;
        const b = (p1 + p2) * half;
        const c = (p2 + p3) * half;
        const d = (a + b) * half;
        const e = (b + c) * half;
        const mid = (d + e) * half;
        try path.cubicTo(a, d, mid, depth + 1);
        try path.cubicTo(e, c, p3, depth + 1);
    }

    fn quadraticTo(path: *SvgPath, p1: Point, p2: Point) !void {
        const two_thirds: Point = @splat(2.0 / 3.0);
        try path.cubicTo(path.current + (p1 - path.current) * two_thirds, p2 + (p1 - p2) * two_thirds, p2, 0);
    }

    fn arcTo(path: *SvgPath, end: Point, radii: Point, rotation_degrees: f64, large: bool, sweep: bool) !void {
        if (equalPoint(path.current, end)) return;
        if (radii[0] == 0 or radii[1] == 0) return path.lineTo(end);

        // SVG endpoint-to-center conversion, with radii enlarged when the chord needs it.
        const rotation = @mod(rotation_degrees, 360.0) * std.math.pi / 180.0;
        const c = @cos(rotation);
        const s = @sin(rotation);
        const half: Point = @splat(0.5);
        const delta = (path.current - end) * half;
        const local: Point = .{ c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1] };
        const unscaled = local / radii;
        const radii_scale = @max(1, @sqrt(dot(unscaled, unscaled)));
        const axes = radii * @as(Point, @splat(radii_scale));
        if (!@reduce(.And, axes <= @as(Point, @splat(1e7)))) return error.InvalidSvgPath;
        const unit = local / axes;
        const unit_sq = dot(unit, unit);
        if (unit_sq == 0) return path.lineTo(end);
        const factor = @sqrt(@max(0.0, 1.0 - unit_sq) / unit_sq) * @as(f64, if (large == sweep) -1 else 1);
        const center_unit = -perp(unit) * @as(Point, @splat(factor));
        const center_local = center_unit * axes;
        const mid = (path.current + end) * half;
        const center = mid + Point{ c * center_local[0] - s * center_local[1], s * center_local[0] + c * center_local[1] };
        const u = unit - center_unit;
        const v = -unit - center_unit;
        const start = std.math.atan2(u[1], u[0]);
        var angle = std.math.atan2(cross(u, v), dot(u, v));
        if (sweep and angle < 0) angle += tau;
        if (!sweep and angle > 0) angle -= tau;

        // A circle at the larger radius bounds the sagitta of the rotated ellipse.
        const tolerance_cos = @max(0.0, 1.0 - flatten_tolerance / @max(axes[0], axes[1]));
        const step = @min(std.math.pi / 2.0, 2 * std.math.acos(tolerance_cos));
        const steps = @max(1, @ceil(@abs(angle) / step));
        if (steps > max_path_edges) return error.SvgPathTooComplex;
        const n: usize = @intFromFloat(steps);
        for (1..n) |i| {
            const a = start + angle * @as(f64, @floatFromInt(i)) / steps;
            const p: Point = .{ axes[0] * @cos(a), axes[1] * @sin(a) };
            try path.lineTo(center + Point{ c * p[0] - s * p[1], s * p[0] + c * p[1] });
        }
        try path.lineTo(end);
    }
};

const PathReader = struct {
    input: []const u8,
    scale: f64,
    at: usize = 0,

    fn peek(r: *PathReader) ?u8 {
        while (r.at < r.input.len) : (r.at += 1) {
            const c = r.input[r.at];
            if (!std.ascii.isWhitespace(c) and c != ',') return c;
        }
        return null;
    }

    fn digits(r: *PathReader) void {
        while (r.at < r.input.len and std.ascii.isDigit(r.input[r.at])) r.at += 1;
    }

    fn sign(r: *PathReader) void {
        if (r.at < r.input.len and (r.input[r.at] == '+' or r.input[r.at] == '-')) r.at += 1;
    }

    fn number(r: *PathReader) !f64 {
        _ = r.peek() orelse return error.InvalidSvgPath;
        const start = r.at;
        r.sign();
        r.digits();
        if (r.at < r.input.len and r.input[r.at] == '.') {
            r.at += 1;
            r.digits();
        }
        if (r.at < r.input.len and (r.input[r.at] == 'e' or r.input[r.at] == 'E')) {
            r.at += 1;
            r.sign();
            r.digits();
        }
        if (r.at == start) return error.InvalidSvgPath;
        const val = std.fmt.parseFloat(f64, r.input[start..r.at]) catch return error.InvalidSvgPath;
        if (!std.math.isFinite(val)) return error.InvalidSvgPath;
        return val;
    }

    fn flag(r: *PathReader) !bool {
        const ch = r.peek() orelse return error.InvalidSvgPath;
        if (ch != '0' and ch != '1') return error.InvalidSvgPath;
        r.at += 1;
        return ch == '1';
    }

    fn coordinate(r: *PathReader, base: f64) !f64 {
        const x = try r.number() * r.scale + base;
        if (!(@abs(x) <= 1e7)) return error.InvalidSvgPath;
        return x;
    }

    fn point(r: *PathReader, base: Point) !Point {
        return .{ try r.coordinate(base[0]), try r.coordinate(base[1]) };
    }

    fn parse(r: *PathReader, path: *SvgPath) !void {
        path.current = @splat(0);
        var command: u8 = 0;
        var previous: u8 = 0;
        while (r.peek()) |ch| {
            if (std.ascii.isAlphabetic(ch)) {
                command = ch;
                r.at += 1;
            }
            const lower = std.ascii.toLower(command);
            if (previous == 0 and lower != 'm') return error.InvalidSvgPath;
            const base: Point = if (std.ascii.isLower(command)) path.current else @splat(0);
            try r.execute(path, lower, previous, base);
            previous = lower;
            if (lower == 'm') command = if (command == 'm') 'l' else 'L';
            if (lower == 'z') command = 0;
        }
        if (previous == 0) return error.InvalidSvgPath;
        try path.finish(false);
    }

    fn execute(r: *PathReader, path: *SvgPath, command: u8, previous: u8, base: Point) !void {
        switch (command) {
            'm' => try path.moveTo(try r.point(base)),
            'l' => try path.lineTo(try r.point(base)),
            'h' => try path.lineTo(.{ try r.coordinate(base[0]), path.current[1] }),
            'v' => try path.lineTo(.{ path.current[0], try r.coordinate(base[1]) }),
            'z' => try path.finish(true),
            'c', 's' => {
                const p1 = if (command == 'c') try r.point(base) else if (previous == 'c' or previous == 's')
                    path.current + (path.current - path.control)
                else
                    path.current;
                const p2 = try r.point(base);
                try path.cubicTo(p1, p2, try r.point(base), 0);
                path.control = p2;
            },
            'q', 't' => {
                const p1 = if (command == 'q') try r.point(base) else if (previous == 'q' or previous == 't')
                    path.current + (path.current - path.control)
                else
                    path.current;
                try path.quadraticTo(p1, try r.point(base));
                path.control = p1;
            },
            'a' => {
                const radii = @abs(try r.point(@splat(0)));
                const rotation = try r.number();
                const large = try r.flag();
                const sweep = try r.flag();
                try path.arcTo(try r.point(base), radii, rotation, large, sweep);
            },
            else => return error.InvalidSvgPath,
        }
    }
};

/// Extracts quoted d attributes from path elements. The build entry owns viewbox,
/// stroke and fill settings. Geometry is consumed in viewbox coordinates.
fn readSvgFilePaths(bytes: []const u8, scale: f64, path: *SvgPath) !void {
    var rest = std.mem.trim(u8, bytes, " \t\r\n");
    if (!std.mem.startsWith(u8, rest, "<")) {
        var reader: PathReader = .{ .input = rest, .scale = scale };
        return reader.parse(path);
    }
    while (std.mem.findScalar(u8, rest, '<')) |tag| {
        rest = rest[tag + 1 ..];
        if (std.mem.startsWith(u8, rest, "!--")) {
            const end = std.mem.find(u8, rest, "-->") orelse return error.InvalidSvgFile;
            rest = rest[end + 3 ..];
            continue;
        }
        var end: usize = 0;
        while (end < rest.len and rest[end] != '>') : (end += 1) {
            const ch = rest[end];
            if (ch == '"' or ch == '\'') end = std.mem.findScalarPos(u8, rest, end + 1, ch) orelse return error.InvalidSvgFile;
        }
        if (end == rest.len) return error.InvalidSvgFile;
        const element = rest[0..end];
        rest = rest[end + 1 ..];
        if (element.len <= 4 or !std.mem.startsWith(u8, element, "path") or !std.ascii.isWhitespace(element[4])) continue;
        const d = try svgPathAttribute(element[4..]);
        var reader: PathReader = .{ .input = d, .scale = scale };
        try reader.parse(path);
    }
}

fn svgPathAttribute(attrs: []const u8) ![]const u8 {
    var rest = attrs;
    var d: ?[]const u8 = null;
    while (true) {
        rest = std.mem.trimStart(u8, rest, " \t\r\n");
        if (rest.len == 0 or std.mem.eql(u8, rest, "/")) break;
        const eq = std.mem.findScalar(u8, rest, '=') orelse return error.InvalidSvgFile;
        const name = std.mem.trimEnd(u8, rest[0..eq], " \t\r\n");
        rest = std.mem.trimStart(u8, rest[eq + 1 ..], " \t\r\n");
        if (rest.len == 0 or (rest[0] != '"' and rest[0] != '\'')) return error.InvalidSvgFile;
        const end = std.mem.findScalarPos(u8, rest, 1, rest[0]) orelse return error.InvalidSvgFile;
        if (std.mem.eql(u8, name, "transform")) return error.UnsupportedSvgTransform;
        if (std.mem.eql(u8, name, "d")) d = rest[1..end];
        rest = rest[end + 1 ..];
    }
    return d orelse error.InvalidSvgFile;
}

// A round stroke is the union of segment capsules. Its exact boundary consists
// of exposed offset segments and endpoint circle arcs. Fill edges can also be
// internal (e.g., two nested contours with the same winding under nonzero fill).
// Split candidate curves at intersections and keep only the boundary pieces.
const Circle = struct { center: Point, radius: f64 };

const Boundary = union(enum) {
    line: Edge,
    circle: Circle,

    fn at(curve: Boundary, t: f64) Point {
        return switch (curve) {
            .line => |e| e.at(t),
            .circle => |c| c.center + Point{ @cos(t * tau), @sin(t * tau) } * @as(Point, @splat(c.radius)),
        };
    }

    fn project(curve: Boundary, p: Point) f64 {
        return switch (curve) {
            .line => |e| e.project(p),
            .circle => |c| @mod(std.math.atan2(p[1] - c.center[1], p[0] - c.center[0]), tau) / tau,
        };
    }
};

const BoundaryPiece = struct {
    curve: Boundary,
    from: f64,
    to: f64,
    a: Point,
    b: Point,

    fn distanceSquared(piece: BoundaryPiece, p: Point) f64 {
        switch (piece.curve) {
            .line => return (Edge{ .a = piece.a, .b = piece.b }).distanceSquared(p),
            .circle => |c| {
                const t = piece.curve.project(p);
                if (t >= piece.from and t <= piece.to) {
                    const d = p - c.center;
                    const offset = @sqrt(dot(d, d)) - c.radius;
                    return offset * offset;
                }
                const da = p - piece.a;
                const db = p - piece.b;
                return @min(dot(da, da), dot(db, db));
            },
        }
    }
};

const Intersections = [2]?Point;

fn intersectLines(a: Edge, b: Edge) Intersections {
    const ad = a.b - a.a;
    const bd = b.b - b.a;
    const d = b.a - a.a;
    const determinant = cross(ad, bd);
    if (@abs(determinant) <= geom_epsilon * @sqrt(dot(ad, ad) * dot(bd, bd))) {
        if (@abs(cross(ad, d)) > geom_epsilon * @sqrt(dot(ad, ad))) return .{ null, null };
        return .{ b.a, b.b };
    }
    const u = cross(d, ad) / determinant;
    if (u < -geom_epsilon or u > 1 + geom_epsilon) return .{ null, null };
    return .{ a.at(cross(d, bd) / determinant), null };
}

fn intersectLineCircle(e: Edge, c: Circle) Intersections {
    const d = e.b - e.a;
    const n = dot(d, d);
    if (n == 0) return .{ null, null };
    const mid = e.project(c.center);
    const v = e.at(mid) - c.center;
    const offset_sq = @max(0.0, dot(v, v));
    if (offset_sq > c.radius * c.radius + geom_epsilon) return .{ null, null };
    const dt = @sqrt(@max(0.0, c.radius * c.radius - offset_sq) / n);
    var points: Intersections = @splat(null);
    for ([_]f64{ mid - dt, mid + dt }, &points) |t, *p| {
        if (t >= -geom_epsilon and t <= 1 + geom_epsilon) p.* = e.at(t);
    }
    return points;
}

fn intersectCircles(a: Circle, b: Circle) Intersections {
    // All stroke circles for one path have the same radius.
    const d = b.center - a.center;
    const n = dot(d, d);
    if (n == 0 or n > 4 * a.radius * a.radius) return .{ null, null };
    const mid = (a.center + b.center) * @as(Point, @splat(0.5));
    const side = perp(d) * @as(Point, @splat(@sqrt(@max(0, a.radius * a.radius / n - 0.25))));
    return .{ mid + side, mid - side };
}

fn intersect(a: Boundary, b: Boundary) Intersections {
    return switch (a) {
        .line => |e| switch (b) {
            .line => |other| intersectLines(e, other),
            .circle => |c| intersectLineCircle(e, c),
        },
        .circle => |c| switch (b) {
            .line => |e| intersectLineCircle(e, c),
            .circle => |other| intersectCircles(c, other),
        },
    };
}

fn candidateBoundary(allocator: std.mem.Allocator, edges: []const Edge, radius: f64) ![]const Boundary {
    var curves: std.ArrayList(Boundary) = .empty;
    for (edges, 0..) |edge, i| {
        if (radius == 0) {
            try curves.append(allocator, .{ .line = edge });
            continue;
        }
        const delta = edge.b - edge.a;
        const len = @sqrt(dot(delta, delta));
        if (len > 0) {
            const offset = perp(delta) * @as(Point, @splat(radius / len));
            try curves.appendSlice(allocator, &.{
                .{ .line = .{ .a = edge.a + offset, .b = edge.b + offset } },
                .{ .line = .{ .a = edge.a - offset, .b = edge.b - offset } },
            });
        }
        try curves.append(allocator, .{ .circle = .{ .center = edge.a, .radius = radius } });
        // Contiguous edges share a round join.
        if (len > 0 and (i + 1 == edges.len or !equalPoint(edge.b, edges[i + 1].a)))
            try curves.append(allocator, .{ .circle = .{ .center = edge.b, .radius = radius } });
    }
    return curves.items;
}

fn inFill(edges: []const Edge, p: Point, rule: FillRule) bool {
    var winding: i32 = 0;
    for (edges) |e| {
        const d = cross(e.b - e.a, p - e.a);
        if (e.a[1] <= p[1] and p[1] < e.b[1] and d > 0) winding += 1;
        if (e.b[1] <= p[1] and p[1] < e.a[1] and d < 0) winding -= 1;
    }
    return if (rule == .nonzero) winding != 0 else @mod(winding, 2) != 0;
}

fn inStroke(edges: []const Edge, p: Point, radius_squared: f64) bool {
    for (edges) |edge| {
        if (edge.distanceSquared(p) < radius_squared) return true;
    }
    return false;
}

fn exposed(curve: Boundary, edges: []const Edge, t: f64, rule: FillRule, radius: f64) bool {
    const p = curve.at(t);
    if (radius > 0) {
        const interior = radius * (1.0 - geom_epsilon);
        return !inStroke(edges, p, interior * interior);
    }
    const d = curve.line.b - curve.line.a;
    const n = perp(d) * @as(Point, @splat(geom_epsilon / @sqrt(dot(d, d))));
    return inFill(edges, p + n, rule) != inFill(edges, p - n, rule);
}

fn bakeBoundary(allocator: std.mem.Allocator, edges: []const Edge, rule: FillRule, radius: f64) ![]const BoundaryPiece {
    const curves = try candidateBoundary(allocator, edges, radius);
    var pieces: std.ArrayList(BoundaryPiece) = .empty;
    var cuts: std.ArrayList(f64) = .empty;
    for (curves, 0..) |curve, i| {
        cuts.clearRetainingCapacity();
        try cuts.appendSlice(allocator, &.{ 0, 1 });
        for (curves, 0..) |other, j| {
            if (i == j) continue;
            for (intersect(curve, other)) |point| {
                const p = point orelse continue;
                const t = curve.project(p);
                if (t > geom_epsilon and t < 1 - geom_epsilon) try cuts.append(allocator, t);
            }
        }
        std.mem.sort(f64, cuts.items, {}, std.sort.asc(f64));
        var from: f64 = 0;
        for (cuts.items[1..]) |to| {
            if (to - from <= geom_epsilon) continue;
            if (exposed(curve, edges, (from + to) * 0.5, rule, radius)) {
                if (pieces.items.len == 1 << 17) return error.SvgPathTooComplex;
                try pieces.append(allocator, .{ .curve = curve, .from = from, .to = to, .a = curve.at(from), .b = curve.at(to) });
            }
            from = to;
        }
    }
    return pieces.items;
}

fn rasterPath(pixels: []u8, w: usize, path: *const SvgPath, pieces: []const BoundaryPiece, rule: FillRule, radius: f64, spread: f64) void {
    const radius_sq = radius * radius;
    for (pixels, 0..) |*sample, i| {
        const p: Point = .{ @as(f64, @floatFromInt(i % w)) + 0.5, @as(f64, @floatFromInt(i / w)) + 0.5 };
        var dist_sq = (spread / 2) * (spread / 2);
        for (pieces) |piece| dist_sq = @min(dist_sq, piece.distanceSquared(p));
        const inside = if (path.fill) inFill(path.edges.items, p, rule) else inStroke(path.edges.items, p, radius_sq);
        const sd = @sqrt(dist_sq) * @as(f64, if (inside) 1 else -1);
        sample.* = @intFromFloat(@round(255 * (0.5 + std.math.clamp(sd / spread, -0.5, 0.5))));
    }
}

fn bakeIcon(allocator: std.mem.Allocator, io: std.Io, icon: IconInput, atlas_w: usize, max_h: usize) !Rect {
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    const temporary = scratch.allocator();
    const size: f64 = @floatFromInt(icon.size_px);
    const scale = size / @as(f64, @max(icon.viewbox_w, icon.viewbox_h));
    const radius = @as(f64, icon.stroke_width) * scale * 0.5;
    const pad: usize = @as(usize, @intCast(sdfPadding(icon.spread_px))) + @as(usize, @intFromFloat(@ceil(radius)));
    const side = @as(usize, icon.size_px) + 2 * pad;
    if (4 + std.mem.alignForward(usize, side + 1, 4) > @min(atlas_w, max_h)) return error.AtlasOverflow;

    var path: SvgPath = .{ .allocator = temporary, .fill = radius == 0 };
    if (icon.file) {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, icon.source, temporary, .limited(1024 * 1024));
        try readSvgFilePaths(bytes, scale, &path);
    } else {
        var reader: PathReader = .{ .input = icon.source, .scale = scale };
        try reader.parse(&path);
    }
    if (path.edges.items.len == 0) return error.InvalidSvgPath;
    const viewbox: Point = .{ icon.viewbox_w, icon.viewbox_h };
    const origin = @as(Point, @splat(@as(f64, @floatFromInt(side)))) * @as(Point, @splat(0.5)) -
        viewbox * @as(Point, @splat(0.5 * scale));
    for (path.edges.items) |*edge| {
        edge.a += origin;
        edge.b += origin;
    }

    const pieces = try bakeBoundary(temporary, path.edges.items, icon.fill_rule, radius);
    const pixels = try allocator.alloc(u8, side * side);
    rasterPath(pixels, side, &path, pieces, icon.fill_rule, radius, icon.spread_px);
    return .{ .w = @intCast(side), .h = @intCast(side), .pixels = pixels, .sdf = true };
}
