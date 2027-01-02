//! Manifest-driven host build tool: rasterizes fonts with `stb_truetype` and emits a
//! `KLA1` pre-baked glyph atlas (LZ4 metadata + chunked LZ4 `GL_COMPRESSED_R11_EAC` + Wyhash).
//!
//! Trust boundary: build-time host tool for trusted project font assets (never linked into target
//! runtime binaries). Structural SFNT bounds are pre-validated before `stbtt_InitFont`, but
//! untrusted third-party fonts should still be pre-sanitized with OTS or baked inside a sandbox.
//!
//! Usage:
//!   kiln-bake-atlas --out <out.bin> [--width 2048] [--max-height 2048] [--min-space-em 0.27] [--extra-codepoints <utf8>] \
//!       (--font <path.ttf>:<sz1,sz2,...> | --font-file <path.ttf> --sizes <sz1,sz2,...>) \
//!       [--subset <chars>] [--subset-sizes <sizes> <chars>] [--scales <s1,s2,...>] ...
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

    pub extern fn stbtt_InitFont(info: *stbtt_fontinfo, data: [*]const u8, offset: c_int) callconv(.c) c_int;
    pub extern fn stbtt_FindGlyphIndex(info: *const stbtt_fontinfo, unicode_codepoint: c_int) callconv(.c) c_int;
    pub extern fn stbtt_ScaleForMappingEmToPixels(info: *const stbtt_fontinfo, pixels: f32) callconv(.c) f32;
    pub extern fn stbtt_GetFontVMetrics(info: *const stbtt_fontinfo, ascent: ?*c_int, descent: ?*c_int, lineGap: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_GetGlyphHMetrics(info: *const stbtt_fontinfo, glyph_index: c_int, advanceWidth: ?*c_int, leftSideBearing: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_GetGlyphKernAdvance(info: *const stbtt_fontinfo, glyph1: c_int, glyph2: c_int) callconv(.c) c_int;
    pub extern fn stbtt_GetGlyphBitmapBox(font: *const stbtt_fontinfo, glyph: c_int, scale_x: f32, scale_y: f32, ix0: ?*c_int, iy0: ?*c_int, ix1: ?*c_int, iy1: ?*c_int) callconv(.c) void;
    pub extern fn stbtt_MakeGlyphBitmap(info: *const stbtt_fontinfo, output: [*]u8, out_w: c_int, out_h: c_int, out_stride: c_int, scale_x: f32, scale_y: f32, glyph: c_int) callconv(.c) void;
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

const FaceInput = struct { px: f32, subset: ?atlas_mod.GlyphSet = null };
const FontInput = struct { path: []const u8, faces: std.ArrayList(FaceInput), subset: ?atlas_mod.GlyphSet = null, scales: ?[]const f32 = null };

const BakedSpec = struct { font_id: u16, px: f32, glyphs: atlas_mod.GlyphSet };

fn parseFont(allocator: std.mem.Allocator, path: []const u8, sizes_str: []const u8) !FontInput {
    if (path.len == 0 or sizes_str.len == 0) return error.InvalidFontSpec;
    var faces: std.ArrayList(FaceInput) = .empty;
    for (try parseSizes(allocator, sizes_str)) |px| try faces.append(allocator, .{ .px = px });
    return .{ .path = path, .faces = faces };
}

fn parseSizes(allocator: std.mem.Allocator, sizes_str: []const u8) ![]const f32 {
    var sizes: std.ArrayList(f32) = .empty;
    var it = std.mem.splitScalar(u8, sizes_str, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const sz = try std.fmt.parseFloat(f32, trimmed);
        if (!std.math.isFinite(sz) or sz < 6.0 or sz > 256.0) return error.InvalidFontSize;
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
        if (px < 6.0 or px > 256.0) return error.InvalidFontSize;
        const glyphs = face.subset orelse font.subset orelse atlas_mod.GlyphSet.full;
        for (out.items) |*prev| {
            if (prev.px != px) continue;
            prev.subset.?.setUnion(glyphs);
            break;
        } else try out.append(allocator, .{ .px = px, .subset = glyphs });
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
    \\  (--font <path.ttf>:<sz1,sz2,...> | --font-file <path.ttf> --sizes <sz1,sz2,...>) \
    \\  [--subset <chars>] [--subset-sizes <sizes> <chars>] [--scales <s1,s2,...>] ...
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

fn checkGlyphMetrics(font_path: []const u8, px: f32, cp: u21, gw: usize, gh: usize, xoff: c_int, yoff: c_int) !void {
    if (gw > std.math.maxInt(u8)) {
        std.debug.print(
            "kiln-bake-atlas: glyph metric out of KLA1 range in {s} @ {d}px for U+{X:0>4}: w={d} (valid u8: 0..255)\n",
            .{ font_path, px, cp, gw },
        );
        return error.AtlasMetricOutOfRange;
    }
    if (gh > std.math.maxInt(u8)) {
        std.debug.print(
            "kiln-bake-atlas: glyph metric out of KLA1 range in {s} @ {d}px for U+{X:0>4}: h={d} (valid u8: 0..255)\n",
            .{ font_path, px, cp, gh },
        );
        return error.AtlasMetricOutOfRange;
    }
    if (xoff < std.math.minInt(i8) or xoff > std.math.maxInt(i8)) {
        std.debug.print(
            "kiln-bake-atlas: glyph metric out of KLA1 range in {s} @ {d}px for U+{X:0>4}: xoff={d} (valid i8: -128..127)\n",
            .{ font_path, px, cp, xoff },
        );
        return error.AtlasMetricOutOfRange;
    }
    if (yoff < std.math.minInt(i8) or yoff > std.math.maxInt(i8)) {
        std.debug.print(
            "kiln-bake-atlas: glyph metric out of KLA1 range in {s} @ {d}px for U+{X:0>4}: yoff={d} (valid i8: -128..127)\n",
            .{ font_path, px, cp, yoff },
        );
        return error.AtlasMetricOutOfRange;
    }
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
        } else if (std.mem.eql(u8, a, "--extra-codepoints")) {
            try addExtraCodepoints(allocator, &extra, try nextArg(args, &arg_i));
        } else if (std.mem.eql(u8, a, "--font")) {
            const spec = try nextArg(args, &arg_i);
            const colon = std.mem.findScalarLast(u8, spec, ':') orelse return error.InvalidFontSpec;
            try fonts.append(allocator, try parseFont(allocator, spec[0..colon], spec[colon + 1 ..]));
        } else if (std.mem.eql(u8, a, "--font-file")) {
            const fpath = try nextArg(args, &arg_i);
            if (!std.mem.eql(u8, try nextArg(args, &arg_i), "--sizes")) return error.InvalidArguments;
            try fonts.append(allocator, try parseFont(allocator, fpath, try nextArg(args, &arg_i)));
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

        for (f.faces.items) |face| {
            if (specs.items.len >= 256) return error.InvalidArguments;
            try specs.append(allocator, .{ .font_id = @intCast(fi), .px = face.px, .glyphs = face.subset orelse f.subset orelse atlas_mod.GlyphSet.full });
        }
    }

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

    const Rect = struct { w: u16, h: u16, pixels: []const u8, x: u16 = 0, y: u16 = 0, parent: ?struct { index: usize, dx: u16, dy: u16 } = null };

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
            .extra_codepoints = extra_codepoints,
            .extra_glyphs = metrics,
        };
        for (0..glyph_count) |gi| {
            const base = gi < GLYPHS_PER_FACE;
            if (base and !spec.glyphs.isSet(gi)) continue;
            const cp = if (base) atlas_mod.codepointForIndex(gi) else @as(u21, @intCast(extra_codepoints[gi - GLYPHS_PER_FACE]));
            const metric = if (base) &face.glyphs[gi] else &metrics[gi - GLYPHS_PER_FACE];
            var glyph_id = try findGlyphIndexChecked(info, @intCast(cp));
            if (glyph_id == 0) {
                if (gi == atlas_mod.FALLBACK_INDEX and spec.glyphs.count() < GLYPHS_PER_FACE) return error.MissingSubsetFallback;
                if (cp == 0xAD) {
                    // Missing soft hyphen: emit an invisible zero-advance glyph instead of '?'.
                    metric.* = .{};
                    continue;
                }
                if (cp != 0xA0) missing_glyphs += 1;
                glyph_id = try findGlyphIndexChecked(info, if (cp == 0xA0) ' ' else '?');
            }
            var hm: [2]c_int = .{ 0, 0 };
            stb.stbtt_GetGlyphHMetrics(info, glyph_id, &hm[0], &hm[1]);
            if ((cp == ' ' or cp == 0xA0) and hm[0] < font_min_space_units[spec.font_id]) hm[0] = font_min_space_units[spec.font_id];
            var box: [4]c_int = .{ 0, 0, 0, 0 };
            stb.stbtt_GetGlyphBitmapBox(info, glyph_id, scale, scale, &box[0], &box[1], &box[2], &box[3]);
            const gw: usize = @intCast(@max(0, box[2] - box[0]));
            const gh: usize = @intCast(@max(0, box[3] - box[1]));
            try checkGlyphMetrics(fonts.items[spec.font_id].path, spec.px, cp, gw, gh, box[0], box[1]);
            metric.* = .{
                .xoff = @floatFromInt(box[0]),
                .yoff = @floatFromInt(box[1]),
                .w = @floatFromInt(gw),
                .h = @floatFromInt(gh),
                .xadvance = @as(f32, @floatFromInt(hm[0])) * scale,
            };
            if (gw > 0 and gh > 0) {
                const key = try allocator.alloc(u8, 2 + gw * gh);
                key[0] = @intCast(gw);
                key[1] = @intCast(gh);
                const pixels = key[2..];
                @memset(pixels, 0);
                stb.stbtt_MakeGlyphBitmap(info, pixels.ptr, @intCast(gw), @intCast(gh), @intCast(gw), scale, scale, glyph_id);
                const entry = try interned.getOrPut(key);
                if (!entry.found_existing) {
                    entry.value_ptr.* = rects.items.len;
                    try rects.append(allocator, .{ .w = @intCast(gw), .h = @intCast(gh), .pixels = pixels });
                }
                refs[gi] = entry.value_ptr.*;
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

    // Sub-rectangle glyph deduplication (transparent-ring preserved).
    const Span = struct { rect: usize, x: u8, y: u8, next: ?usize };
    var spans: std.ArrayList(Span) = .empty;
    var heads = std.AutoHashMap(u64, usize).init(allocator);
    for (rects.items, 0..) |r, i| {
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

    // Bottom-left skyline packing with 1 px zero gutter.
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
        const span = @as(usize, r.w) + 1;
        var best_y: u16 = @intCast(max_h);
        var best_x: usize = 0;
        var x: usize = 1;
        while (x + span <= atlas_w) : (x += 1) {
            if (x != 1 and skyline[x] >= skyline[x - 1]) continue;
            var y = skyline[x];
            for (skyline[x + 1 .. x + span]) |height| {
                y = @max(y, height);
                if (y >= best_y) break;
            }
            if (y < best_y) {
                best_y = y;
                best_x = x;
                if (y == 1) break;
            }
        }
        if (@as(usize, best_y) + r.h + 1 > max_h) return error.AtlasOverflow;
        r.x = @intCast(best_x);
        r.y = best_y;
        @memset(skyline[best_x..][0..span], best_y + r.h + 1);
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

    const eac = try eac_r11.encodeImage(allocator, bitmap, atlas_w, atlas_height);
    const decoded_r8 = try allocator.alloc(u8, bitmap.len);
    try eac_r11.decodeImage(eac, decoded_r8, atlas_w, atlas_height);
    const stats = eac_r11.measureQuality(bitmap, decoded_r8);
    if (stats.zero_leaks != 0) return error.AtlasEacZeroLeak;
    if (stats.rmse > 3.5) return error.AtlasEacQualityExceeded;
    const compressed = try eac_r11.compressStream(allocator, eac);

    var blob: std.Io.Writer.Allocating = .init(allocator);
    defer blob.deinit();
    try atlas_mod.writeAtlasPrefix(allocator, &blob.writer, .{
        .atlas_w = @intCast(atlas_w),
        .atlas_h = @intCast(atlas_height),
        .used_rows = @intCast(used_rows),
        .font_count = @intCast(font_count),
        .face_count = @intCast(faces.len),
        .overflow_glyphs = 0,
        .missing_glyphs = @intCast(missing_glyphs),
        .compressed_bitmap_len = @intCast(compressed.len),
    }, faces, kern);
    try blob.writer.writeAll(compressed);

    // Self-verify round-trip through runtime decoder before writing to disk.
    const parsed = try atlas_mod.parseAtlasBlob(blob.written());
    const check_eac = try atlas_mod.inflateAtlasEac(allocator, parsed);
    if (!std.mem.eql(u8, check_eac, eac)) return error.AtlasRoundTripMismatch;
    const check_faces = try allocator.alloc(atlas_mod.BakedFace, faces.len);
    const check_kern = try allocator.alloc([KERN_N * KERN_N]i16, font_count);
    const check_codepoints = try allocator.alloc(u32, extra_codepoints.len);
    const check_metrics = try allocator.alloc(atlas_mod.GlyphMetric, extra_metrics.len);
    try atlas_mod.decodeAtlasMetadataWithExtras(allocator, parsed, check_faces, check_kern, check_codepoints, check_metrics);
    if (!std.mem.eql(u32, check_codepoints, extra_codepoints)) return error.AtlasRoundTripMismatch;

    var out_file = if (std.Io.Dir.path.isAbsolute(out_path.?))
        try std.Io.Dir.createFileAbsolute(io, out_path.?, .{})
    else
        try std.Io.Dir.cwd().createFile(io, out_path.?, .{});
    defer out_file.close(io);
    try out_file.writeStreamingAll(io, blob.written());

    try writeStdout(io, "[kiln-bake-atlas] KLA1 {d}x{d} ({d} fonts, {d} faces, {d} KiB EAC -> {d} KiB LZ4, rmse={d:.3}/255, zero_leaks={d})\n", .{ atlas_w, atlas_height, font_count, faces.len, eac.len / 1024, compressed.len / 1024, stats.rmse, stats.zero_leaks });
}
