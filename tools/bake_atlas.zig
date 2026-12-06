//! Manifest-driven host build tool: rasterizes fonts with `stb_truetype` and emits a
//! `KLA1` pre-baked glyph atlas (LZ4 metadata + chunked LZ4 `GL_COMPRESSED_R11_EAC` + Wyhash).
//!
//! Trust boundary: build-time host tool for trusted project font assets (never linked into target
//! runtime binaries). Structural SFNT bounds are pre-validated before `stbtt_InitFont`, but
//! untrusted third-party fonts should still be pre-sanitized with OTS or baked inside a sandbox.
//!
//! Usage:
//!   kiln-bake-atlas --out <out.bin> [--width 2048] [--max-height 2048] \
//!       --font <path.ttf>:<sz1,sz2,...> [--subset <chars>] [--subset-sizes <sizes> <chars>] ...
const std = @import("std");
const kiln = @import("kiln");
const atlas_mod = kiln.text.atlas;
const eac_r11 = kiln.text.eac_r11;

const stb = @cImport({
    @cInclude("stddef.h");
    @cInclude("stb_truetype.h");
});

const KERN_N = atlas_mod.KERN_N;
const GLYPHS_PER_FACE = atlas_mod.GLYPHS_PER_FACE;

const FaceInput = struct {
    px: f32,
    subset: ?atlas_mod.GlyphSet = null,
};

const FontInput = struct {
    path: []const u8,
    faces: std.ArrayList(FaceInput),
    subset: ?atlas_mod.GlyphSet = null,
};

const BakedSpec = struct {
    font_id: u16,
    px: f32,
    glyphs: atlas_mod.GlyphSet,
};

fn parseFontSpec(allocator: std.mem.Allocator, raw: []const u8) !FontInput {
    const colon = std.mem.lastIndexOfScalar(u8, raw, ':') orelse return error.InvalidFontSpec;
    const path = raw[0..colon];
    const sizes_str = raw[colon + 1 ..];
    if (path.len == 0 or sizes_str.len == 0) return error.InvalidFontSpec;

    var faces = std.ArrayList(FaceInput).init(allocator);
    for (try parseSizes(allocator, sizes_str)) |px| try faces.append(.{ .px = px });
    return .{ .path = path, .faces = faces };
}

fn parseSizes(allocator: std.mem.Allocator, sizes_str: []const u8) ![]const f32 {
    var sizes = std.ArrayList(f32).init(allocator);
    var it = std.mem.splitScalar(u8, sizes_str, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const sz = try std.fmt.parseFloat(f32, trimmed);
        if (!std.math.isFinite(sz) or sz < 6.0 or sz > 256.0) return error.InvalidFontSize;
        try sizes.append(sz);
    }
    if (sizes.items.len == 0) return error.InvalidFontSpec;
    return sizes.items;
}

/// Validates a `cmap` subtable against `cm_len` for all formats understood by `stbtt_FindGlyphIndex`.
fn validateCmapSubtable(blob: []const u8, cm_off: usize, cm_len: usize, sub_off: usize) !void {
    const hdr_end = std.math.add(usize, sub_off, 4) catch return error.InvalidFontFile;
    if (hdr_end > cm_len) return error.InvalidFontFile;
    const base = cm_off + sub_off;
    const fmt = std.mem.readInt(u16, blob[base..][0..2], .big);
    switch (fmt) {
        0 => {
            const bytes: usize = std.mem.readInt(u16, blob[base + 2 ..][0..2], .big);
            if (bytes < 6) return error.InvalidFontFile;
            const end = std.math.add(usize, sub_off, bytes) catch return error.InvalidFontFile;
            if (end > cm_len) return error.InvalidFontFile;
        },
        4 => {
            const min_hdr = std.math.add(usize, sub_off, 14) catch return error.InvalidFontFile;
            if (min_hdr > cm_len) return error.InvalidFontFile;
            const seg_count_x2: usize = std.mem.readInt(u16, blob[base + 6 ..][0..2], .big);
            if (seg_count_x2 < 2 or (seg_count_x2 & 1) != 0) return error.InvalidFontFile;
            const segcount = seg_count_x2 >> 1;
            const fixed_bytes = std.math.add(usize, 16, segcount * 8) catch return error.InvalidFontFile;
            const fixed_end = std.math.add(usize, sub_off, fixed_bytes) catch return error.InvalidFontFile;
            if (fixed_end > cm_len) return error.InvalidFontFile;

            var sr: usize = std.mem.readInt(u16, blob[base + 8 ..][0..2], .big) >> 1;
            const entry_selector: usize = std.mem.readInt(u16, blob[base + 10 ..][0..2], .big);
            const range_shift: usize = std.mem.readInt(u16, blob[base + 12 ..][0..2], .big) >> 1;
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
                const last = std.mem.readInt(u16, blob[end_off + s * 2 ..][0..2], .big);
                const start = std.mem.readInt(u16, blob[start_off + s * 2 ..][0..2], .big);
                if (start > last) return error.InvalidFontFile;
                const id_range_off: usize = std.mem.readInt(u16, blob[range_off + s * 2 ..][0..2], .big);
                if (id_range_off != 0) {
                    const entry_rel = sub_off + 14 + segcount * 6 + 2 + s * 2;
                    const span = @as(usize, last - start) * 2;
                    const max_end = std.math.add(
                        usize,
                        std.math.add(usize, entry_rel, id_range_off) catch return error.InvalidFontFile,
                        std.math.add(usize, span, 2) catch return error.InvalidFontFile,
                    ) catch return error.InvalidFontFile;
                    if (max_end > cm_len) return error.InvalidFontFile;
                }
            }
        },
        6 => {
            const min_hdr = std.math.add(usize, sub_off, 10) catch return error.InvalidFontFile;
            if (min_hdr > cm_len) return error.InvalidFontFile;
            const count: usize = std.mem.readInt(u16, blob[base + 8 ..][0..2], .big);
            const end = std.math.add(usize, min_hdr, count * 2) catch return error.InvalidFontFile;
            if (end > cm_len) return error.InvalidFontFile;
        },
        12, 13 => {
            const min_hdr = std.math.add(usize, sub_off, 16) catch return error.InvalidFontFile;
            if (min_hdr > cm_len) return error.InvalidFontFile;
            const ngroups: usize = std.mem.readInt(u32, blob[base + 12 ..][0..4], .big);
            if (ngroups > std.math.maxInt(i32)) return error.InvalidFontFile;
            const grp_bytes = std.math.mul(usize, ngroups, 12) catch return error.InvalidFontFile;
            const end = std.math.add(usize, min_hdr, grp_bytes) catch return error.InvalidFontFile;
            if (end > cm_len) return error.InvalidFontFile;
        },
        else => return error.InvalidFontFile,
    }
}

/// Pre-validates SFNT header, unique table directory tags, core table bounds (`head`, `hhea`,
/// `maxp`, `cmap` formats 0/4/6/12/13, `hmtx`, `loca` monotonicity/containment in `glyf`,
/// `kern`) against `blob.len` before handing bytes to length-unaware `stbtt_InitFont`.
/// Note: `glyf`/composite glyph bodies and CFF/GPOS internals inside `stb_truetype` remain
/// length-unbounded; untrusted third-party fonts must be pre-sanitized with OTS or baked in a sandbox.
fn validateSfntBounds(blob: []const u8) !void {
    if (blob.len < 12 or blob.len > std.math.maxInt(i32)) return error.InvalidFontFile;
    const sfnt_ver = std.mem.readInt(u32, blob[0..4], .big);
    const valid_ver = sfnt_ver == 0x00010000 or
        std.mem.eql(u8, blob[0..4], "OTTO") or
        std.mem.eql(u8, blob[0..4], "true") or
        std.mem.eql(u8, blob[0..4], "typ1");
    if (!valid_ver) return error.InvalidFontFile;

    const num_tables: usize = std.mem.readInt(u16, blob[4..6], .big);
    if (num_tables == 0 or num_tables > 256) return error.InvalidFontFile;
    const dir_end = std.math.add(usize, 12, try std.math.mul(usize, num_tables, 16)) catch return error.InvalidFontFile;
    if (dir_end > blob.len) return error.InvalidFontFile;

    const TableSlice = struct { off: usize, len: usize };
    var seen_tags: [256][4]u8 = undefined;
    var head: ?TableSlice = null;
    var hhea: ?TableSlice = null;
    var maxp: ?TableSlice = null;
    var cmap: ?TableSlice = null;
    var hmtx: ?TableSlice = null;
    var loca: ?TableSlice = null;
    var glyf: ?TableSlice = null;
    var cff: ?TableSlice = null;
    var kern_tbl: ?TableSlice = null;

    for (0..num_tables) |i| {
        const rec = blob[12 + i * 16 ..][0..16];
        const tag = rec[0..4].*;
        // Reject duplicate SFNT table tags so an earlier unvalidated record cannot shadow a later one.
        for (seen_tags[0..i]) |prev| {
            if (std.mem.eql(u8, &prev, &tag)) return error.InvalidFontFile;
        }
        seen_tags[i] = tag;

        const off: usize = std.mem.readInt(u32, rec[8..12], .big);
        const len: usize = std.mem.readInt(u32, rec[12..16], .big);
        const end = std.math.add(usize, off, len) catch return error.InvalidFontFile;
        if (end > blob.len) return error.InvalidFontFile;
        const ts = TableSlice{ .off = off, .len = len };
        if (std.mem.eql(u8, &tag, "head")) head = ts else if (std.mem.eql(u8, &tag, "hhea")) hhea = ts else if (std.mem.eql(u8, &tag, "maxp")) maxp = ts else if (std.mem.eql(u8, &tag, "cmap")) cmap = ts else if (std.mem.eql(u8, &tag, "hmtx")) hmtx = ts else if (std.mem.eql(u8, &tag, "loca")) loca = ts else if (std.mem.eql(u8, &tag, "glyf")) glyf = ts else if (std.mem.eql(u8, &tag, "CFF ")) cff = ts else if (std.mem.eql(u8, &tag, "kern")) kern_tbl = ts;
    }

    const h = head orelse return error.InvalidFontFile;
    const hh = hhea orelse return error.InvalidFontFile;
    const mp = maxp orelse return error.InvalidFontFile;
    const cm = cmap orelse return error.InvalidFontFile;
    const hm = hmtx orelse return error.InvalidFontFile;
    if (h.len < 54 or hh.len < 36 or mp.len < 6 or cm.len < 4) return error.InvalidFontFile;

    const upm = std.mem.readInt(u16, blob[h.off + 18 ..][0..2], .big);
    if (upm == 0) return error.InvalidFontFile;
    const num_glyphs: usize = std.mem.readInt(u16, blob[mp.off + 4 ..][0..2], .big);
    const num_hmetrics: usize = std.mem.readInt(u16, blob[hh.off + 34 ..][0..2], .big);
    if (num_glyphs == 0 or num_hmetrics == 0 or num_hmetrics > num_glyphs) return error.InvalidFontFile;
    const min_hmtx = num_hmetrics * 4 + (num_glyphs - num_hmetrics) * 2;
    if (hm.len < min_hmtx) return error.InvalidFontFile;

    // Validate cmap encoding directory and every subtable stbtt_InitFont can select.
    const cmap_tables: usize = std.mem.readInt(u16, blob[cm.off + 2 ..][0..2], .big);
    const cmap_dir_end = std.math.add(usize, 4, try std.math.mul(usize, cmap_tables, 8)) catch return error.InvalidFontFile;
    if (cmap_dir_end > cm.len) return error.InvalidFontFile;
    var selected_sub: ?usize = null;
    var symbol_sub: ?usize = null;
    for (0..cmap_tables) |ci| {
        const rec_off = cm.off + 4 + ci * 8;
        const platform_id = std.mem.readInt(u16, blob[rec_off..][0..2], .big);
        const encoding_id = std.mem.readInt(u16, blob[rec_off + 2 ..][0..2], .big);
        const sub_off: usize = std.mem.readInt(u32, blob[rec_off + 4 ..][0..4], .big);
        const sub_hdr_end = std.math.add(usize, sub_off, 4) catch return error.InvalidFontFile;
        if (sub_hdr_end > cm.len) return error.InvalidFontFile;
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

    if (glyf) |gl| {
        const lc = loca orelse return error.InvalidFontFile;
        const idx_fmt = std.mem.readInt(i16, blob[h.off + 50 ..][0..2], .big);
        const entry_sz: usize = if (idx_fmt == 0) 2 else if (idx_fmt == 1) 4 else return error.InvalidFontFile;
        const need_loca = std.math.mul(usize, num_glyphs + 1, entry_sz) catch return error.InvalidFontFile;
        if (lc.len < need_loca) return error.InvalidFontFile;
        // Validate monotonicity and containment of every `loca` entry inside `glyf`.
        var prev_off: usize = 0;
        for (0..num_glyphs + 1) |gi| {
            const g_off: usize = if (idx_fmt == 0)
                @as(usize, std.mem.readInt(u16, blob[lc.off + gi * 2 ..][0..2], .big)) * 2
            else
                std.mem.readInt(u32, blob[lc.off + gi * 4 ..][0..4], .big);
            if (g_off > gl.len or (gi > 0 and g_off < prev_off)) return error.InvalidFontFile;
            prev_off = g_off;
        }
    } else if (cff == null) {
        return error.InvalidFontFile;
    }

    // Validate OpenType format-0 `kern` subtable bounds if `stbtt__GetGlyphKernInfoAdvance` will read it.
    if (kern_tbl) |kr| {
        if (kr.len < 4) return error.InvalidFontFile;
        const n_tables = std.mem.readInt(u16, blob[kr.off + 2 ..][0..2], .big);
        if (n_tables >= 1) {
            if (kr.len < 10) return error.InvalidFontFile;
            const coverage = std.mem.readInt(u16, blob[kr.off + 8 ..][0..2], .big);
            if (coverage == 1) {
                if (kr.len < 18) return error.InvalidFontFile;
                const n_pairs: usize = std.mem.readInt(u16, blob[kr.off + 10 ..][0..2], .big);
                const need_kern = std.math.add(usize, 18, n_pairs * 6) catch return error.InvalidFontFile;
                if (need_kern > kr.len) return error.InvalidFontFile;
            }
        }
    }
}

fn findGlyphIndexChecked(info: *const stb.stbtt_fontinfo, cp: c_int) !c_int {
    const gid = stb.stbtt_FindGlyphIndex(info, cp);
    if (gid < 0 or gid >= info.numGlyphs) return error.InvalidFontFile;
    return gid;
}

pub fn main() !void {
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const allocator = arena_state.allocator();

    const args = try std.process.argsAlloc(allocator);
    var out_path: ?[]const u8 = null;
    var atlas_w: usize = atlas_mod.DEFAULT_ATLAS_W;
    var max_h: usize = atlas_mod.DEFAULT_ATLAS_W;
    var min_space_em: f32 = 0.27;
    var fonts = std.ArrayList(FontInput).init(allocator);

    var arg_i: usize = 1;
    while (arg_i < args.len) : (arg_i += 1) {
        const a = args[arg_i];
        if (std.mem.eql(u8, a, "--out") and arg_i + 1 < args.len) {
            arg_i += 1;
            out_path = args[arg_i];
        } else if (std.mem.eql(u8, a, "--width") and arg_i + 1 < args.len) {
            arg_i += 1;
            atlas_w = try std.fmt.parseInt(usize, args[arg_i], 10);
        } else if (std.mem.eql(u8, a, "--max-height") and arg_i + 1 < args.len) {
            arg_i += 1;
            max_h = try std.fmt.parseInt(usize, args[arg_i], 10);
        } else if (std.mem.eql(u8, a, "--min-space-em") and arg_i + 1 < args.len) {
            arg_i += 1;
            min_space_em = try std.fmt.parseFloat(f32, args[arg_i]);
            if (!std.math.isFinite(min_space_em) or min_space_em < 0.0 or min_space_em > 2.0) {
                std.debug.print("invalid --min-space-em: {s} (expected finite float in 0..2)\n", .{args[arg_i]});
                return error.InvalidArguments;
            }
        } else if (std.mem.eql(u8, a, "--font") and arg_i + 1 < args.len) {
            arg_i += 1;
            try fonts.append(try parseFontSpec(allocator, args[arg_i]));
        } else if (std.mem.eql(u8, a, "--font-file") and arg_i + 3 < args.len and std.mem.eql(u8, args[arg_i + 2], "--sizes")) {
            const fpath = args[arg_i + 1];
            const sz_csv = args[arg_i + 3];
            arg_i += 3;
            const combined = try std.fmt.allocPrint(allocator, "{s}:{s}", .{ fpath, sz_csv });
            try fonts.append(try parseFontSpec(allocator, combined));
        } else if (std.mem.eql(u8, a, "--subset") and arg_i + 1 < args.len) {
            if (fonts.items.len == 0) return error.SubsetWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            if (font.subset != null) return error.DuplicateSubset;
            font.subset = try atlas_mod.glyphSetFromUtf8(args[arg_i + 1]);
            arg_i += 1;
        } else if (std.mem.eql(u8, a, "--subset-sizes") and arg_i + 2 < args.len) {
            if (fonts.items.len == 0) return error.SubsetWithoutFont;
            const font = &fonts.items[fonts.items.len - 1];
            const subset = try atlas_mod.glyphSetFromUtf8(args[arg_i + 2]);
            for (try parseSizes(allocator, args[arg_i + 1])) |px| {
                var matched = false;
                for (font.faces.items) |*face| {
                    if (face.px != px) continue;
                    if (face.subset != null) return error.DuplicateSubsetSize;
                    face.subset = subset;
                    matched = true;
                }
                if (!matched) try font.faces.append(.{ .px = px, .subset = subset });
            }
            arg_i += 2;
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
        std.debug.print("usage: kiln-bake-atlas --out <out.bin> [--width 2048] [--max-height 2048] --font <path.ttf>:<sz1,sz2,...> [--subset <chars>] [--subset-sizes <sizes> <chars>] ...\n", .{});
        std.debug.print("limits: width in 4..{d} (mult of 4), max-height in 8..{d} (mult of 8), fonts <= {d}, total faces <= 256\n", .{
            atlas_mod.MAX_ATLAS_DIM,
            atlas_mod.MAX_ATLAS_DIM,
            atlas_mod.MAX_FONTS,
        });
        return error.InvalidArguments;
    }

    const font_count = fonts.items.len;
    const blobs = try allocator.alloc([]u8, font_count);
    const infos = try allocator.alloc(stb.stbtt_fontinfo, font_count);
    const font_min_space_units = try allocator.alloc(c_int, font_count);
    var specs = std.ArrayList(BakedSpec).init(allocator);

    for (fonts.items, 0..) |f, fi| {
        const file = if (std.fs.path.isAbsolute(f.path))
            try std.fs.openFileAbsolute(f.path, .{})
        else
            try std.fs.cwd().openFile(f.path, .{});
        defer file.close();
        blobs[fi] = try file.readToEndAlloc(allocator, 32 * 1024 * 1024);
        try validateSfntBounds(blobs[fi]);
        if (stb.stbtt_InitFont(&infos[fi], blobs[fi].ptr, 0) == 0) return error.FontInitFailed;

        // Detect monospaced fonts (all printable ASCII 32..126 share identical raw advance)
        // so `--min-space-em` never perturbs fixed-pitch column alignment.
        var is_mono = true;
        var first_adv: c_int = -1;
        for (0..atlas_mod.ASCII_COUNT) |gi| {
            const gid = try findGlyphIndexChecked(&infos[fi], @intCast(atlas_mod.ASCII_FIRST + gi));
            var raw_adv: c_int = 0;
            var raw_lsb: c_int = 0;
            stb.stbtt_GetGlyphHMetrics(&infos[fi], gid, &raw_adv, &raw_lsb);
            if (gi == 0) {
                first_adv = raw_adv;
            } else if (raw_adv != first_adv) {
                is_mono = false;
                break;
            }
        }
        // Read exact unitsPerEm directly from SFNT `head` table (+18, big-endian u16)
        // to avoid floating-point UPM drift across baked sizes of the same font.
        const head_off: usize = @intCast(infos[fi].head);
        const upm: u16 = if (head_off + 20 <= blobs[fi].len)
            std.mem.readInt(u16, blobs[fi][head_off + 18 ..][0..2], .big)
        else
            1000;
        font_min_space_units[fi] = if (!is_mono and min_space_em > 0.0 and upm > 0)
            @min(@as(c_int, std.math.maxInt(i16)), @as(c_int, @intFromFloat(@round(min_space_em * @as(f32, @floatFromInt(upm))))))
        else
            0;

        for (f.faces.items) |face| {
            if (specs.items.len >= 256) return error.InvalidArguments;
            try specs.append(.{
                .font_id = @intCast(fi),
                .px = face.px,
                .glyphs = face.subset orelse f.subset orelse atlas_mod.GlyphSet.initFull(),
            });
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

    const Rect = struct {
        w: u16,
        h: u16,
        pixels: []const u8,
        x: u16 = 0,
        y: u16 = 0,
        parent: ?struct { index: usize, dx: u16, dy: u16 } = null,
    };

    const faces = try allocator.alloc(atlas_mod.BakedFace, specs.items.len);
    const glyph_rect = try allocator.alloc([GLYPHS_PER_FACE]?usize, specs.items.len);
    var rects = std.ArrayList(Rect).init(allocator);
    var interned = std.StringHashMap(usize).init(allocator);
    var missing_glyphs: usize = 0;

    for (specs.items, 0..) |spec, face_idx| {
        glyph_rect[face_idx] = [_]?usize{null} ** GLYPHS_PER_FACE;
        const info = &infos[spec.font_id];
        const scale = stb.stbtt_ScaleForMappingEmToPixels(info, spec.px);
        var asc: c_int = 0;
        var desc: c_int = 0;
        var lg: c_int = 0;
        stb.stbtt_GetFontVMetrics(info, &asc, &desc, &lg);
        faces[face_idx] = .{
            .font_id = spec.font_id,
            .px = spec.px,
            .unit_scale = scale,
            .ascent = @as(f32, @floatFromInt(asc)) * scale,
            .descent = @as(f32, @floatFromInt(desc)) * scale,
            .line_gap = @as(f32, @floatFromInt(lg)) * scale,
        };
        for (0..GLYPHS_PER_FACE) |gi| {
            if (!spec.glyphs.isSet(gi)) continue;
            const cp = atlas_mod.codepointForIndex(gi);
            var glyph_id = try findGlyphIndexChecked(info, @intCast(cp));
            if (glyph_id == 0) {
                if (gi == atlas_mod.FALLBACK_INDEX and spec.glyphs.count() < GLYPHS_PER_FACE) return error.MissingSubsetFallback;
                if (cp == 0xAD) {
                    // Missing soft hyphen: emit an invisible zero-advance glyph instead of '?'.
                    faces[face_idx].glyphs[gi] = .{};
                    continue;
                }
                if (cp != 0xA0) missing_glyphs += 1;
                glyph_id = try findGlyphIndexChecked(info, if (cp == 0xA0) ' ' else '?');
            }
            var adv: c_int = 0;
            var lsb: c_int = 0;
            stb.stbtt_GetGlyphHMetrics(info, glyph_id, &adv, &lsb);
            if ((cp == ' ' or cp == 0xA0) and adv < font_min_space_units[spec.font_id]) {
                adv = font_min_space_units[spec.font_id];
            }
            var x0: c_int = 0;
            var y0: c_int = 0;
            var x1: c_int = 0;
            var y1: c_int = 0;
            stb.stbtt_GetGlyphBitmapBox(info, glyph_id, scale, scale, &x0, &y0, &x1, &y1);
            const gw: usize = @intCast(@max(0, x1 - x0));
            const gh: usize = @intCast(@max(0, y1 - y0));
            faces[face_idx].glyphs[gi] = .{
                .xoff = @floatFromInt(x0),
                .yoff = @floatFromInt(y0),
                .w = @floatFromInt(gw),
                .h = @floatFromInt(gh),
                .xadvance = @as(f32, @floatFromInt(adv)) * scale,
            };
            if (gw > 0 and gh > 0) {
                if (gw > std.math.maxInt(u8) or gh > std.math.maxInt(u8)) return error.AtlasMetricOutOfRange;
                const key = try allocator.alloc(u8, 2 + gw * gh);
                key[0] = @intCast(gw);
                key[1] = @intCast(gh);
                const pixels = key[2..];
                @memset(pixels, 0);
                stb.stbtt_MakeGlyphBitmap(info, pixels.ptr, @intCast(gw), @intCast(gh), @intCast(gw), scale, scale, glyph_id);
                const entry = try interned.getOrPut(key);
                if (!entry.found_existing) {
                    entry.value_ptr.* = rects.items.len;
                    try rects.append(.{ .w = @intCast(gw), .h = @intCast(gh), .pixels = pixels });
                }
                glyph_rect[face_idx][gi] = entry.value_ptr.*;
            }
        }
        // Alias after rasterization: even slots before '?' share its exact metrics and packed rect.
        // An excluded soft hyphen keeps its default invisible, zero-advance record.
        for (0..GLYPHS_PER_FACE) |gi| {
            if (spec.glyphs.isSet(gi) or atlas_mod.codepointForIndex(gi) == 0xAD) continue;
            faces[face_idx].glyphs[gi] = faces[face_idx].glyphs[atlas_mod.FALLBACK_INDEX];
            glyph_rect[face_idx][gi] = glyph_rect[face_idx][atlas_mod.FALLBACK_INDEX];
        }
    }

    // Sub-rectangle glyph deduplication (transparent-ring preserved).
    const Span = struct { rect: usize, x: u8, y: u8, next: ?usize };
    var spans = std.ArrayList(Span).init(allocator);
    var heads = std.AutoHashMap(u64, usize).init(allocator);
    for (rects.items, 0..) |r, i| {
        for (0..r.h) |y| {
            const row = r.pixels[y * r.w ..][0..r.w];
            var x: usize = 0;
            while (std.mem.indexOfNonePos(u8, row, x, &.{0})) |start| {
                x = std.mem.indexOfScalarPos(u8, row, start, 0) orelse row.len;
                const hash = std.hash.Wyhash.hash(0, row[start..x]);
                const head = try heads.getOrPut(hash);
                try spans.append(.{ .rect = i, .x = @intCast(start), .y = @intCast(y), .next = if (head.found_existing) head.value_ptr.* else null });
                head.value_ptr.* = spans.items.len - 1;
            }
        }
    }
    for (rects.items) |*r| {
        const first = std.mem.indexOfNone(u8, r.pixels, &.{0}) orelse continue;
        const sx = first % r.w;
        const sy = first / r.w;
        const row = r.pixels[sy * r.w ..][0..r.w];
        const end = std.mem.indexOfScalarPos(u8, row, sx, 0) orelse row.len;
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
                    if (std.mem.indexOfNone(u8, p[dx -| 1 .. @min(parent.w, right + 1)], &.{0}) != null) continue :candidates;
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
    std.mem.sort(usize, order, rects.items, struct {
        fn lt(all: []const Rect, lhs: usize, rhs: usize) bool {
            const a = all[lhs];
            const b = all[rhs];
            if (a.h != b.h) return a.h > b.h;
            return a.w > b.w;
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
    for (faces, glyph_rect) |*face, *refs| {
        for (&face.glyphs, refs) |*g, ref| {
            const r = rects.items[ref orelse continue];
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

    var blob = std.ArrayList(u8).init(allocator);
    try atlas_mod.writeAtlasPrefix(allocator, blob.writer(), .{
        .atlas_w = @intCast(atlas_w),
        .atlas_h = @intCast(atlas_height),
        .used_rows = @intCast(used_rows),
        .font_count = @intCast(font_count),
        .face_count = @intCast(faces.len),
        .overflow_glyphs = 0,
        .missing_glyphs = @intCast(missing_glyphs),
        .compressed_bitmap_len = @intCast(compressed.len),
    }, faces, kern);
    try blob.appendSlice(compressed);

    // Self-verify round-trip through runtime decoder before writing to disk.
    const parsed = try atlas_mod.parseAtlasBlob(blob.items);
    const check_eac = try atlas_mod.inflateAtlasEac(allocator, parsed);
    if (!std.mem.eql(u8, check_eac, eac)) return error.AtlasRoundTripMismatch;
    const check_faces = try allocator.alloc(atlas_mod.BakedFace, faces.len);
    const check_kern = try allocator.alloc([KERN_N * KERN_N]i16, font_count);
    try atlas_mod.decodeAtlasMetadata(allocator, parsed, check_faces, check_kern);

    var out_file = if (std.fs.path.isAbsolute(out_path.?))
        try std.fs.createFileAbsolute(out_path.?, .{})
    else
        try std.fs.cwd().createFile(out_path.?, .{});
    defer out_file.close();
    try out_file.writeAll(blob.items);

    std.debug.print("[kiln-bake-atlas] KLA1 {d}x{d} ({d} fonts, {d} faces, {d} KiB EAC -> {d} KiB LZ4, rmse={d:.3}/255, zero_leaks={d})\n", .{
        atlas_w,
        atlas_height,
        font_count,
        faces.len,
        eac.len / 1024,
        compressed.len / 1024,
        stats.rmse,
        stats.zero_leaks,
    });
}
