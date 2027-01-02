//! Linear-time word wrapping, auto-shrinking fitText, and ellipsis clamping built on `TextAtlas.LineMeasure`.
const std = @import("std");
const atlas_mod = @import("atlas.zig");
const TextAtlas = atlas_mod.TextAtlas;

pub const WrapResult = struct {
    count: usize,
    overflow: bool,
    widest: f32,
};

/// Linear-time incremental word wrapper using `LineMeasure.extend` (O(N), zero allocations).
/// Every line measures at most `max_w` with `TextAtlas.measureText`, except a single word that is
/// wider than `max_w` on its own.
pub fn wrapWords(
    atlas: *const TextAtlas,
    str: []const u8,
    font_id: u16,
    size: u16,
    max_w: f32,
    out: [][]const u8,
) WrapResult {
    var n: usize = 0;
    var overflow = false;
    var widest: f32 = 0.0;
    var line_begin: usize = 0;
    var line_end: usize = 0;
    const empty_line = atlas.lineMeasure(font_id, size, 0);
    var line = empty_line;
    var it: usize = 0;
    while (it < str.len) {
        while (it < str.len and str[it] == ' ') it += 1;
        if (it >= str.len) break;
        const ws = it;
        while (it < str.len and str[it] != ' ') it += 1;
        const we = it;
        if (line_end == line_begin) {
            line_begin = ws;
            line_end = we;
            line.extend(str[ws..we]);
            continue;
        }
        var candidate = if (line.truncated) empty_line else line;
        candidate.extend(str[if (line.truncated) line_begin else line_end..we]);
        if (candidate.width() <= max_w) {
            line = candidate;
            line_end = we;
        } else {
            if (n >= out.len) {
                overflow = true;
                break;
            }
            out[n] = str[line_begin..line_end];
            widest = @max(widest, line.width());
            n += 1;
            line_begin = ws;
            line_end = we;
            line = empty_line;
            line.extend(str[ws..we]);
        }
    }
    if (!overflow and line_end > line_begin) {
        if (n >= out.len) {
            overflow = true;
        } else {
            out[n] = str[line_begin..line_end];
            widest = @max(widest, line.width());
            n += 1;
        }
    }
    return .{ .count = n, .overflow = overflow, .widest = widest };
}

pub fn utf8Floor(s: []const u8, max_idx: usize) usize {
    var i = @min(max_idx, s.len);
    while (i > 0 and i < s.len and (s[i] & 0xC0) == 0x80) : (i -= 1) {}
    return i;
}

pub const FittedText = struct {
    text: []const u8,
    size: u16,
};

/// Byte length of the trailing character an ellipsis must not follow, or 0.
fn trailingEllipsisPunctLen(s: []const u8) usize {
    const middot = "\u{00B7}";
    if (std.mem.endsWith(u8, s, middot)) return middot.len;
    if (s.len == 0) return 0;
    return switch (s[s.len - 1]) {
        ' ', ',', ':', '-' => 1,
        else => 0,
    };
}

/// Largest of `size, size - 2, ..., min_size` whose measured width does not exceed `max_w`, else the
/// last candidate. Width is linear in size only while the baked face and tracking stay the same
/// (subset coverage differs per face and `auto_tracking` is arbitrary), so bisect within those runs.
fn largestFittingSize(atlas: *const TextAtlas, s: []const u8, font_id: u16, size: u16, min_size: u16, max_w: f32) struct { size: u16, width: f32 } {
    const Candidates = struct {
        size: u16,
        span: u32,

        fn at(c: @This(), step: u32) u16 {
            return c.size - @as(u16, @intCast(@min(2 * step, c.span)));
        }
    };
    const candidates = Candidates{ .size = size, .span = size -| min_size };
    const last = (candidates.span + 1) / 2;
    var lo: u32 = 0;
    while (true) {
        const lo_width = atlas.measureText(s, font_id, candidates.at(lo), 0).width;
        if (!(lo_width > max_w)) return .{ .size = candidates.at(lo), .width = lo_width };

        const run = atlas.pickFace(font_id, candidates.at(lo));
        var hi = lo;
        while (hi < last) : (hi += 1) {
            const next = atlas.pickFace(font_id, candidates.at(hi + 1));
            if (next.face != run.face or next.tracking != run.tracking) break;
        }
        var hi_width = if (hi > lo) atlas.measureText(s, font_id, candidates.at(hi), 0).width else lo_width;
        if (hi_width <= max_w) {
            // Invariant: `lo` overflows and `hi` fits.
            while (hi - lo > 1) {
                const mid = lo + (hi - lo) / 2;
                const mid_width = atlas.measureText(s, font_id, candidates.at(mid), 0).width;
                if (mid_width <= max_w) {
                    hi = mid;
                    hi_width = mid_width;
                } else lo = mid;
            }
            return .{ .size = candidates.at(hi), .width = hi_width };
        }
        if (hi == last) return .{ .size = candidates.at(last), .width = hi_width };
        lo = hi + 1;
    }
}

const ELLIPSIS = "\u{2026}";

/// Byte length of the longest codepoint-aligned prefix that fits `max_w` with an ellipsis appended and
/// does not end in punctuation the ellipsis would dangle from.
///
/// Every candidate is measured together with its ellipsis: U+2026 kerns like '.', so adding the two
/// advances can be wrong by the kern of that last pair. Candidates ending in punctuation are never
/// recorded rather than trimmed afterwards, so the returned prefix is always one that was measured.
fn ellipsisPrefixLen(empty: TextAtlas.LineMeasure, s: []const u8, max_w: f32) usize {
    var line = empty;
    var end: usize = 0;
    var best: usize = 0;
    while (end < s.len) {
        const start = end;
        _ = TextAtlas.nextCodepointSafe(s, &end);
        // An incomplete final sequence would decode differently with the ellipsis bytes behind it.
        if ((std.unicode.utf8ByteSequenceLength(s[start]) catch 1) > s.len - start) break;
        line.extend(s[start..end]);
        var ellipsized = line;
        ellipsized.extend(ELLIPSIS);
        if (ellipsized.width() <= max_w) {
            if (trailingEllipsisPunctLen(s[0..end]) == 0) best = end;
        } else if (empty.spacing >= 0.0 and line.advance > max_w + 4.0 * empty.picked.face.px) {
            break;
        }
    }
    return best;
}

/// Shrinks `size` toward `min_size` (2 px steps) until `s` fits `max_w`, then ellipsizes on a
/// UTF-8 boundary in a single O(L) linear pass. The result never measures wider than `max_w` with
/// `TextAtlas.measureText` unless even a lone ellipsis does.
pub fn fitText(
    allocator: std.mem.Allocator,
    atlas: *const TextAtlas,
    s: []const u8,
    font_id: u16,
    size: u16,
    min_size: u16,
    max_w: f32,
) FittedText {
    const fit = largestFittingSize(atlas, s, font_id, size, min_size, max_w);
    if (fit.width <= max_w) return .{ .text = s, .size = fit.size };

    const best = ellipsisPrefixLen(atlas.lineMeasure(font_id, fit.size, 0), s, max_w);
    const out = allocator.alloc(u8, best + ELLIPSIS.len) catch return .{ .text = ELLIPSIS, .size = fit.size };
    @memcpy(out[0..best], s[0..best]);
    @memcpy(out[best..], ELLIPSIS);
    return .{ .text = out, .size = fit.size };
}

test "utf8Floor never splits multi-byte UTF-8 codepoints" {
    const s = "Café—100%";
    try std.testing.expectEqual(@as(usize, 3), utf8Floor(s, 4)); // inside 'é' (0xC3 0xA9)
    try std.testing.expectEqual(@as(usize, 5), utf8Floor(s, 6)); // inside '—' (3 bytes)
}

test "trailingEllipsisPunctLen preserves UTF-8 codepoints ending in 0xB7" {
    // '\u{00F7}' is UTF-8 0xC3 0xB7; '\u{00B7}' is 0xC2 0xB7.
    try std.testing.expectEqual(@as(usize, 0), trailingEllipsisPunctLen("a\u{00F7}"));
    try std.testing.expectEqual(@as(usize, 2), trailingEllipsisPunctLen("a \u{00B7}"));
    for ([_][]const u8{ "a ", "a,", "a:", "a-" }) |s| try std.testing.expectEqual(@as(usize, 1), trailingEllipsisPunctLen(s));
    for ([_][]const u8{ "", "a", "a." }) |s| try std.testing.expectEqual(@as(usize, 0), trailingEllipsisPunctLen(s));
}

/// One 10 px face whose ASCII glyphs advance `ascii_px` and whose ellipsis advances `ellipsis_px`.
fn testFace(ascii_px: f32, ellipsis_px: f32, mono: bool) atlas_mod.BakedFace {
    var face = atlas_mod.BakedFace{ .font_id = 0, .px = 10, .unit_scale = 1, .ascent = 8, .descent = -2, .line_gap = 0 };
    for (&face.glyphs) |*g| g.xadvance = ascii_px;
    face.glyphs[atlas_mod.glyphIndexForCodepoint(0x2026).?].xadvance = ellipsis_px;
    face.mono_advance = if (mono) ascii_px else -1.0;
    return face;
}

fn testAtlas(faces: []atlas_mod.BakedFace, kern: [][atlas_mod.KERN_N * atlas_mod.KERN_N]i16, lut: []u8, kerned: bool) TextAtlas {
    return .{
        .allocator = std.testing.allocator,
        .source_blob = &.{},
        .font_count = 1,
        .has_kerning = @splat(kerned),
        .faces = faces,
        .kern = kern,
        .lookup_stride = lut.len,
        .face_indices = lut,
        .width = 64,
        .height = 64,
        .used_rows = 8,
        .overflow_glyphs = 0,
        .missing_glyphs = 0,
    };
}

test "fitText counts the kern between the last letter and the ellipsis" {
    var faces = [_]atlas_mod.BakedFace{testFace(10.0, 10.0, false)};
    var kern = [_][atlas_mod.KERN_N * atlas_mod.KERN_N]i16{@splat(0)};
    const dot: usize = '.' - 32;
    kern[0][('b' - 32) * atlas_mod.KERN_N + dot] = 2; // "b\u{2026}" is 2 px wider than its parts
    kern[0][('T' - 32) * atlas_mod.KERN_N + dot] = -4; // "T\u{2026}" is 4 px tighter
    var lut: [65]u8 = @splat(0);
    const atlas = testAtlas(&faces, &kern, &lut, true);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectEqualStrings("a\u{2026}", fitText(a, &atlas, "abcde", 0, 10, 10, 31.9).text);
    try std.testing.expectEqualStrings("ab\u{2026}", fitText(a, &atlas, "abcde", 0, 10, 10, 32.0).text);
    try std.testing.expectEqualStrings("aT\u{2026}", fitText(a, &atlas, "aTcde", 0, 10, 10, 26.0).text);
    // Trimming "b, " back to "b" brings the wide pair into play, so "b" has to go as well.
    for ([_]f32{ 20.0, 21.9, 22.0, 32.0, 40.0, 50.5 }) |max_w| {
        const got = fitText(a, &atlas, "b, , long tail", 0, 10, 10, max_w);
        try std.testing.expect(atlas.measureText(got.text, 0, 10, 0).width <= max_w);
    }
}

test "fixed-pitch lines measure the same whole or extended word by word" {
    // 7.1 is inexact in binary: summing it per chunk used to drift across the `@ceil` in `width()`.
    var faces = [_]atlas_mod.BakedFace{testFace(7.1, 7.1, true)};
    var kern = [_][atlas_mod.KERN_N * atlas_mod.KERN_N]i16{@splat(0)};
    var lut: [65]u8 = @splat(0);
    const atlas = testAtlas(&faces, &kern, &lut, false);
    const text = "a bb ccc d\u{00E9}f ee ffff g hhhhh ii jjj k ll mmmm n oo ppp q rrrrr ss t";
    var line = atlas.lineMeasure(0, 10, 0);
    var end: usize = 0;
    while (end < text.len) {
        const start = end;
        _ = TextAtlas.nextCodepointSafe(text, &end);
        line.extend(text[start..end]);
        try std.testing.expectEqual(atlas.measureText(text[0..end], 0, 10, 0).width, line.width());
    }
    var out: [64][]const u8 = undefined;
    var max_w: f32 = 40.0;
    while (max_w < 520.0) : (max_w += 0.3) {
        const res = wrapWords(&atlas, text, 0, 10, max_w, &out);
        try std.testing.expect(!res.overflow);
        for (out[0..res.count]) |l| try std.testing.expect(atlas.measureText(l, 0, 10, 0).width <= max_w);
        // Greedy: no line could also have held the next word.
        for (out[0..res.count], 0..) |l, i| if (i + 1 < res.count) {
            const next_word = std.mem.sliceTo(out[i + 1], ' ');
            const begin = @intFromPtr(l.ptr) - @intFromPtr(text.ptr);
            const stop = @intFromPtr(next_word.ptr) - @intFromPtr(text.ptr) + next_word.len;
            try std.testing.expect(atlas.measureText(text[begin..stop], 0, 10, 0).width > max_w);
        };
    }
}
