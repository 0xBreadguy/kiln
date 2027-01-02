//! Linear-time word wrapping, auto-shrinking fitText, and ellipsis clamping built on `TextAtlas.LineMeasure`.
const std = @import("std");
const atlas_mod = @import("atlas.zig");
const TextAtlas = atlas_mod.TextAtlas;

pub const WrapResult = struct {
    count: usize,
    overflow: bool,
    widest: f32,
};

const WrappedLine = struct {
    begin: usize,
    end: usize,
    stable_end: usize,
    stable_measure: TextAtlas.LineMeasure,
    width: f32 = 0,

    fn start(empty: TextAtlas.LineMeasure, i: usize) WrappedLine {
        return .{ .begin = i, .end = i, .stable_end = i, .stable_measure = empty };
    }

    fn extend(line: WrappedLine, str: []const u8, end: usize) WrappedLine {
        var result = line;
        result.end = end;
        result.stable_end += result.stable_measure.extendComplete(str[line.stable_end..end]);
        if (result.stable_end == end) {
            result.width = result.stable_measure.width();
        } else {
            // Count the fallback if the line ends here; retain the incomplete bytes
            // for the next word in case they decode differently with more input.
            var measured = result.stable_measure;
            measured.extend(str[result.stable_end..end]);
            result.width = measured.width();
        }
        return result;
    }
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
    const empty_line = atlas.lineMeasure(font_id, size, 0);
    var line = WrappedLine.start(empty_line, 0);
    var it: usize = 0;
    while (it < str.len) {
        while (it < str.len and str[it] == ' ') it += 1;
        if (it >= str.len) break;
        const ws = it;
        while (it < str.len and str[it] != ' ') it += 1;
        const we = it;
        if (line.begin == line.end) {
            line = WrappedLine.start(empty_line, ws).extend(str, we);
            continue;
        }
        const candidate = line.extend(str, we);
        if (candidate.width <= max_w) {
            line = candidate;
        } else {
            if (n >= out.len) {
                overflow = true;
                break;
            }
            out[n] = str[line.begin..line.end];
            widest = @max(widest, line.width);
            n += 1;
            line = WrappedLine.start(empty_line, ws).extend(str, we);
        }
    }
    if (!overflow and line.end > line.begin) {
        if (n >= out.len) {
            overflow = true;
        } else {
            out[n] = str[line.begin..line.end];
            widest = @max(widest, line.width);
            n += 1;
        }
    }
    return .{ .count = n, .overflow = overflow, .widest = widest };
}

pub const ClampResult = struct { count: usize, truncated: bool, widest: f32 };

/// Wraps into up to `out.len` lines, borrowing unchanged lines from `str`.
/// Any line wider than `max_w` (such as an unbreakable overlong word) and any last line
/// that hides overflow are replaced by allocator-owned ellipsized copies. Use a frame arena,
/// as for `fitText`. If allocation fails the line uses a static ellipsis. An ellipsis alone
/// may exceed a budget narrower than the ellipsis glyph.
pub fn clampLines(allocator: std.mem.Allocator, atlas: *const TextAtlas, str: []const u8, font_id: u16, size: u16, max_w: f32, out: [][]const u8) ClampResult {
    const wrapped = wrapWords(atlas, str, font_id, size, max_w, out);
    if (wrapped.count == 0 or (!wrapped.overflow and wrapped.widest <= max_w)) {
        return .{ .count = wrapped.count, .truncated = wrapped.overflow, .widest = wrapped.widest };
    }
    const lm = atlas.lineMeasure(font_id, size, 0);
    var truncated = false;
    var widest: f32 = 0;
    for (out[0..wrapped.count], 0..) |*line, idx| {
        const w = atlas.measureText(line.*, font_id, size, 0).width;
        const must_clamp = w > max_w or (wrapped.overflow and idx + 1 == wrapped.count);
        if (must_clamp) {
            line.* = ellipsize(allocator, lm, line.*, max_w);
            truncated = true;
            widest = @max(widest, atlas.measureText(line.*, font_id, size, 0).width);
        } else {
            widest = @max(widest, w);
        }
    }
    return .{ .count = wrapped.count, .truncated = truncated, .widest = widest };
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
        if (ellipsized.width() <= max_w and trailingEllipsisPunctLen(s[0..end]) == 0) best = end;
    }
    return best;
}

fn ellipsize(allocator: std.mem.Allocator, empty: TextAtlas.LineMeasure, s: []const u8, max_w: f32) []const u8 {
    const best = ellipsisPrefixLen(empty, s, max_w);
    const out = allocator.alloc(u8, best + ELLIPSIS.len) catch return ELLIPSIS;
    @memcpy(out[0..best], s[0..best]);
    @memcpy(out[best..], ELLIPSIS);
    return out;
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

    return .{ .text = ellipsize(allocator, atlas.lineMeasure(font_id, fit.size, 0), s, max_w), .size = fit.size };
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

test "clampLines borrows complete lines and only allocates the final truncated line" {
    var faces = [_]atlas_mod.BakedFace{testFace(10, 8, true)};
    var kern = [_][atlas_mod.KERN_N * atlas_mod.KERN_N]i16{@splat(0)};
    var lut: [65]u8 = @splat(0);
    const atlas = testAtlas(&faces, &kern, &lut, false);
    var storage: [5]u8 = undefined; // exactly enough for 'é…'
    var fixed = std.heap.FixedBufferAllocator.init(&storage);
    const allocator = fixed.allocator();

    var lines: [2][]const u8 = undefined;
    const complete = "  ab  é-  ";
    try std.testing.expectEqual(ClampResult{ .count = 2, .truncated = false, .widest = 20 }, clampLines(allocator, &atlas, complete, 0, 10, 20.5, &lines));
    try std.testing.expectEqual(complete[2..].ptr, lines[0].ptr);
    try std.testing.expectEqual(complete[6..].ptr, lines[1].ptr);
    try std.testing.expectEqual(@as(usize, 0), fixed.end_index);

    const excess = "ab é- xy";
    try std.testing.expectEqual(ClampResult{ .count = 2, .truncated = true, .widest = 20 }, clampLines(allocator, &atlas, excess, 0, 10, 20.5, &lines));
    try std.testing.expectEqual(excess.ptr, lines[0].ptr);
    try std.testing.expectEqualStrings("é…", lines[1]);
    try std.testing.expectEqual(storage.len, fixed.end_index);
}

test "clampLines handles no slots, blank text, and a single overlong word" {
    var faces = [_]atlas_mod.BakedFace{testFace(10, 8, false)};
    var kern = [_][atlas_mod.KERN_N * atlas_mod.KERN_N]i16{@splat(0)};
    kern[0][('T' - 32) * atlas_mod.KERN_N + '.' - 32] = -4;
    var lut: [65]u8 = @splat(0);
    const atlas = testAtlas(&faces, &kern, &lut, true);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var lines: [1][]const u8 = undefined;

    try std.testing.expectEqual(ClampResult{ .count = 0, .truncated = true, .widest = 0 }, clampLines(alloc, &atlas, "ab", 0, 10, 20, &.{}));
    for ([_][]const u8{ "", "   " }) |blank| {
        try std.testing.expectEqual(ClampResult{ .count = 0, .truncated = false, .widest = 0 }, clampLines(alloc, &atlas, blank, 0, 10, 20, &lines));
    }
    const word = "éTabc";
    try std.testing.expectEqual(ClampResult{ .count = 1, .truncated = true, .widest = 24 }, clampLines(alloc, &atlas, word, 0, 10, 24.5, &lines));
    try std.testing.expectEqualStrings("éT…", lines[0]);
    try std.testing.expectEqual(ClampResult{ .count = 1, .truncated = true, .widest = 8 }, clampLines(alloc, &atlas, word, 0, 10, 7, &lines));
    try std.testing.expectEqualStrings("…", lines[0]);

    var two_lines: [2][]const u8 = undefined;
    const wide_first = clampLines(alloc, &atlas, "ABCDEFG ok", 0, 10, 35, &two_lines);
    try std.testing.expectEqual(@as(usize, 2), wide_first.count);
    try std.testing.expect(wide_first.truncated);
    try std.testing.expect(wide_first.widest <= 35);
    try std.testing.expectEqualStrings("AB…", two_lines[0]);
    try std.testing.expectEqualStrings("ok", two_lines[1]);
}

test "wrapWords repairs incomplete UTF-8 before appending the next word" {
    var faces = [_]atlas_mod.BakedFace{testFace(10, 8, true)};
    var kern = [_][atlas_mod.KERN_N * atlas_mod.KERN_N]i16{@splat(0)};
    var lut: [65]u8 = @splat(0);
    const atlas = testAtlas(&faces, &kern, &lut, false);
    const malformed = "a\xf0\xe2 b\xf0\x80 \xf0a\xe2\xa0 c";
    var lines: [3][]const u8 = undefined;
    const wrapped = wrapWords(&atlas, malformed, 0, 10, 200, &lines);
    try std.testing.expectEqual(@as(usize, 1), wrapped.count);
    try std.testing.expectEqualStrings(malformed, lines[0]);
    try std.testing.expectEqual(atlas.measureText(malformed, 0, 10, 0).width, wrapped.widest);
}
