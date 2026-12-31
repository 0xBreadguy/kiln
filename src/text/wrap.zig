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

fn trimTrailingEllipsisPunct(s: []const u8) usize {
    var cut = s.len;
    while (cut > 0) {
        if (std.mem.endsWith(u8, s[0..cut], "\u{00B7}")) {
            cut -= "\u{00B7}".len;
        } else {
            switch (s[cut - 1]) {
                ' ', ',', ':', '-' => cut -= 1,
                else => break,
            }
        }
    }
    return cut;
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

/// Byte length of the longest codepoint-aligned prefix that fits `max_w` with an ellipsis appended.
/// U+2026 resets kerning, so the combined advance is exactly prefix advance + ellipsis advance.
fn ellipsisPrefixLen(empty: TextAtlas.LineMeasure, s: []const u8, max_w: f32) usize {
    if (!(max_w >= 0.0)) return 0;
    // `@ceil(advance) <= max_w` is `advance <= @floor(max_w)`: round once here, not per codepoint.
    const limit = @floor(max_w);
    var ellipsis_line = empty;
    ellipsis_line.extend(ELLIPSIS);
    var line = empty;
    var end: usize = 0;
    while (end < s.len) {
        const seq_len: usize = std.unicode.utf8ByteSequenceLength(s[end]) catch 1;
        const next = @min(s.len, end + seq_len);
        line.extend(s[end..next]);
        if (line.advance + ellipsis_line.advance > limit) break;
        end = next;
    }
    return end;
}

/// Shrinks `size` toward `min_size` (2 px steps) until `s` fits `max_w`, then ellipsizes on a
/// UTF-8 boundary in a single O(L) linear pass.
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

    const prefix_len = ellipsisPrefixLen(atlas.lineMeasure(font_id, fit.size, 0), s, max_w);
    const best = trimTrailingEllipsisPunct(s[0..prefix_len]);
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

test "trimTrailingEllipsisPunct preserves UTF-8 codepoints ending in 0xB7" {
    // '÷' is UTF-8 0xC3 0xB7; '·' (U+00B7) is 0xC2 0xB7.
    const div = "a\u{00F7}";
    try std.testing.expectEqual(div.len, trimTrailingEllipsisPunct(div));
    const middot = "a \u{00B7} - ";
    try std.testing.expectEqual(@as(usize, 1), trimTrailingEllipsisPunct(middot));
}
