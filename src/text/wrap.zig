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
    var sz = size;
    var width = atlas.measureText(s, font_id, sz, 0).width;
    while (sz > min_size and width > max_w) {
        sz -= @min(2, sz - min_size);
        width = atlas.measureText(s, font_id, sz, 0).width;
    }
    if (width <= max_w) return .{ .text = s, .size = sz };

    const ellipsis = "\u{2026}";
    var ell_line = atlas.lineMeasure(font_id, sz, 0);
    ell_line.extend(ellipsis);
    const ell_adv = ell_line.advance;

    // Single-pass linear scan: U+2026 resets kerning, so total advance is exact `line.advance + ell_adv`.
    var line = atlas.lineMeasure(font_id, sz, 0);
    var pos: usize = 0;
    var best_end: usize = 0;
    while (pos < s.len) {
        const seq_len: usize = std.unicode.utf8ByteSequenceLength(s[pos]) catch 1;
        const next_pos = @min(s.len, pos + seq_len);
        line.extend(s[pos..next_pos]);
        if (@ceil(@max(line.advance + ell_adv, 0.0)) <= max_w) {
            best_end = next_pos;
        } else {
            break;
        }
        pos = next_pos;
    }

    const best = trimTrailingEllipsisPunct(s[0..best_end]);
    const out = allocator.alloc(u8, best + ellipsis.len) catch return .{ .text = ellipsis, .size = sz };
    if (best > 0) @memcpy(out[0..best], s[0..best]);
    @memcpy(out[best..][0..ellipsis.len], ellipsis);
    return .{ .text = out, .size = sz };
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
