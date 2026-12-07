//! Pure, freestanding single-line UTF-8 text editing state machine (`TextEdit`).
//! Zero libc, zero OS, zero rendering dependencies (`wasm32-freestanding` safe).
const std = @import("std");

pub const TextEdit = struct {
    buf: std.ArrayList(u8) = .empty,
    /// Caret byte offset (always on a valid UTF-8 codepoint boundary).
    cursor: usize = 0,
    /// Selection anchor byte offset (`anchor == cursor` means no selection).
    anchor: usize = 0,
    /// Maximum UTF-8 byte length accepted by `setText` / `insertText`.
    max_bytes: usize = 4096,

    pub fn deinit(self: *TextEdit, allocator: std.mem.Allocator) void {
        self.buf.deinit(allocator);
        self.cursor = 0;
        self.anchor = 0;
    }

    pub fn text(self: *const TextEdit) []const u8 {
        return self.buf.items;
    }

    pub fn len(self: *const TextEdit) usize {
        return self.buf.items.len;
    }

    pub fn hasSelection(self: *const TextEdit) bool {
        return self.cursor != self.anchor;
    }

    pub const Range = struct { start: usize, end: usize };

    pub fn selectedRange(self: *const TextEdit) Range {
        return .{
            .start = @min(self.cursor, self.anchor),
            .end = @max(self.cursor, self.anchor),
        };
    }

    pub fn selectedText(self: *const TextEdit) []const u8 {
        const r = self.selectedRange();
        return self.buf.items[r.start..r.end];
    }

    pub fn clear(self: *TextEdit) void {
        self.buf.clearRetainingCapacity();
        self.cursor = 0;
        self.anchor = 0;
    }

    pub fn setText(self: *TextEdit, allocator: std.mem.Allocator, value: []const u8) !void {
        self.clear();
        _ = try self.insertText(allocator, value);
    }

    pub fn selectAll(self: *TextEdit) void {
        self.anchor = 0;
        self.cursor = self.buf.items.len;
    }

    pub fn collapseSelection(self: *TextEdit, to_end: bool) void {
        const r = self.selectedRange();
        self.cursor = if (to_end) r.end else r.start;
        self.anchor = self.cursor;
    }

    pub fn setCursorByte(self: *TextEdit, byte_idx: usize, extend_selection: bool) void {
        const clamped = snapToBoundary(self.buf.items, @min(byte_idx, self.buf.items.len));
        self.cursor = clamped;
        if (!extend_selection) self.anchor = clamped;
    }

    /// Inserts UTF-8 text at the cursor (replacing any active selection).
    /// Strips NUL, CR, LF, and ASCII control characters for single-line safety and never
    /// splits a multi-byte UTF-8 codepoint when hitting `max_bytes`.
    /// Returns `true` if the buffer content changed.
    pub fn insertText(self: *TextEdit, allocator: std.mem.Allocator, raw: []const u8) !bool {
        var changed = self.deleteSelection();

        var sanitized: std.ArrayList(u8) = .empty;
        defer sanitized.deinit(allocator);

        const room = if (self.max_bytes > self.buf.items.len) self.max_bytes - self.buf.items.len else 0;
        if (room == 0) return changed;

        var i: usize = 0;
        while (i < raw.len) {
            const seq_len = std.unicode.utf8ByteSequenceLength(raw[i]) catch {
                i += 1;
                continue;
            };
            if (i + seq_len > raw.len) break;
            const seq = raw[i .. i + seq_len];
            i += seq_len;
            if (seq_len == 1) {
                const b = seq[0];
                if (b < 0x20 or b == 0x7f) continue;
            } else {
                _ = std.unicode.utf8Decode(seq) catch continue;
            }
            if (sanitized.items.len + seq.len > room) break;
            try sanitized.appendSlice(allocator, seq);
        }

        if (sanitized.items.len == 0) return changed;
        try self.buf.insertSlice(allocator, self.cursor, sanitized.items);
        self.cursor += sanitized.items.len;
        self.anchor = self.cursor;
        changed = true;
        return changed;
    }

    pub fn deleteSelection(self: *TextEdit) bool {
        if (!self.hasSelection()) return false;
        const r = self.selectedRange();
        const del_len = r.end - r.start;
        const tail_len = self.buf.items.len - r.end;
        if (tail_len > 0) {
            std.mem.copyForwards(u8, self.buf.items[r.start .. r.start + tail_len], self.buf.items[r.end..]);
        }
        self.buf.items.len -= del_len;
        self.cursor = r.start;
        self.anchor = r.start;
        return true;
    }

    pub fn backspace(self: *TextEdit) bool {
        if (self.deleteSelection()) return true;
        if (self.cursor == 0) return false;
        const prev = prevCharBoundary(self.buf.items, self.cursor);
        self.anchor = self.cursor;
        self.cursor = prev;
        return self.deleteSelection();
    }

    pub fn deleteForward(self: *TextEdit) bool {
        if (self.deleteSelection()) return true;
        if (self.cursor >= self.buf.items.len) return false;
        const next = nextCharBoundary(self.buf.items, self.cursor);
        self.anchor = self.cursor;
        self.cursor = next;
        return self.deleteSelection();
    }

    pub fn deleteWordBackward(self: *TextEdit) bool {
        if (self.deleteSelection()) return true;
        if (self.cursor == 0) return false;
        self.anchor = self.cursor;
        self.cursor = prevWordBoundary(self.buf.items, self.cursor);
        return self.deleteSelection();
    }

    pub fn deleteWordForward(self: *TextEdit) bool {
        if (self.deleteSelection()) return true;
        if (self.cursor >= self.buf.items.len) return false;
        self.anchor = self.cursor;
        self.cursor = nextWordBoundary(self.buf.items, self.cursor);
        return self.deleteSelection();
    }

    pub fn killToLineStart(self: *TextEdit) bool {
        if (self.cursor == 0 and self.anchor == 0) return false;
        self.anchor = self.cursor;
        self.cursor = 0;
        return self.deleteSelection();
    }

    pub fn killToLineEnd(self: *TextEdit) bool {
        if (self.cursor >= self.buf.items.len and self.anchor >= self.buf.items.len) return false;
        self.anchor = self.cursor;
        self.cursor = self.buf.items.len;
        return self.deleteSelection();
    }

    pub fn moveLeft(self: *TextEdit, extend_selection: bool) void {
        if (!extend_selection and self.hasSelection()) {
            self.collapseSelection(false);
            return;
        }
        self.cursor = prevCharBoundary(self.buf.items, self.cursor);
        if (!extend_selection) self.anchor = self.cursor;
    }

    pub fn moveRight(self: *TextEdit, extend_selection: bool) void {
        if (!extend_selection and self.hasSelection()) {
            self.collapseSelection(true);
            return;
        }
        self.cursor = nextCharBoundary(self.buf.items, self.cursor);
        if (!extend_selection) self.anchor = self.cursor;
    }

    pub fn moveWordLeft(self: *TextEdit, extend_selection: bool) void {
        self.cursor = prevWordBoundary(self.buf.items, self.cursor);
        if (!extend_selection) self.anchor = self.cursor;
    }

    pub fn moveWordRight(self: *TextEdit, extend_selection: bool) void {
        self.cursor = nextWordBoundary(self.buf.items, self.cursor);
        if (!extend_selection) self.anchor = self.cursor;
    }

    pub fn moveHome(self: *TextEdit, extend_selection: bool) void {
        self.cursor = 0;
        if (!extend_selection) self.anchor = 0;
    }

    pub fn moveEnd(self: *TextEdit, extend_selection: bool) void {
        self.cursor = self.buf.items.len;
        if (!extend_selection) self.anchor = self.cursor;
    }
};

fn isUtf8Continuation(b: u8) bool {
    return (b & 0b1100_0000) == 0b1000_0000;
}

fn snapToBoundary(s: []const u8, idx: usize) usize {
    var i = @min(idx, s.len);
    while (i > 0 and i < s.len and isUtf8Continuation(s[i])) : (i -= 1) {}
    return i;
}

pub fn prevCharBoundary(s: []const u8, idx: usize) usize {
    if (idx == 0) return 0;
    var i = @min(idx, s.len) - 1;
    while (i > 0 and isUtf8Continuation(s[i])) : (i -= 1) {}
    return i;
}

pub fn nextCharBoundary(s: []const u8, idx: usize) usize {
    if (idx >= s.len) return s.len;
    var i = idx + 1;
    while (i < s.len and isUtf8Continuation(s[i])) : (i += 1) {}
    return i;
}

fn isWordByte(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= '0' and b <= '9') or b == '_' or b >= 0x80;
}

pub fn prevWordBoundary(s: []const u8, idx: usize) usize {
    var i = @min(idx, s.len);
    while (i > 0) {
        const p = prevCharBoundary(s, i);
        if (isWordByte(s[p])) break;
        i = p;
    }
    while (i > 0) {
        const p = prevCharBoundary(s, i);
        if (!isWordByte(s[p])) break;
        i = p;
    }
    return i;
}

pub fn nextWordBoundary(s: []const u8, idx: usize) usize {
    var i = @min(idx, s.len);
    while (i < s.len and !isWordByte(s[i])) : (i = nextCharBoundary(s, i)) {}
    while (i < s.len and isWordByte(s[i])) : (i = nextCharBoundary(s, i)) {}
    return i;
}

test "TextEdit handles UTF-8 editing, selection replacement, word jumps, and max_bytes" {
    var ed = TextEdit{ .max_bytes = 32 };
    defer ed.deinit(std.testing.allocator);

    try std.testing.expect(try ed.insertText(std.testing.allocator, "café\nworld"));
    // Newline stripped for single-line safety
    try std.testing.expectEqualStrings("caféworld", ed.text());

    ed.moveWordLeft(false);
    try std.testing.expectEqual(@as(usize, 0), ed.cursor);

    ed.moveRight(false); // c
    ed.moveRight(false); // a
    ed.moveRight(false); // f
    ed.moveRight(false); // é (2 bytes!)
    try std.testing.expectEqual(@as(usize, 5), ed.cursor);
    try std.testing.expect(try ed.insertText(std.testing.allocator, " "));
    try std.testing.expectEqualStrings("café world", ed.text());

    // Select "world" and replace it
    ed.moveWordRight(true);
    try std.testing.expectEqualStrings("world", ed.selectedText());
    try std.testing.expect(try ed.insertText(std.testing.allocator, "kiln"));
    try std.testing.expectEqualStrings("café kiln", ed.text());

    // Backspace deletes a full multi-byte codepoint cleanly
    ed.moveWordLeft(false);
    try std.testing.expect(ed.backspace()); // space
    try std.testing.expect(ed.backspace()); // é
    try std.testing.expectEqualStrings("cafkiln", ed.text());

    // Delete word forward + kill line
    try std.testing.expect(ed.deleteWordForward());
    try std.testing.expectEqualStrings("caf", ed.text());
    try std.testing.expect(ed.killToLineStart());
    try std.testing.expectEqualStrings("", ed.text());

    // max_bytes never splits a multi-byte UTF-8 sequence
    ed.max_bytes = 3;
    try std.testing.expect(try ed.insertText(std.testing.allocator, "éé"));
    try std.testing.expectEqualStrings("é", ed.text());
}
