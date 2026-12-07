//! Pure, freestanding list highlight/selection navigation state machine (`ListNav`).
const std = @import("std");

pub const ListNav = struct {
    count: usize = 0,
    active: ?usize = null,
    selected: ?usize = null,
    wrap: bool = false,

    pub fn setCount(self: *ListNav, count: usize) void {
        self.count = count;
        if (count == 0) {
            self.active = null;
            self.selected = null;
            return;
        }
        if (self.active) |a| if (a >= count) {
            self.active = count - 1;
        };
        if (self.selected) |s| if (s >= count) {
            self.selected = count - 1;
        };
    }

    pub fn first(self: *ListNav) bool {
        if (self.count == 0) return false;
        const prev = self.active;
        self.active = 0;
        return prev != self.active;
    }

    pub fn last(self: *ListNav) bool {
        if (self.count == 0) return false;
        const prev = self.active;
        self.active = self.count - 1;
        return prev != self.active;
    }

    pub fn activate(self: *ListNav, index: usize) bool {
        if (index >= self.count) return false;
        const prev = self.active;
        self.active = index;
        return prev != self.active;
    }

    pub fn move(self: *ListNav, delta: i32) bool {
        if (self.count == 0 or delta == 0) return false;
        const prev = self.active;
        const n: i64 = @intCast(self.count);
        const cur: i64 = if (self.active) |a|
            @intCast(a)
        else if (delta > 0)
            -1
        else
            n;

        const raw = cur + @as(i64, delta);
        const next_idx: usize = if (self.wrap)
            @intCast(@mod(raw, n))
        else
            @intCast(std.math.clamp(raw, 0, n - 1));
        self.active = next_idx;
        return prev != self.active;
    }

    pub fn page(self: *ListNav, page_size: usize, down: bool) bool {
        const step: i32 = @intCast(@max(1, @min(page_size, std.math.maxInt(i32))));
        return self.move(if (down) step else -step);
    }

    pub fn commitActive(self: *ListNav) ?usize {
        if (self.active) |a| {
            self.selected = a;
            return a;
        }
        return null;
    }

    /// Case-insensitive ASCII prefix match starting after `active` (wrapping around).
    /// Updates `active` and returns the matched index if found.
    pub fn typeahead(self: *ListNav, labels: []const []const u8, prefix: []const u8) ?usize {
        if (labels.len == 0 or prefix.len == 0) return null;
        self.setCount(labels.len);
        const start = if (self.active) |a| (a + 1) % labels.len else 0;
        for (0..labels.len) |offset| {
            const idx = (start + offset) % labels.len;
            if (startsWithAsciiIgnoreCase(labels[idx], prefix)) {
                self.active = idx;
                return idx;
            }
        }
        return null;
    }
};

fn startsWithAsciiIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (haystack.len < prefix.len) return false;
    for (haystack[0..prefix.len], prefix) |a, b| {
        if (std.ascii.toLower(a) != std.ascii.toLower(b)) return false;
    }
    return true;
}

test "ListNav moves with clamp/wrap, pages, commits, and supports typeahead" {
    var nav = ListNav{ .wrap = true };
    const labels = [_][]const u8{ "Alpha", "Beta", "Gamma", "Garage" };
    nav.setCount(labels.len);

    try std.testing.expect(nav.move(1));
    try std.testing.expectEqual(@as(?usize, 0), nav.active);
    try std.testing.expect(nav.move(-1));
    try std.testing.expectEqual(@as(?usize, 3), nav.active);
    try std.testing.expectEqual(@as(?usize, 3), nav.commitActive());
    try std.testing.expectEqual(@as(?usize, 3), nav.selected);

    // Typeahead wraps around and advances through matching prefixes
    try std.testing.expectEqual(@as(?usize, 2), nav.typeahead(&labels, "ga"));
    try std.testing.expectEqual(@as(?usize, 3), nav.typeahead(&labels, "ga"));

    // Shrinking count clamps safely
    nav.setCount(2);
    try std.testing.expectEqual(@as(?usize, 1), nav.active);
    try std.testing.expectEqual(@as(?usize, 1), nav.selected);
}
