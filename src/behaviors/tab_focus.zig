//! Opt-in linear Tab / Shift+Tab focus ring (`TabFocusOrder`).
//!
//! Apps own focus state and focus policy (e.g. spatial 2D D-pad navigation vs. desktop Tab
//! rings). This module provides pure, zero-allocation Tab cycling over an ordered slice of
//! focusable item descriptors, honoring modal occlusion barriers and optional `tab_index`.
const std = @import("std");

pub const FocusItem = struct {
    id: []const u8,
    focusable: bool = true,
    disabled: bool = false,
    /// When `true`, establishes a modal occlusion barrier: items declared before the
    /// last active `modal` entry are skipped by Tab cycling.
    modal: bool = false,
    /// Optional explicit tab order (`0` = document order; positive values sort before `0`
    /// in ascending order, matching HTML tabindex semantics; `< 0` = programmatically
    /// focusable only, skipped by Tab).
    tab_index: i16 = 0,
};

pub const TabFocusOrder = struct {
    /// Returns the starting slice index after the last active modal barrier (`0` if none).
    pub fn modalFloor(items: []const FocusItem) usize {
        var i: usize = items.len;
        while (i > 0) {
            i -= 1;
            if (items[i].modal) return i;
        }
        return 0;
    }

    fn isTabbable(item: FocusItem) bool {
        return item.focusable and !item.disabled and item.tab_index >= 0 and item.id.len > 0;
    }

    fn sortKeyLess(items: []const FocusItem, a: usize, b: usize) bool {
        const ta = items[a].tab_index;
        const tb = items[b].tab_index;
        if (ta == tb) return a < b;
        // Positive tab_index values come before 0, in ascending numeric order.
        if (ta > 0 and tb == 0) return true;
        if (ta == 0 and tb > 0) return false;
        return ta < tb;
    }

    /// Returns the first tabbable item ID within the active modal layer (or `null` if none).
    pub fn first(items: []const FocusItem) ?[]const u8 {
        const floor = modalFloor(items);
        var best: ?usize = null;
        for (floor..items.len) |i| {
            if (!isTabbable(items[i])) continue;
            if (best == null or sortKeyLess(items, i, best.?)) best = i;
        }
        return if (best) |idx| items[idx].id else null;
    }

    /// Returns the last tabbable item ID within the active modal layer (or `null` if none).
    pub fn last(items: []const FocusItem) ?[]const u8 {
        const floor = modalFloor(items);
        var best: ?usize = null;
        for (floor..items.len) |i| {
            if (!isTabbable(items[i])) continue;
            if (best == null or sortKeyLess(items, best.?, i)) best = i;
        }
        return if (best) |idx| items[idx].id else null;
    }

    /// Advances focus forward (`reverse = false`) or backward (`reverse = true`) from
    /// `current_id`, wrapping cleanly around the active modal layer. Zero allocations.
    pub fn step(items: []const FocusItem, current_id: ?[]const u8, reverse: bool) ?[]const u8 {
        const floor = modalFloor(items);
        var current_idx: ?usize = null;
        if (current_id) |cid| {
            for (floor..items.len) |i| {
                if (isTabbable(items[i]) and std.mem.eql(u8, items[i].id, cid)) {
                    current_idx = i;
                    break;
                }
            }
        }
        const cur = current_idx orelse return if (reverse) last(items) else first(items);

        var candidate: ?usize = null;
        for (floor..items.len) |i| {
            if (i == cur or !isTabbable(items[i])) continue;
            if (!reverse) {
                // Smallest item strictly greater than `cur`
                if (sortKeyLess(items, cur, i)) {
                    if (candidate == null or sortKeyLess(items, i, candidate.?)) candidate = i;
                }
            } else {
                // Largest item strictly less than `cur`
                if (sortKeyLess(items, i, cur)) {
                    if (candidate == null or sortKeyLess(items, candidate.?, i)) candidate = i;
                }
            }
        }
        if (candidate) |idx| return items[idx].id;
        // Wrap around
        return if (reverse) last(items) else first(items);
    }
};

test "TabFocusOrder cycles forward/backward, honors modal barrier and tab_index" {
    const items = [_]FocusItem{
        .{ .id = "bg.btn" },
        .{ .id = "modal.panel", .focusable = false, .modal = true },
        .{ .id = "dlg.cancel" },
        .{ .id = "dlg.disabled", .disabled = true },
        .{ .id = "dlg.skip", .tab_index = -1 },
        .{ .id = "dlg.input", .tab_index = 1 },
        .{ .id = "dlg.confirm" },
    };

    // Modal barrier excludes bg.btn; tab_index=1 ("dlg.input") comes first
    try std.testing.expectEqualStrings("dlg.input", TabFocusOrder.first(&items).?);
    try std.testing.expectEqualStrings("dlg.confirm", TabFocusOrder.last(&items).?);

    try std.testing.expectEqualStrings("dlg.input", TabFocusOrder.step(&items, null, false).?);
    try std.testing.expectEqualStrings("dlg.cancel", TabFocusOrder.step(&items, "dlg.input", false).?);
    try std.testing.expectEqualStrings("dlg.confirm", TabFocusOrder.step(&items, "dlg.cancel", false).?);
    try std.testing.expectEqualStrings("dlg.input", TabFocusOrder.step(&items, "dlg.confirm", false).?);

    // Reverse wraps back to last
    try std.testing.expectEqualStrings("dlg.confirm", TabFocusOrder.step(&items, "dlg.input", true).?);
    try std.testing.expectEqualStrings("dlg.cancel", TabFocusOrder.step(&items, "dlg.confirm", true).?);
    // Focus trapped inside modal even if current_id belonged to background
    try std.testing.expectEqualStrings("dlg.input", TabFocusOrder.step(&items, "bg.btn", false).?);
}
