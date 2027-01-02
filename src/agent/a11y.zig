//! Opt-in projection of `SemanticTree` snapshots into an OS accessibility tree.
//!
//! `A11yTree.sync()` copies each resolved semantic tree into a stable-ID snapshot and returns the
//! difference as `A11yEvent`s. Hosts consume those directly or hand them to a `PlatformBackend`.
//!
//! Scope:
//! - Kiln never owns focus or the event loop. Assistive-technology requests come back as
//!   `A11yActionRequest`s, which the host polls and turns into its own callbacks
//!   (`A11yTree.semanticAction()`).
//! - The bundled bridges map the tree to each platform's vocabulary. They do not register objects
//!   with the OS: the host exports the AT-SPI2 D-Bus objects, `NSAccessibilityElement`s, or UIA
//!   providers, and answers queries from the bridge's records.
//! - Nothing here is linked at build time. AppKit and libdbus are only looked up with `dlopen`.
//!
//! Privacy: `.hidden` nodes never enter the tree, and their children attach to the nearest exposed
//! ancestor. `.secret` nodes keep their name and role but expose only the redaction marker.
//!
//! Single-threaded: call every method on the thread that owns the `SemanticTree`.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const semantics = kiln.layout.semantics;
const SemanticAction = kiln.headless.session.SemanticAction;
const Allocator = std.mem.Allocator;
const Bounds = semantics.Bounds;

/// `parent_node_id` of top-level nodes: the host window itself.
pub const ROOT_NODE_ID: u64 = 0;
/// Actions a bridge holds between `pollAction()` calls before rejecting more.
pub const MAX_PENDING_ACTIONS: usize = 64;

const NONE: u32 = std.math.maxInt(u32);
/// Bounds the climb through `.hidden` parents, which callers may declare in a cycle.
const MAX_HIDDEN_PARENT_HOPS: usize = 64;

/// Platform-neutral accessibility role.
pub const A11yRole = enum(u8) {
    generic,
    button,
    slider,
    check_box,
    text_field,
    tab,
    list,
    list_item,
    grid,
    link,
    image,
    progress_bar,
    canvas,
    dialog,
    panel,
    static_text,

    /// Unnamed future `semantics.Role` values map to `.generic`.
    pub fn fromSemantic(role: semantics.Role) A11yRole {
        return switch (role) {
            .button => .button,
            .slider => .slider,
            .toggle => .check_box,
            .input => .text_field,
            .tab => .tab,
            .list => .list,
            .list_item => .list_item,
            .grid => .grid,
            .link => .link,
            .image => .image,
            .progress => .progress_bar,
            .viewport => .canvas,
            .dialog => .dialog,
            .panel => .panel,
            .text => .static_text,
            else => .generic,
        };
    }
};

pub const A11yNode = struct {
    /// Wyhash of `id`, stable across frames and runs, never `ROOT_NODE_ID`. Later nodes repeating
    /// an `id` are rehashed by occurrence, so they are stable only while their order is.
    node_id: u64,
    id: []const u8,
    parent_node_id: u64,
    role: A11yRole,
    name: []const u8,
    /// `semantics.REDACTED_VALUE` when `secret`.
    value: []const u8,
    /// `window_origin + logical_bounds * dpr`, top-left origin.
    bounds: Bounds,
    /// Unclipped bounds in Kiln logical coordinates.
    logical_bounds: Bounds,
    visible: bool,
    /// Behind an open modal: on screen, but not interactive.
    occluded: bool,
    /// True for at most one node.
    focused: bool,
    disabled: bool,
    modal: bool,
    secret: bool,
    checked: ?bool,
    selected: ?bool,
    value_min: ?f64,
    value_max: ?f64,
    value_now: ?f64,
    actions: semantics.ActionFlags,
    child_ids: []const u64,
};

/// What differs in a `state_changed` event.
pub const StateDelta = packed struct(u16) {
    name: bool = false,
    role: bool = false,
    visible: bool = false,
    occluded: bool = false,
    disabled: bool = false,
    modal: bool = false,
    secret: bool = false,
    checked: bool = false,
    selected: bool = false,
    actions: bool = false,
    _pad: u6 = 0,

    pub fn any(self: StateDelta) bool {
        return @as(u16, @bitCast(self)) != 0;
    }
};

/// Fields that changed on a surviving node's value or numeric range.
pub const ValueDelta = packed struct(u8) {
    value: bool = false,
    value_min: bool = false,
    value_max: bool = false,
    value_now: bool = false,
    _pad: u4 = 0,

    pub fn any(self: ValueDelta) bool {
        return @as(u8, @bitCast(self)) != 0;
    }
};

/// One difference between two `A11yTree.sync()` calls, delivered in declaration order except that
/// `focus_changed` is always last. Look nodes up with `A11yTree.findByNodeId()`.
pub const A11yEvent = union(enum) {
    pub const Link = struct {
        node_id: u64,
        parent_node_id: u64,
        /// Position among its siblings (for removals, its former position).
        index: u32,
    };
    pub const Focus = struct { previous: ?u64, current: ?u64 };
    pub const State = struct { node_id: u64, changed: StateDelta };
    pub const Value = struct { node_id: u64, changed: ValueDelta = .{} };

    /// First sync, or a surviving node changed parent or sibling order: re-read every
    /// `parent_node_id` and `child_ids`. Later events in the same batch still apply.
    tree_rebuilt: struct { node_count: usize },
    node_removed: Link,
    node_added: Link,
    state_changed: State,
    /// `value`, `value_min`, `value_max`, or `value_now` changed. Never sent for a `secret` node
    /// whose protected value changed.
    value_changed: Value,
    bounds_changed: struct { node_id: u64 },
    focus_changed: Focus,
};

/// Assistive-technology request for the host to carry out (or ignore).
pub const A11yActionRequest = union(enum) {
    pub const SetValue = struct { node_id: u64, value: []const u8 };

    press: u64,
    focus: u64,
    set_value: SetValue,
    increment: u64,
    decrement: u64,
    scroll_into_view: u64,

    pub fn nodeId(self: A11yActionRequest) u64 {
        return switch (self) {
            .set_value => |s| s.node_id,
            inline else => |id| id,
        };
    }
};

pub const A11yActionError = error{ UnknownNode, NodeDisabled, NodeOccluded, UnsupportedAction, InvalidValue };

fn hashId(seed: u64, id: []const u8) u64 {
    const h = std.hash.Wyhash.hash(seed, id);
    return if (h == ROOT_NODE_ID) 1 else h;
}

/// `node_id` of the first node carrying semantic `id`.
pub fn nodeIdFor(id: []const u8) u64 {
    return hashId(0, id);
}

fn finite(v: ?f64) ?f64 {
    const x = v orelse return null;
    return if (std.math.isFinite(x)) x else null;
}

fn finiteBounds(b: Bounds) Bounds {
    var out = b;
    inline for (.{ "x", "y", "w", "h" }) |f| {
        if (!std.math.isFinite(@field(out, f))) @field(out, f) = 0;
    }
    return out;
}

const Transform = struct {
    origin_x: f32,
    origin_y: f32,
    dpr: f32,

    fn apply(self: Transform, b: Bounds) Bounds {
        return finiteBounds(.{
            .x = self.origin_x + b.x * self.dpr,
            .y = self.origin_y + b.y * self.dpr,
            .w = b.w * self.dpr,
            .h = b.h * self.dpr,
        });
    }
};

/// One projected frame. Everything it references lives in `arena`.
const Snapshot = struct {
    arena: std.heap.ArenaAllocator,
    nodes: []A11yNode = &.{},
    /// Sibling position per node.
    positions: []u32 = &.{},
    root_ids: []const u64 = &.{},
    index: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    focus: ?u64 = null,
    truncated: bool = false,

    const IdRef = struct { sem: u32, node: u32 };
    const IdMap = std.StringHashMapUnmanaged(IdRef);

    fn reset(self: *Snapshot) void {
        _ = self.arena.reset(.retain_capacity);
        self.* = .{ .arena = self.arena };
    }

    fn get(self: *const Snapshot, node_id: u64) ?*const A11yNode {
        const i = self.index.get(node_id) orelse return null;
        return &self.nodes[i];
    }

    fn childrenOf(self: *const Snapshot, slot: usize) []const u64 {
        return if (slot < self.nodes.len) self.nodes[slot].child_ids else self.root_ids;
    }

    fn build(self: *Snapshot, sem: *const semantics.SemanticTree, t: Transform) Allocator.Error!void {
        const a = self.arena.allocator();
        const src = sem.nodes.items;
        var count: usize = 0;
        for (src) |n| count += @intFromBool(n.privacy != .hidden);

        self.truncated = sem.truncated;
        self.nodes = try a.alloc(A11yNode, count);
        try self.index.ensureTotalCapacity(a, @intCast(count));
        const sources = try a.alloc(u32, count);
        var ids: IdMap = .empty;
        try ids.ensureTotalCapacity(a, @intCast(src.len));
        var repeats: std.AutoHashMapUnmanaged(u64, u64) = .empty;

        var out: u32 = 0;
        for (src, 0..) |*n, sem_idx| {
            const hidden = n.privacy == .hidden;
            const ref = IdRef{ .sem = @intCast(sem_idx), .node = if (hidden) NONE else out };
            const gop = ids.getOrPutAssumeCapacity(n.id);
            // An exposed node wins over a hidden one sharing its id.
            if (!gop.found_existing or (gop.value_ptr.node == NONE and !hidden)) gop.value_ptr.* = ref;
            if (hidden) continue;
            self.nodes[out] = try projectNode(a, n, t);
            self.nodes[out].node_id = try self.claimNodeId(a, &repeats, n.id, out);
            sources[out] = @intCast(sem_idx);
            out += 1;
        }
        const parents = try a.alloc(u32, count);
        for (parents, sources, 0..) |*p, s, i| p.* = exposedParent(src, &ids, src[s].parent_id, @intCast(i));
        try self.linkTree(a, parents);
        self.resolveFocus(sem, sources);
    }

    fn claimNodeId(self: *Snapshot, a: Allocator, repeats: *std.AutoHashMapUnmanaged(u64, u64), id: []const u8, out: u32) Allocator.Error!u64 {
        const base = hashId(0, id);
        const first = self.index.getOrPutAssumeCapacity(base);
        if (!first.found_existing) {
            first.value_ptr.* = out;
            return base;
        }
        const next = try repeats.getOrPutValue(a, base, 1);
        while (true) {
            const candidate = hashId(next.value_ptr.*, id);
            next.value_ptr.* += 1;
            const gop = self.index.getOrPutAssumeCapacity(candidate);
            if (gop.found_existing) continue;
            gop.value_ptr.* = out;
            return candidate;
        }
    }

    /// Index of the closest exposed ancestor of `self_idx`, or `NONE` for the window root.
    fn exposedParent(src: []const semantics.ResolvedNode, ids: *const IdMap, parent_id: ?[]const u8, self_idx: u32) u32 {
        var parent = parent_id orelse return NONE;
        for (0..MAX_HIDDEN_PARENT_HOPS) |_| {
            const ref = ids.get(parent) orelse return NONE;
            if (ref.node != NONE) return if (ref.node == self_idx) NONE else ref.node;
            parent = src[ref.sem].parent_id orelse return NONE;
        }
        return NONE;
    }

    /// Detaches one node of every parent cycle, so each node is reachable from the root once.
    fn breakCycles(parents: []u32, state: []u8) void {
        const UNSEEN = 0;
        const ON_PATH = 1;
        const DONE = 2;
        @memset(state, UNSEEN);
        for (0..parents.len) |start| {
            var cur: u32 = @intCast(start);
            while (cur != NONE and state[cur] == UNSEEN) {
                state[cur] = ON_PATH;
                const next = parents[cur];
                if (next != NONE and state[next] == ON_PATH) parents[cur] = NONE;
                cur = parents[cur];
            }
            cur = @intCast(start);
            while (cur != NONE and state[cur] == ON_PATH) : (cur = parents[cur]) state[cur] = DONE;
        }
    }

    fn linkTree(self: *Snapshot, a: Allocator, parents: []u32) Allocator.Error!void {
        const n = self.nodes.len;
        breakCycles(parents, try a.alloc(u8, n));
        self.positions = try a.alloc(u32, n);
        const child_ids = try a.alloc(u64, n);
        // Slot `n` holds the top-level nodes.
        const starts = try a.alloc(u32, n + 1);
        const counts = try a.alloc(u32, n + 1);
        @memset(counts, 0);
        for (parents, self.positions) |p, *pos| {
            const slot = if (p == NONE) n else p;
            pos.* = counts[slot];
            counts[slot] += 1;
        }
        var offset: u32 = 0;
        for (starts, counts) |*start, c| {
            start.* = offset;
            offset += c;
        }
        for (self.nodes, parents, self.positions, 0..) |*node, p, pos, i| {
            child_ids[starts[if (p == NONE) n else p] + pos] = node.node_id;
            node.parent_node_id = if (p == NONE) ROOT_NODE_ID else self.nodes[p].node_id;
            node.child_ids = child_ids[starts[i]..][0..counts[i]];
        }
        self.root_ids = child_ids[starts[n]..][0..counts[n]];
    }

    /// Kiln tracks focus by `id`; among repeated ids the last focused node owns it.
    fn resolveFocus(self: *Snapshot, sem: *const semantics.SemanticTree, sources: []const u32) void {
        const focus_id = sem.publicFocusId() orelse return;
        var i = self.nodes.len;
        while (i > 0) {
            i -= 1;
            if (!sem.nodes.items[sources[i]].focused or !std.mem.eql(u8, self.nodes[i].id, focus_id)) continue;
            self.nodes[i].focused = true;
            self.focus = self.nodes[i].node_id;
            return;
        }
    }
};

fn projectNode(a: Allocator, n: *const semantics.ResolvedNode, t: Transform) Allocator.Error!A11yNode {
    const secret = n.privacy != .public;
    return .{
        .node_id = undefined,
        .id = try a.dupe(u8, n.id),
        .parent_node_id = ROOT_NODE_ID,
        .role = .fromSemantic(n.role),
        .name = try a.dupe(u8, n.label),
        .value = if (secret) semantics.REDACTED_VALUE else try a.dupe(u8, n.value),
        .bounds = t.apply(n.bounds),
        .logical_bounds = finiteBounds(n.bounds),
        .visible = n.visible,
        .occluded = n.occluded,
        .focused = false,
        .disabled = n.disabled,
        .modal = n.modal,
        .secret = secret,
        .checked = if (secret) null else n.checked,
        .selected = if (secret) null else n.selected,
        .value_min = if (secret) null else finite(n.value_min),
        .value_max = if (secret) null else finite(n.value_max),
        .value_now = if (secret) null else finite(n.value_now),
        .actions = n.actions,
        .child_ids = &.{},
    };
}

fn stateDelta(old: *const A11yNode, new: *const A11yNode) StateDelta {
    var delta = StateDelta{ .name = !std.mem.eql(u8, old.name, new.name) };
    inline for (.{ "role", "visible", "occluded", "disabled", "modal", "secret", "checked", "selected", "actions" }) |f| {
        @field(delta, f) = !std.meta.eql(@field(old, f), @field(new, f));
    }
    return delta;
}

fn valueDelta(old: *const A11yNode, new: *const A11yNode) ValueDelta {
    return .{
        .value = !std.mem.eql(u8, old.value, new.value),
        .value_min = !std.meta.eql(old.value_min, new.value_min),
        .value_max = !std.meta.eql(old.value_max, new.value_max),
        .value_now = !std.meta.eql(old.value_now, new.value_now),
    };
}

const Diff = struct {
    old: *const Snapshot,
    new: *const Snapshot,
    allocator: Allocator,
    events: std.ArrayList(A11yEvent) = .empty,

    fn emit(self: *Diff, ev: A11yEvent) Allocator.Error!void {
        try self.events.append(self.allocator, ev);
    }

    fn run(self: *Diff, first_sync: bool) Allocator.Error![]const A11yEvent {
        if (first_sync or self.restructured()) try self.emit(.{ .tree_rebuilt = .{ .node_count = self.new.nodes.len } });
        if (!first_sync) try self.nodeEvents();
        if (!std.meta.eql(self.old.focus, self.new.focus)) {
            try self.emit(.{ .focus_changed = .{ .previous = self.old.focus, .current = self.new.focus } });
        }
        return self.events.items;
    }

    fn nodeEvents(self: *Diff) Allocator.Error!void {
        for (self.old.nodes, self.old.positions) |*n, pos| {
            if (self.new.index.contains(n.node_id)) continue;
            try self.emit(.{ .node_removed = .{ .node_id = n.node_id, .parent_node_id = n.parent_node_id, .index = pos } });
        }
        for (self.new.nodes, self.new.positions) |*n, pos| {
            if (self.old.index.contains(n.node_id)) continue;
            try self.emit(.{ .node_added = .{ .node_id = n.node_id, .parent_node_id = n.parent_node_id, .index = pos } });
        }
        for (self.new.nodes) |*n| {
            const prev = self.old.get(n.node_id) orelse continue;
            const delta = stateDelta(prev, n);
            if (delta.any()) try self.emit(.{ .state_changed = .{ .node_id = n.node_id, .changed = delta } });
            const vdelta = valueDelta(prev, n);
            if (vdelta.any()) try self.emit(.{ .value_changed = .{ .node_id = n.node_id, .changed = vdelta } });
            if (!std.meta.eql(prev.bounds, n.bounds) or !std.meta.eql(prev.logical_bounds, n.logical_bounds)) {
                try self.emit(.{ .bounds_changed = .{ .node_id = n.node_id } });
            }
        }
    }

    /// True if a node present in both snapshots changed parent or moved past a surviving sibling.
    fn restructured(self: *const Diff) bool {
        for (0..self.new.nodes.len + 1) |slot| {
            var last: u32 = 0;
            for (self.new.childrenOf(slot)) |child| {
                const old_idx = self.old.index.get(child) orelse continue;
                const parent = if (slot < self.new.nodes.len) self.new.nodes[slot].node_id else ROOT_NODE_ID;
                if (self.old.nodes[old_idx].parent_node_id != parent) return true;
                const pos = self.old.positions[old_idx];
                if (pos < last) return true;
                last = pos;
            }
        }
        return false;
    }
};

/// Stateful projector. Node pointers, strings, and event slices stay valid until the next `sync()`.
pub const A11yTree = struct {
    front: Snapshot,
    back: Snapshot,
    /// Number of successful `sync()` calls.
    generation: u64 = 0,

    pub const SyncError = Allocator.Error || error{InvalidTransform};

    pub fn init(allocator: Allocator) A11yTree {
        return .{
            .front = .{ .arena = .init(allocator) },
            .back = .{ .arena = .init(allocator) },
        };
    }

    pub fn deinit(self: *A11yTree) void {
        self.front.arena.deinit();
        self.back.arena.deinit();
    }

    /// Projects a resolved `sem` (after `resolve()` and any viewport `describe` hooks) and returns
    /// what changed since the previous call; an unchanged tree returns no events. On error the
    /// previous snapshot is kept.
    ///
    /// `bounds` become `window_origin + logical * dpr`. Pass the client area's top-left corner in
    /// the units the platform reports: physical pixels with the real `dpr` for AT-SPI2 and UIA, or
    /// points with `dpr = 1` on macOS.
    pub fn sync(self: *A11yTree, sem: *const semantics.SemanticTree, window_origin_x: f32, window_origin_y: f32, dpr: f32) SyncError![]const A11yEvent {
        if (!std.math.isFinite(window_origin_x) or !std.math.isFinite(window_origin_y)) return error.InvalidTransform;
        if (!std.math.isFinite(dpr) or dpr <= 0) return error.InvalidTransform;
        self.back.reset();
        try self.back.build(sem, .{ .origin_x = window_origin_x, .origin_y = window_origin_y, .dpr = dpr });
        var diff = Diff{ .old = &self.front, .new = &self.back, .allocator = self.back.arena.allocator() };
        const events = try diff.run(self.generation == 0);
        std.mem.swap(Snapshot, &self.front, &self.back);
        self.generation += 1;
        return events;
    }

    /// Exposed nodes in semantic paint order. A parent may follow its children.
    pub fn nodes(self: *const A11yTree) []const A11yNode {
        return self.front.nodes;
    }

    /// `node_id`s of the top-level nodes.
    pub fn rootIds(self: *const A11yTree) []const u64 {
        return self.front.root_ids;
    }

    /// True if the source tree dropped nodes for lack of capacity, so this snapshot is incomplete.
    pub fn isTruncated(self: *const A11yTree) bool {
        return self.front.truncated;
    }

    pub fn findByNodeId(self: *const A11yTree, node_id: u64) ?*const A11yNode {
        return self.front.get(node_id);
    }

    /// First node carrying semantic `id`.
    pub fn findById(self: *const A11yTree, id: []const u8) ?*const A11yNode {
        if (self.front.get(nodeIdFor(id))) |n| if (std.mem.eql(u8, n.id, id)) return n;
        for (self.front.nodes) |*n| {
            if (std.mem.eql(u8, n.id, id)) return n;
        }
        return null;
    }

    /// The focused node, or `null` if nothing is focused or focus is on a `.hidden` node.
    pub fn focusNodeId(self: *const A11yTree) ?u64 {
        return self.front.focus;
    }

    /// Validates `request` against the current snapshot and translates it for the host's `on_action`
    /// callback, which stays free to refuse it:
    ///
    /// | Request | `SemanticAction` |
    /// |---|---|
    /// | `press` | `click` |
    /// | `focus` | `focus` |
    /// | `set_value` on a `text` node | `text` with `value` |
    /// | `set_value` on an `adjust` node with `value_now` | `adjust` with the `delta` to reach it |
    /// | `increment` / `decrement` | `adjust` with a `delta` of 5% of the range, or 1 |
    /// | `scroll_into_view` | `scroll_into_view` |
    ///
    /// The result borrows `target` from this snapshot and `value` from `request`.
    pub fn semanticAction(self: *const A11yTree, request: A11yActionRequest) A11yActionError!SemanticAction {
        const n = self.findByNodeId(request.nodeId()) orelse return error.UnknownNode;
        if (n.occluded) return error.NodeOccluded;
        if (n.disabled and request != .scroll_into_view) return error.NodeDisabled;
        var act = SemanticAction{ .target = n.id, .action = "adjust", .source = .user };
        switch (request) {
            .press => {
                if (!n.actions.click) return error.UnsupportedAction;
                act.action = "click";
            },
            .focus => {
                if (!n.actions.focus) return error.UnsupportedAction;
                act.action = "focus";
            },
            .scroll_into_view => act.action = "scroll_into_view",
            .increment => act.delta = try stepDelta(n),
            .decrement => act.delta = -try stepDelta(n),
            .set_value => |s| if (n.actions.text) {
                act.action = "text";
                act.value = s.value;
            } else {
                act.delta = try absoluteDelta(n, s.value);
            },
        }
        return act;
    }

    /// Writes the snapshot as one JSON object. Node ids are 16-digit hex strings, because JSON
    /// numbers lose 64-bit precision in many readers.
    pub fn writeSnapshotJson(self: *const A11yTree, writer: *std.Io.Writer) !void {
        try writer.writeAll("{\"focus\":");
        if (self.front.focus) |f| try writer.print("\"{x:0>16}\"", .{f}) else try writer.writeAll("null");
        if (self.front.truncated) try writer.writeAll(",\"truncated\":true");
        try writer.writeAll(",\"nodes\":[");
        for (self.front.nodes, 0..) |*n, i| {
            if (i > 0) try writer.writeByte(',');
            try writeNodeJson(writer, n);
        }
        try writer.writeAll("]}");
    }
};

fn stepDelta(n: *const A11yNode) A11yActionError!f32 {
    if (!n.actions.adjust) return error.UnsupportedAction;
    const lo = n.value_min orelse return 1;
    const hi = n.value_max orelse return 1;
    const step: f32 = @floatCast((hi - lo) * 0.05);
    return if (std.math.isFinite(step) and step > 0) step else 1;
}

fn absoluteDelta(n: *const A11yNode, text: []const u8) A11yActionError!f32 {
    if (!n.actions.adjust) return error.UnsupportedAction;
    const now = n.value_now orelse return error.UnsupportedAction;
    var target = std.fmt.parseFloat(f64, text) catch return error.InvalidValue;
    // Before clamping: `@max` drops NaN.
    if (!std.math.isFinite(target)) return error.InvalidValue;
    if (n.value_min) |lo| target = @max(target, lo);
    if (n.value_max) |hi| target = @min(target, hi);
    const delta: f32 = @floatCast(target - now);
    return if (std.math.isFinite(delta)) delta else error.InvalidValue;
}

fn writeNodeJson(writer: *std.Io.Writer, n: *const A11yNode) !void {
    try writer.print("{{\"node_id\":\"{x:0>16}\",\"id\":", .{n.node_id});
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.print(",\"parent_node_id\":\"{x:0>16}\",\"role\":\"{t}\",\"name\":", .{ n.parent_node_id, n.role });
    try std.json.Stringify.encodeJsonString(n.name, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(n.value, .{}, writer);
    try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}]", .{ n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h });
    inline for (.{ "visible", "occluded", "focused", "disabled", "modal", "secret" }) |f| {
        try writer.print(",\"" ++ f ++ "\":{}", .{@field(n, f)});
    }
    inline for (.{ "checked", "selected" }) |f| {
        if (@field(n, f)) |v| try writer.print(",\"" ++ f ++ "\":{}", .{v});
    }
    inline for (.{ "value_min", "value_max", "value_now" }) |f| {
        if (@field(n, f)) |v| try writer.print(",\"" ++ f ++ "\":{d}", .{v});
    }
    try writer.writeAll(",\"actions\":[");
    var first = true;
    inline for (.{ "click", "adjust", "drag", "focus", "text" }) |f| {
        if (@field(n.actions, f)) {
            try writer.writeAll(if (first) "\"" ++ f ++ "\"" else ",\"" ++ f ++ "\"");
            first = false;
        }
    }
    try writer.writeAll("],\"child_ids\":[");
    for (n.child_ids, 0..) |child, i| try writer.print("{s}\"{x:0>16}\"", .{ if (i > 0) "," else "", child });
    try writer.writeAll("]}");
}

// -----------------------------------------------------------------------------
// Platform backends
// -----------------------------------------------------------------------------

/// Destination for `A11yTree` updates and source of assistive-technology requests. Each frame:
///
/// ```zig
/// try backend.publish(&tree, try tree.sync(sem, origin_x, origin_y, dpr));
/// while (backend.pollAction()) |request| app.handle(tree.semanticAction(request) catch continue);
/// ```
pub const PlatformBackend = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        publish: *const fn (ctx: *anyopaque, tree: *const A11yTree, events: []const A11yEvent) anyerror!void,
        pollAction: *const fn (ctx: *anyopaque) ?A11yActionRequest,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    /// Wraps a pointer to any type with matching `publish`, `pollAction`, and `deinit` methods.
    pub fn from(ptr: anytype) PlatformBackend {
        const T = @typeInfo(@TypeOf(ptr)).pointer.child;
        const erased = struct {
            fn publishErased(ctx: *anyopaque, tree: *const A11yTree, events: []const A11yEvent) anyerror!void {
                return T.publish(@ptrCast(@alignCast(ctx)), tree, events);
            }
            fn pollErased(ctx: *anyopaque) ?A11yActionRequest {
                return T.pollAction(@ptrCast(@alignCast(ctx)));
            }
            fn deinitErased(ctx: *anyopaque) void {
                T.deinit(@ptrCast(@alignCast(ctx)));
            }
            const vtable = VTable{ .publish = publishErased, .pollAction = pollErased, .deinit = deinitErased };
        };
        return .{ .ctx = ptr, .vtable = &erased.vtable };
    }

    pub fn publish(self: PlatformBackend, tree: *const A11yTree, events: []const A11yEvent) anyerror!void {
        return self.vtable.publish(self.ctx, tree, events);
    }

    /// Next queued request. A `set_value` payload stays valid until the next call.
    pub fn pollAction(self: PlatformBackend) ?A11yActionRequest {
        return self.vtable.pollAction(self.ctx);
    }

    pub fn deinit(self: PlatformBackend) void {
        self.vtable.deinit(self.ctx);
    }
};

/// Bounded FIFO between the host's native accessibility callbacks and `pollAction()`.
pub const ActionQueue = struct {
    allocator: Allocator,
    items: std.ArrayList(A11yActionRequest) = .empty,
    /// Backs the `set_value` payload most recently returned by `pop()`.
    popped_value: []const u8 = &.{},

    pub fn deinit(self: *ActionQueue) void {
        while (self.pop() != null) {}
        self.items.deinit(self.allocator);
    }

    /// Copies `request`, including any `set_value` payload.
    pub fn push(self: *ActionQueue, request: A11yActionRequest) error{ OutOfMemory, ActionQueueFull }!void {
        if (self.items.items.len >= MAX_PENDING_ACTIONS) return error.ActionQueueFull;
        try self.items.ensureUnusedCapacity(self.allocator, 1);
        var owned = request;
        if (owned == .set_value) owned.set_value.value = try self.allocator.dupe(u8, request.set_value.value);
        self.items.appendAssumeCapacity(owned);
    }

    pub fn pop(self: *ActionQueue) ?A11yActionRequest {
        self.allocator.free(self.popped_value);
        self.popped_value = &.{};
        if (self.items.items.len == 0) return null;
        const request = self.items.orderedRemove(0);
        if (request == .set_value) self.popped_value = request.set_value.value;
        return request;
    }
};

/// When a record-producing bridge does work.
pub const Activation = enum {
    /// Only on the bridge's own platform, with its accessibility transport reachable.
    auto,
    /// On every platform (tests, remote transports).
    always,
};

/// Linux AT-SPI2 projection. `objects` and `signals` are the property values and signal arguments
/// for the host's D-Bus connection to serve under its own bus name; this type opens no connection.
pub const AtSpiBridge = struct {
    arena: std.heap.ArenaAllocator,
    actions: ActionQueue,
    active: bool,
    /// Every exposed object, in `A11yTree.nodes()` order.
    objects: []const Object = &.{},
    /// Signals to send for the last `publish()`, in order.
    signals: []const Signal = &.{},
    /// The last `publish()` rebuilt the hierarchy, so cached `GetItems` replies are stale.
    rebuilt: bool = false,

    pub const PATH_PREFIX = "/org/a11y/atspi/accessible/";
    pub const ROOT_PATH = PATH_PREFIX ++ "root";
    pub const EVENT_INTERFACE = "org.a11y.atspi.Event.Object";

    /// `AtspiStateType` bit positions.
    pub const State = enum(u6) {
        checked = 4,
        editable = 7,
        enabled = 8,
        focusable = 11,
        focused = 12,
        modal = 16,
        selectable = 22,
        selected = 23,
        sensitive = 24,
        showing = 25,
        visible = 30,
        checkable = 41,
    };

    pub const Object = struct {
        path: []const u8,
        parent_path: []const u8,
        child_paths: []const []const u8,
        /// `Accessible.GetRole` (`AtspiRole`).
        role: u32,
        /// `Accessible.Name`.
        name: []const u8,
        /// `Accessible.AccessibleId`.
        accessible_id: []const u8,
        /// `Accessible.GetState`: low word, then high word.
        states: [2]u32,
        /// `Accessible.GetInterfaces`.
        interfaces: []const []const u8,
        /// `Component.GetExtents` in screen coordinates: x, y, width, height.
        extents: [4]i32,
        /// `Text` content.
        text: []const u8,
        /// `Value.CurrentValue`, `MinimumValue`, `MaximumValue`.
        value_now: ?f64,
        value_min: ?f64,
        value_max: ?f64,

        pub fn hasState(self: Object, state: State) bool {
            const bit = @backingInt(state);
            return self.states[bit / 32] >> @intCast(bit % 32) & 1 != 0;
        }
    };

    /// Arguments of one `org.a11y.atspi.Event.Object` signal.
    pub const Signal = struct {
        path: []const u8,
        member: []const u8,
        detail: []const u8 = "",
        detail1: i32 = 0,
        /// Child carried by `ChildrenChanged`.
        child_path: ?[]const u8 = null,
    };

    /// `.auto` publishes nothing when no D-Bus session is reachable.
    pub fn init(allocator: Allocator, activation: Activation) AtSpiBridge {
        return .{
            .arena = .init(allocator),
            .actions = .{ .allocator = allocator },
            .active = activation == .always or sessionBusAvailable(),
        };
    }

    pub fn deinit(self: *AtSpiBridge) void {
        self.actions.deinit();
        self.arena.deinit();
    }

    pub fn backend(self: *AtSpiBridge) PlatformBackend {
        return .from(self);
    }

    pub fn pollAction(self: *AtSpiBridge) ?A11yActionRequest {
        return self.actions.pop();
    }

    pub fn publish(self: *AtSpiBridge, tree: *const A11yTree, events: []const A11yEvent) Allocator.Error!void {
        self.objects = &.{};
        self.signals = &.{};
        self.rebuilt = false;
        _ = self.arena.reset(.retain_capacity);
        if (!self.active) return;
        const a = self.arena.allocator();

        const objects = try a.alloc(Object, tree.nodes().len);
        for (objects, tree.nodes()) |*out, *n| out.* = try describe(a, n);
        var signals: std.ArrayList(Signal) = .empty;
        for (events) |ev| try appendSignals(a, &signals, tree, ev);
        self.objects = objects;
        self.signals = signals.items;
        self.rebuilt = events.len > 0 and events[0] == .tree_rebuilt;
    }

    /// True if `DBUS_SESSION_BUS_ADDRESS` is set and libdbus can be loaded. Always false off Linux.
    pub fn sessionBusAvailable() bool {
        if (builtin.os.tag != .linux or builtin.abi.isAndroid()) return false;
        const address = std.c.getenv("DBUS_SESSION_BUS_ADDRESS") orelse return false;
        if (address[0] == 0) return false;
        const lib = std.c.dlopen("libdbus-1.so.3", .{ .LAZY = true }) orelse return false;
        _ = std.c.dlclose(lib);
        return true;
    }

    /// `AtspiRole` for a node. Secret text fields become `PASSWORD_TEXT`.
    pub fn roleFor(n: *const A11yNode) u32 {
        return switch (n.role) {
            .generic => 67, // UNKNOWN
            .button => 43,
            .slider => 51,
            .check_box => 7,
            .text_field => if (n.secret) 40 else 79, // PASSWORD_TEXT, ENTRY
            .tab => 37, // PAGE_TAB
            .list => 31,
            .list_item => 32,
            .grid => 55, // TABLE
            .link => 88,
            .image => 27,
            .progress_bar => 42,
            .canvas => 6,
            .dialog => 16,
            .panel => 39,
            .static_text => 116, // STATIC
        };
    }

    fn objectPath(a: Allocator, node_id: u64) Allocator.Error![]const u8 {
        if (node_id == ROOT_NODE_ID) return ROOT_PATH;
        return std.fmt.allocPrint(a, PATH_PREFIX ++ "{x:0>16}", .{node_id});
    }

    fn statesFor(n: *const A11yNode) [2]u32 {
        const entries = [_]struct { State, bool }{
            .{ .checked, n.checked orelse false },
            .{ .checkable, n.checked != null },
            .{ .editable, n.role == .text_field and !n.disabled },
            .{ .enabled, !n.disabled },
            .{ .sensitive, !n.disabled },
            .{ .focusable, n.actions.focus },
            .{ .focused, n.focused },
            .{ .modal, n.modal },
            .{ .selectable, n.selected != null },
            .{ .selected, n.selected orelse false },
            .{ .showing, n.visible and !n.occluded },
            .{ .visible, n.visible },
        };
        var bits: u64 = 0;
        for (entries) |e| bits |= @as(u64, @intFromBool(e[1])) << @backingInt(e[0]);
        return .{ @truncate(bits), @truncate(bits >> 32) };
    }

    fn describe(a: Allocator, n: *const A11yNode) Allocator.Error!Object {
        const child_paths = try a.alloc([]const u8, n.child_ids.len);
        for (child_paths, n.child_ids) |*p, child| p.* = try objectPath(a, child);

        const has_text = n.role == .text_field or n.role == .static_text;
        const optional = [_]struct { []const u8, bool }{
            .{ "org.a11y.atspi.Accessible", true },
            .{ "org.a11y.atspi.Component", true },
            .{ "org.a11y.atspi.Action", n.actions.click },
            .{ "org.a11y.atspi.Value", n.value_now != null },
            .{ "org.a11y.atspi.Text", has_text },
            .{ "org.a11y.atspi.EditableText", n.role == .text_field and n.actions.text },
        };
        var interfaces: std.ArrayList([]const u8) = try .initCapacity(a, optional.len);
        for (optional) |entry| if (entry[1]) interfaces.appendAssumeCapacity(entry[0]);

        return .{
            .path = try objectPath(a, n.node_id),
            .parent_path = try objectPath(a, n.parent_node_id),
            .child_paths = child_paths,
            .role = roleFor(n),
            .name = try a.dupe(u8, n.name),
            .accessible_id = try a.dupe(u8, n.id),
            .states = statesFor(n),
            .interfaces = interfaces.items,
            .extents = .{ toPixel(n.bounds.x), toPixel(n.bounds.y), toPixel(n.bounds.w), toPixel(n.bounds.h) },
            .text = if (has_text) try a.dupe(u8, if (n.value.len > 0) n.value else n.name) else "",
            .value_now = n.value_now,
            .value_min = n.value_min,
            .value_max = n.value_max,
        };
    }

    fn appendSignals(a: Allocator, out: *std.ArrayList(Signal), tree: *const A11yTree, ev: A11yEvent) Allocator.Error!void {
        switch (ev) {
            .tree_rebuilt => {},
            .node_removed => |l| try out.append(a, .{ .path = try objectPath(a, l.parent_node_id), .member = "ChildrenChanged", .detail = "remove", .detail1 = @intCast(l.index), .child_path = try objectPath(a, l.node_id) }),
            .node_added => |l| try out.append(a, .{ .path = try objectPath(a, l.parent_node_id), .member = "ChildrenChanged", .detail = "add", .detail1 = @intCast(l.index), .child_path = try objectPath(a, l.node_id) }),
            .value_changed => |v| try out.append(a, .{ .path = try objectPath(a, v.node_id), .member = "PropertyChange", .detail = "accessible-value" }),
            .bounds_changed => |v| try out.append(a, .{ .path = try objectPath(a, v.node_id), .member = "BoundsChanged" }),
            .state_changed => |s| try appendStateSignals(a, out, tree.findByNodeId(s.node_id) orelse return, s.changed),
            .focus_changed => |f| {
                if (f.previous) |id| try out.append(a, .{ .path = try objectPath(a, id), .member = "StateChanged", .detail = "focused" });
                if (f.current) |id| try out.append(a, .{ .path = try objectPath(a, id), .member = "StateChanged", .detail = "focused", .detail1 = 1 });
            },
        }
    }

    fn appendStateSignals(a: Allocator, out: *std.ArrayList(Signal), n: *const A11yNode, changed: StateDelta) Allocator.Error!void {
        const path = try objectPath(a, n.node_id);
        if (changed.name) try out.append(a, .{ .path = path, .member = "PropertyChange", .detail = "accessible-name" });
        if (changed.role or changed.secret) try out.append(a, .{ .path = path, .member = "PropertyChange", .detail = "accessible-role" });
        const states = [_]struct { bool, []const u8, bool }{
            .{ changed.visible, "visible", n.visible },
            .{ changed.visible or changed.occluded, "showing", n.visible and !n.occluded },
            .{ changed.disabled, "enabled", !n.disabled },
            .{ changed.disabled, "sensitive", !n.disabled },
            .{ changed.modal, "modal", n.modal },
            .{ changed.checked, "checked", n.checked orelse false },
            .{ changed.selected, "selected", n.selected orelse false },
        };
        for (states) |s| {
            if (s[0]) try out.append(a, .{ .path = path, .member = "StateChanged", .detail = s[1], .detail1 = @intFromBool(s[2]) });
        }
    }
};

fn toPixel(v: f32) i32 {
    return std.math.lossyCast(i32, @round(v));
}

/// macOS notification bridge. The host supplies the `NSAccessibilityElement` (or view) for each
/// node; `publish()` posts `NSAccessibilityPostNotification` for it. Without a resolver, or off
/// macOS, AppKit is never loaded and nothing is posted. Call from the main thread.
pub const NsAccessibilityBridge = struct {
    allocator: Allocator,
    actions: ActionQueue,
    resolver: ?ElementResolver,
    api: ?AppKit,
    /// Notifications derived from the last `publish()`, one per node and kind.
    notifications: std.ArrayList(Notification) = .empty,
    /// How many of them reached an element in the last `publish()`.
    posted: usize = 0,

    pub const ElementResolver = struct {
        ctx: *anyopaque,
        /// Returns the Objective-C element for `node_id` (`ROOT_NODE_ID` is the window or view).
        lookup: *const fn (ctx: *anyopaque, node_id: u64) ?*anyopaque,
    };

    pub const Kind = enum {
        focused_ui_element_changed,
        value_changed,
        layout_changed,

        /// Exported AppKit constant holding this notification's name.
        pub fn symbol(self: Kind) [:0]const u8 {
            return switch (self) {
                .focused_ui_element_changed => "NSAccessibilityFocusedUIElementChangedNotification",
                .value_changed => "NSAccessibilityValueChangedNotification",
                .layout_changed => "NSAccessibilityLayoutChangedNotification",
            };
        }
    };

    pub const Notification = struct { node_id: u64, kind: Kind };
    pub const Role = struct { role: []const u8, subrole: ?[]const u8 = null };

    const AppKit = struct {
        post: *const fn (element: *anyopaque, name: *anyopaque) callconv(.c) void,
        names: std.EnumArray(Kind, *anyopaque),

        /// AppKit stays loaded for the life of the process, as the Objective-C runtime requires.
        fn load() ?AppKit {
            if (builtin.os.tag != .macos) return null;
            const lib = std.c.dlopen("/System/Library/Frameworks/AppKit.framework/AppKit", .{ .LAZY = true }) orelse return null;
            var api: AppKit = undefined;
            api.post = @ptrCast(@alignCast(std.c.dlsym(lib, "NSAccessibilityPostNotification") orelse return null));
            inline for (std.enums.values(Kind)) |kind| {
                const slot: *const ?*anyopaque = @ptrCast(@alignCast(std.c.dlsym(lib, kind.symbol()) orelse return null));
                api.names.set(kind, slot.* orelse return null);
            }
            return api;
        }
    };

    pub fn init(allocator: Allocator, resolver: ?ElementResolver) NsAccessibilityBridge {
        return .{
            .allocator = allocator,
            .actions = .{ .allocator = allocator },
            .resolver = resolver,
            .api = if (resolver != null) AppKit.load() else null,
        };
    }

    pub fn deinit(self: *NsAccessibilityBridge) void {
        self.actions.deinit();
        self.notifications.deinit(self.allocator);
    }

    pub fn backend(self: *NsAccessibilityBridge) PlatformBackend {
        return .from(self);
    }

    pub fn pollAction(self: *NsAccessibilityBridge) ?A11yActionRequest {
        return self.actions.pop();
    }

    pub fn publish(self: *NsAccessibilityBridge, _: *const A11yTree, events: []const A11yEvent) Allocator.Error!void {
        self.posted = 0;
        self.notifications.clearRetainingCapacity();
        // Geometry and hierarchy changes collapse into one window-wide layout notification.
        var layout_dirty = false;
        for (events) |ev| {
            const next: Notification = switch (ev) {
                .value_changed => |v| .{ .node_id = v.node_id, .kind = .value_changed },
                .focus_changed => |f| .{ .node_id = f.current orelse ROOT_NODE_ID, .kind = .focused_ui_element_changed },
                // AppKit reports check boxes through their value.
                .state_changed => |s| if (s.changed.checked) .{ .node_id = s.node_id, .kind = .value_changed } else {
                    layout_dirty = true;
                    continue;
                },
                .tree_rebuilt, .node_added, .node_removed, .bounds_changed => {
                    layout_dirty = true;
                    continue;
                },
            };
            // `state_changed` and `value_changed` for one node are adjacent.
            if (self.notifications.getLastOrNull()) |last| if (std.meta.eql(last, next)) continue;
            try self.notifications.append(self.allocator, next);
        }
        if (layout_dirty) try self.notifications.append(self.allocator, .{ .node_id = ROOT_NODE_ID, .kind = .layout_changed });
        self.post();
    }

    fn post(self: *NsAccessibilityBridge) void {
        const api = self.api orelse return;
        const resolver = self.resolver orelse return;
        for (self.notifications.items) |n| {
            const element = resolver.lookup(resolver.ctx, n.node_id) orelse continue;
            api.post(element, api.names.get(n.kind));
            self.posted += 1;
        }
    }

    /// `accessibilityRole` / `accessibilitySubrole` strings for a node.
    pub fn roleFor(n: *const A11yNode) Role {
        return switch (n.role) {
            .generic, .panel => .{ .role = "AXGroup" },
            .button => .{ .role = "AXButton" },
            .slider => .{ .role = "AXSlider" },
            .check_box => .{ .role = "AXCheckBox" },
            .text_field => .{ .role = "AXTextField", .subrole = if (n.secret) "AXSecureTextField" else null },
            .tab => .{ .role = "AXRadioButton", .subrole = "AXTabButton" },
            .list => .{ .role = "AXList" },
            .list_item => .{ .role = "AXGroup" },
            .grid => .{ .role = "AXGrid" },
            .link => .{ .role = "AXLink" },
            .image, .canvas => .{ .role = "AXImage" },
            .progress_bar => .{ .role = "AXProgressIndicator" },
            .dialog => .{ .role = "AXGroup", .subrole = "AXDialog" },
            .static_text => .{ .role = "AXStaticText" },
        };
    }
};

/// Windows UI Automation projection. The host's `IRawElementProvider*` objects answer
/// `GetPropertyValue` from `properties()` and raise the calls listed in `raised`.
pub const UiaBridge = struct {
    allocator: Allocator,
    actions: ActionQueue,
    active: bool,
    /// Events to raise for the last `publish()`, in order.
    raised: std.ArrayList(Event) = .empty,

    pub const PropertyId = enum(i32) {
        bounding_rectangle = 30001,
        control_type = 30003,
        name = 30005,
        has_keyboard_focus = 30008,
        is_keyboard_focusable = 30009,
        is_enabled = 30010,
        automation_id = 30011,
        is_password = 30019,
        is_offscreen = 30022,
        value = 30045,
        range_value = 30047,
        range_minimum = 30049,
        range_maximum = 30050,
        window_is_modal = 30077,
        is_selected = 30079,
        toggle_state = 30086,
    };

    pub const EventId = enum(i32) {
        structure_changed = 20002,
        property_changed = 20004,
        focus_changed = 20005,
    };

    /// `property` is set only for `.property_changed`.
    pub const Event = struct { node_id: u64, id: EventId, property: ?PropertyId = null };

    pub const Value = union(enum) {
        int: i32,
        boolean: bool,
        number: f64,
        string: []const u8,
        rect: Bounds,
    };
    pub const Property = struct { id: PropertyId, value: Value };
    pub const PropertyBuffer = [@typeInfo(PropertyId).@"enum".field_names.len]Property;

    /// `.auto` publishes nothing off Windows.
    pub fn init(allocator: Allocator, activation: Activation) UiaBridge {
        return .{
            .allocator = allocator,
            .actions = .{ .allocator = allocator },
            .active = activation == .always or builtin.os.tag == .windows,
        };
    }

    pub fn deinit(self: *UiaBridge) void {
        self.actions.deinit();
        self.raised.deinit(self.allocator);
    }

    pub fn backend(self: *UiaBridge) PlatformBackend {
        return .from(self);
    }

    pub fn pollAction(self: *UiaBridge) ?A11yActionRequest {
        return self.actions.pop();
    }

    pub fn publish(self: *UiaBridge, tree: *const A11yTree, events: []const A11yEvent) Allocator.Error!void {
        self.raised.clearRetainingCapacity();
        if (!self.active) return;
        for (events) |ev| switch (ev) {
            .tree_rebuilt => try self.raise(.{ .node_id = ROOT_NODE_ID, .id = .structure_changed }),
            .node_added, .node_removed => |l| {
                // The parent itself may have left in the same batch.
                const parent = if (tree.findByNodeId(l.parent_node_id) != null) l.parent_node_id else ROOT_NODE_ID;
                try self.raise(.{ .node_id = parent, .id = .structure_changed });
            },
            .focus_changed => |f| try self.raise(.{ .node_id = f.current orelse ROOT_NODE_ID, .id = .focus_changed }),
            .bounds_changed => |b| try self.raise(.{ .node_id = b.node_id, .id = .property_changed, .property = .bounding_rectangle }),
            .value_changed => |v| try self.raiseValue(tree, v),
            .state_changed => |s| try self.raiseState(s),
        };
    }

    fn raiseValue(self: *UiaBridge, tree: *const A11yTree, v: A11yEvent.Value) Allocator.Error!void {
        const n = tree.findByNodeId(v.node_id) orelse return;
        const c = v.changed;
        if (!c.any()) {
            try self.raise(.{ .node_id = v.node_id, .id = .property_changed, .property = if (n.value_now != null) .range_value else .value });
            return;
        }
        if (c.value) try self.raise(.{ .node_id = v.node_id, .id = .property_changed, .property = .value });
        if (c.value_now) try self.raise(.{ .node_id = v.node_id, .id = .property_changed, .property = .range_value });
        if (c.value_min) try self.raise(.{ .node_id = v.node_id, .id = .property_changed, .property = .range_minimum });
        if (c.value_max) try self.raise(.{ .node_id = v.node_id, .id = .property_changed, .property = .range_maximum });
    }

    fn raise(self: *UiaBridge, ev: Event) Allocator.Error!void {
        if (self.raised.getLastOrNull()) |last| if (std.meta.eql(last, ev)) return;
        try self.raised.append(self.allocator, ev);
    }

    fn raiseState(self: *UiaBridge, s: A11yEvent.State) Allocator.Error!void {
        const entries = [_]struct { bool, PropertyId }{
            .{ s.changed.name, .name },
            .{ s.changed.role, .control_type },
            .{ s.changed.visible, .is_offscreen },
            .{ s.changed.disabled, .is_enabled },
            .{ s.changed.modal, .window_is_modal },
            .{ s.changed.secret, .is_password },
            .{ s.changed.checked, .toggle_state },
            .{ s.changed.selected, .is_selected },
            .{ s.changed.actions, .is_keyboard_focusable },
        };
        for (entries) |e| {
            if (e[0]) try self.raise(.{ .node_id = s.node_id, .id = .property_changed, .property = e[1] });
        }
    }

    /// `UIA_*ControlTypeId` for a role.
    pub fn controlType(role: A11yRole) i32 {
        return switch (role) {
            .button => 50000,
            .check_box => 50002,
            .text_field => 50004,
            .link => 50005,
            .image => 50006,
            .list_item => 50007,
            .list => 50008,
            .progress_bar => 50012,
            .slider => 50015,
            .tab => 50019,
            .static_text => 50020,
            .canvas => 50025, // Custom
            .generic => 50026, // Group
            .grid => 50028,
            .dialog => 50032, // Window
            .panel => 50033,
        };
    }

    /// Fills `buf` with the properties `n` supports. Strings borrow from `n`.
    pub fn properties(n: *const A11yNode, buf: *PropertyBuffer) []const Property {
        var out: std.ArrayList(Property) = .initBuffer(buf);
        out.appendSliceAssumeCapacity(&.{
            .{ .id = .control_type, .value = .{ .int = controlType(n.role) } },
            .{ .id = .name, .value = .{ .string = n.name } },
            .{ .id = .automation_id, .value = .{ .string = n.id } },
            .{ .id = .bounding_rectangle, .value = .{ .rect = n.bounds } },
            .{ .id = .has_keyboard_focus, .value = .{ .boolean = n.focused } },
            .{ .id = .is_keyboard_focusable, .value = .{ .boolean = n.actions.focus } },
            .{ .id = .is_enabled, .value = .{ .boolean = !n.disabled } },
            .{ .id = .is_password, .value = .{ .boolean = n.secret } },
            .{ .id = .is_offscreen, .value = .{ .boolean = !n.visible } },
        });
        if (n.role == .text_field or n.value.len > 0) out.appendAssumeCapacity(.{ .id = .value, .value = .{ .string = n.value } });
        if (n.value_now) |v| out.appendAssumeCapacity(.{ .id = .range_value, .value = .{ .number = v } });
        if (n.value_min) |v| out.appendAssumeCapacity(.{ .id = .range_minimum, .value = .{ .number = v } });
        if (n.value_max) |v| out.appendAssumeCapacity(.{ .id = .range_maximum, .value = .{ .number = v } });
        if (n.role == .dialog) out.appendAssumeCapacity(.{ .id = .window_is_modal, .value = .{ .boolean = n.modal } });
        if (n.selected) |v| out.appendAssumeCapacity(.{ .id = .is_selected, .value = .{ .boolean = v } });
        if (n.checked) |v| out.appendAssumeCapacity(.{ .id = .toggle_state, .value = .{ .int = @intFromBool(v) } });
        return out.items;
    }
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

const testing = std.testing;
const clay = kiln.layout.clay;
const FULL = Bounds{ .x = 0, .y = 0, .w = 800, .h = 600 };
const SPOT = Bounds{ .x = 10, .y = 20, .w = 100, .h = 40 };

/// Emits annotations directly, without a Clay layout.
const Fixture = struct {
    sem: semantics.SemanticTree,
    tree: A11yTree,

    fn init() Fixture {
        return .{ .sem = .init(testing.allocator), .tree = .init(testing.allocator) };
    }

    fn deinit(self: *Fixture) void {
        self.tree.deinit();
        self.sem.deinit();
    }

    fn sync(self: *Fixture, anns: []const semantics.Annotation) ![]const A11yEvent {
        self.sem.reset();
        var w = semantics.SemanticWriter{ .tree = &self.sem, .clip_bounds = FULL };
        for (anns) |ann| w.emit(ann, SPOT);
        return self.tree.sync(&self.sem, 0, 0, 1);
    }
};

fn testMeasure(_: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) clay.c.Clay_Dimensions {
    return .{ .width = 10, .height = @floatFromInt(size) };
}

fn expectParent(tree: *const A11yTree, child: []const u8, parent: ?[]const u8) !void {
    const want = if (parent) |p| tree.findById(p).?.node_id else ROOT_NODE_ID;
    try testing.expectEqual(want, tree.findById(child).?.parent_node_id);
}

test "sync projects a laid-out SemanticTree with hierarchy, screen bounds, state, and focus" {
    const layout = try clay.LayoutContext.init(testing.allocator, .{ .width = 800, .height = 600 }, testMeasure, null);
    defer layout.deinit();
    var fx = Fixture.init();
    defer fx.deinit();

    layout.beginLayout();
    const fixed = struct {
        fn open(name: []const u8, w: f32, h: f32) clay.c.Clay_ElementId {
            const id = clay.id(name);
            clay.openElement(.{ .id = id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(w), .height = clay.sizingFixed(h) } } });
            return id;
        }
    };
    fx.sem.annotate(fixed.open("mixer", 400, 300), .{ .id = "mixer", .role = .panel, .label = "Mixer" });
    fx.sem.annotate(fixed.open("gain", 100, 20), .{ .id = "gain", .role = .slider, .label = "Gain", .value = "50%", .value_min = 0, .value_max = 1, .value_now = 0.5, .focused = true, .actions = .{ .adjust = true, .focus = true } });
    clay.closeElement();
    fx.sem.annotate(fixed.open("mute", 20, 20), .{ .id = "mute", .role = .toggle, .checked = true, .actions = .{ .click = true } });
    clay.closeElement();
    const vp = fixed.open("scope", 50, 50);
    fx.sem.annotate(vp, .{ .id = "scope", .role = .viewport });
    clay.closeElement();
    clay.closeElement();
    _ = layout.endLayout();
    fx.sem.resolve(layout);
    var w = fx.sem.viewportWriter(vp.id, FULL);
    w.emit(.{ .id = "scope.probe", .role = .viewport_object, .label = "Probe" }, SPOT);
    w.finish();

    const events = try fx.tree.sync(&fx.sem, 1000, 500, 2);
    try testing.expectEqual(@as(usize, 2), events.len);
    try testing.expectEqual(@as(usize, 5), events[0].tree_rebuilt.node_count);
    try testing.expectEqual(A11yEvent{ .focus_changed = .{ .previous = null, .current = nodeIdFor("gain") } }, events[1]);

    try expectParent(&fx.tree, "mixer", null);
    try expectParent(&fx.tree, "gain", "mixer");
    try expectParent(&fx.tree, "scope.probe", "scope");
    const mixer = fx.tree.findById("mixer").?;
    try testing.expectEqualSlices(u64, &.{ nodeIdFor("gain"), nodeIdFor("mute"), nodeIdFor("scope") }, mixer.child_ids);
    try testing.expectEqualSlices(u64, &.{mixer.node_id}, fx.tree.rootIds());

    const mute = fx.tree.findById("mute").?;
    try testing.expectEqual(A11yRole.check_box, mute.role);
    try testing.expectEqual(true, mute.checked.?);
    try testing.expectEqual(Bounds{ .x = 1200, .y = 500, .w = 40, .h = 40 }, mute.bounds);
    try testing.expectEqual(Bounds{ .x = 100, .y = 0, .w = 20, .h = 20 }, mute.logical_bounds);
    try testing.expectEqual(nodeIdFor("gain"), fx.tree.focusNodeId().?);
    try testing.expect(fx.tree.findById("gain").?.focused and !mute.focused);

    try testing.expectEqual(@as(usize, 0), (try fx.tree.sync(&fx.sem, 1000, 500, 2)).len);
    // Moving the window moves every node and nothing else.
    const moved = try fx.tree.sync(&fx.sem, 1001, 500, 2);
    try testing.expectEqual(@as(usize, 5), moved.len);
    for (moved) |ev| try testing.expect(ev == .bounds_changed);

    for ([_][3]f32{ .{ std.math.nan(f32), 0, 1 }, .{ 0, std.math.inf(f32), 1 }, .{ 0, 0, 0 } }) |bad| {
        try testing.expectError(error.InvalidTransform, fx.tree.sync(&fx.sem, bad[0], bad[1], bad[2]));
    }
    try testing.expectEqual(@as(usize, 5), fx.tree.nodes().len);
}

/// Renders everything a screen reader could reach: snapshot JSON plus every bridge's records.
fn renderExposed(fx: *Fixture, events: []const A11yEvent, out: *std.Io.Writer) !void {
    try fx.tree.writeSnapshotJson(out);
    var atspi = AtSpiBridge.init(testing.allocator, .always);
    defer atspi.deinit();
    try atspi.publish(&fx.tree, events);
    for (atspi.objects) |o| try out.print("\n{s} {s} {s} {s} {any} {?d} {?d} {?d}", .{ o.path, o.name, o.accessible_id, o.text, o.states, o.value_now, o.value_min, o.value_max });
    for (atspi.signals) |s| try out.print("\n{s} {s} {s} {d} {?s}", .{ s.path, s.member, s.detail, s.detail1, s.child_path });
    for (fx.tree.nodes()) |*n| {
        var buf: UiaBridge.PropertyBuffer = undefined;
        for (UiaBridge.properties(n, &buf)) |p| switch (p.value) {
            .string => |s| try out.print("\n{t} {s}", .{ p.id, s }),
            .int => |v| try out.print("\n{t} {d}", .{ p.id, v }),
            .number => |v| try out.print("\n{t} {d}", .{ p.id, v }),
            .boolean => |v| try out.print("\n{t} {}", .{ p.id, v }),
            .rect => {},
        };
    }
}

test "hidden nodes never enter the tree and secret state never leaves it" {
    var fx = Fixture.init();
    defer fx.deinit();
    var anns = [_]semantics.Annotation{
        .{ .id = "form", .role = .panel },
        .{ .id = "vault", .label = "Vault Label", .value = "vault-value", .privacy = .hidden, .parent_id = "form", .focused = true },
        .{ .id = "vault.inner", .privacy = .hidden, .parent_id = "vault" },
        .{ .id = "ok", .role = .button, .parent_id = "vault.inner" },
        .{ .id = "pin", .role = .input, .label = "PIN", .value = "8421", .privacy = .secret, .parent_id = "form", .checked = true, .selected = true, .value_min = 1111, .value_max = 9999, .value_now = 7777 },
        .{ .id = "loop.a", .privacy = .hidden, .parent_id = "loop.b" },
        .{ .id = "loop.b", .privacy = .hidden, .parent_id = "loop.a" },
        .{ .id = "orphan", .parent_id = "loop.a" },
    };

    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try renderExposed(&fx, try fx.sync(&anns), &out.writer);

    try testing.expectEqual(@as(usize, 4), fx.tree.nodes().len);
    try testing.expectEqual(null, fx.tree.focusNodeId());
    try testing.expectEqual(null, fx.tree.findById("vault"));
    try testing.expectEqual(null, fx.tree.findByNodeId(nodeIdFor("vault")));
    try expectParent(&fx.tree, "ok", "form");
    try expectParent(&fx.tree, "orphan", null);
    const pin = fx.tree.findById("pin").?;
    try testing.expect(pin.secret);
    try testing.expectEqualStrings(semantics.REDACTED_VALUE, pin.value);
    inline for (.{ "checked", "selected", "value_min", "value_max", "value_now" }) |f| try testing.expectEqual(null, @field(pin, f));

    // Changing only protected state is indistinguishable from no change.
    anns[1].value = "vault-other";
    anns[4].value = "1357";
    anns[4].checked = false;
    anns[4].selected = false;
    anns[4].value_now = 2222;
    const quiet = try fx.sync(&anns);
    try testing.expectEqual(@as(usize, 0), quiet.len);
    try renderExposed(&fx, quiet, &out.writer);
    for ([_][]const u8{ "vault", "Vault", "loop.", "8421", "1357", "7777", "2222", "1111", "9999" }) |leak| {
        try testing.expect(std.mem.find(u8, out.written(), leak) == null);
    }

    // Hiding an exposed node removes it and its focus, and its children move up.
    anns[0].privacy = .hidden;
    const hid = try fx.sync(&anns);
    try testing.expect(hid[0] == .tree_rebuilt);
    try testing.expectEqual(nodeIdFor("form"), hid[1].node_removed.node_id);
    try expectParent(&fx.tree, "ok", null);
}

test "sync reports each kind of change exactly once" {
    var fx = Fixture.init();
    defer fx.deinit();
    const base = [_]semantics.Annotation{
        .{ .id = "list", .role = .list },
        .{ .id = "a", .role = .list_item, .parent_id = "list", .selected = false },
        .{ .id = "b", .role = .list_item, .parent_id = "list", .value = "1" },
    };
    _ = try fx.sync(&base);

    var next = base;
    next[1].selected = true;
    next[2].value = "2";
    next[2].focused = true;
    var events = try fx.sync(&next);
    try testing.expectEqualDeep(&[_]A11yEvent{
        .{ .state_changed = .{ .node_id = nodeIdFor("a"), .changed = .{ .selected = true } } },
        .{ .value_changed = .{ .node_id = nodeIdFor("b"), .changed = .{ .value = true } } },
        .{ .focus_changed = .{ .previous = null, .current = nodeIdFor("b") } },
    }, events);

    // Inserting before survivors shifts their indices without rebuilding.
    events = try fx.sync(&.{ next[0], .{ .id = "new", .parent_id = "list" }, next[1], next[2] });
    try testing.expectEqualDeep(&[_]A11yEvent{
        .{ .node_added = .{ .node_id = nodeIdFor("new"), .parent_node_id = nodeIdFor("list"), .index = 0 } },
    }, events);

    events = try fx.sync(&.{ next[0], next[1] });
    try testing.expectEqualDeep(&[_]A11yEvent{
        .{ .node_removed = .{ .node_id = nodeIdFor("new"), .parent_node_id = nodeIdFor("list"), .index = 0 } },
        .{ .node_removed = .{ .node_id = nodeIdFor("b"), .parent_node_id = nodeIdFor("list"), .index = 2 } },
        .{ .focus_changed = .{ .previous = nodeIdFor("b"), .current = null } },
    }, events);

    _ = try fx.sync(&base);
    events = try fx.sync(&.{ base[0], base[2], base[1] });
    try testing.expectEqualDeep(&[_]A11yEvent{.{ .tree_rebuilt = .{ .node_count = 3 } }}, events);
    next = base;
    next[2].parent_id = "a";
    _ = try fx.sync(&base);
    events = try fx.sync(&next);
    try testing.expectEqualDeep(&[_]A11yEvent{.{ .tree_rebuilt = .{ .node_count = 3 } }}, events);
}

/// Follows `A11yTree` the way a remote client does: hierarchy and node data only change on events.
const EventFollower = struct {
    nodes: std.AutoHashMapUnmanaged(u64, A11yNode) = .empty,
    focus: ?u64 = null,

    fn apply(self: *EventFollower, a: Allocator, tree: *const A11yTree, events: []const A11yEvent) !void {
        for (events) |ev| switch (ev) {
            .tree_rebuilt => {
                if (self.nodes.count() == 0) for (tree.nodes()) |n| try self.nodes.put(a, n.node_id, n);
                for (tree.nodes()) |n| if (self.nodes.getPtr(n.node_id)) |mine| {
                    mine.parent_node_id = n.parent_node_id;
                };
            },
            .node_removed => |l| try testing.expect(self.nodes.remove(l.node_id)),
            .node_added => |l| {
                const n = tree.findByNodeId(l.node_id).?;
                try testing.expectEqual(l.parent_node_id, n.parent_node_id);
                try self.nodes.putNoClobber(a, l.node_id, n.*);
            },
            .state_changed => |s| {
                const n = tree.findByNodeId(s.node_id).?;
                const mine = self.nodes.getPtr(s.node_id).?;
                inline for (.{ "name", "role", "visible", "occluded", "disabled", "modal", "secret", "checked", "selected", "actions" }) |f| {
                    if (@field(s.changed, f)) @field(mine, f) = @field(n, f);
                }
            },
            .value_changed => |v| {
                const n = tree.findByNodeId(v.node_id).?;
                const mine = self.nodes.getPtr(v.node_id).?;
                inline for (.{ "value", "value_min", "value_max", "value_now" }) |f| @field(mine, f) = @field(n, f);
            },
            .bounds_changed => |b| self.nodes.getPtr(b.node_id).?.bounds = tree.findByNodeId(b.node_id).?.bounds,
            .focus_changed => |f| {
                try testing.expectEqual(self.focus, f.previous);
                self.focus = f.current;
            },
        };
    }

    fn expectMatches(self: *EventFollower, tree: *const A11yTree) !void {
        try testing.expectEqual(tree.nodes().len, self.nodes.count());
        try testing.expectEqual(tree.focusNodeId(), self.focus);
        var reached: usize = 0;
        for (tree.nodes()) |*n| {
            const mine = self.nodes.getPtr(n.node_id) orelse return error.NodeMissing;
            try testing.expectEqual(n.parent_node_id, mine.parent_node_id);
            try testing.expectEqual(n.bounds, mine.bounds);
            try testing.expect(!stateDelta(mine, n).any() and !valueDelta(mine, n).any());
            reached += n.child_ids.len;
            for (n.child_ids) |c| try testing.expectEqual(n.node_id, tree.findByNodeId(c).?.parent_node_id);
            // Every chain ends at the root: no parent cycles survive.
            var up = n;
            for (0..tree.nodes().len) |_| up = tree.findByNodeId(up.parent_node_id) orelse break;
            try testing.expectEqual(ROOT_NODE_ID, up.parent_node_id);
        }
        try testing.expectEqual(tree.nodes().len, reached + tree.rootIds().len);
    }
};

test "a client driven only by events always matches the tree, including cycles and repeated ids" {
    const IDS = [_][]const u8{ "", "a", "b", "c", "d", "e", "f", "g" };
    const VALUES = [_][]const u8{ "", "x", "y" };
    const roles = [_]semantics.Role{ .button, .toggle, .panel, .custom };
    for (0..40) |seed| {
        errdefer std.log.err("seed {d}", .{seed});
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var fx = Fixture.init();
        defer fx.deinit();
        var follower = EventFollower{};

        for (0..30) |_| {
            fx.sem.reset();
            var w = semantics.SemanticWriter{ .tree = &fx.sem, .clip_bounds = FULL };
            for (0..rand.uintAtMost(usize, 10)) |_| {
                const optional_bool = [_]?bool{ null, false, true };
                w.emit(.{
                    .id = IDS[rand.uintLessThan(usize, IDS.len)],
                    .role = roles[rand.uintLessThan(usize, roles.len)],
                    .value = VALUES[rand.uintLessThan(usize, VALUES.len)],
                    .parent_id = if (rand.boolean()) IDS[rand.uintLessThan(usize, IDS.len)] else null,
                    .privacy = if (rand.uintLessThan(u8, 4) == 0) .hidden else .public,
                    .focused = rand.uintLessThan(u8, 6) == 0,
                    .modal = rand.uintLessThan(u8, 12) == 0,
                    .checked = optional_bool[rand.uintLessThan(usize, 3)],
                    .value_now = if (rand.boolean()) std.math.nan(f64) else 1,
                }, .{ .x = @floatFromInt(rand.uintLessThan(u8, 3)), .y = 0, .w = 10, .h = 10 });
            }
            const events = try fx.tree.sync(&fx.sem, 0, 0, 1);
            // The follower outlives this snapshot's strings; all test strings are static copies.
            try follower.apply(arena.allocator(), &fx.tree, events);
            try follower.expectMatches(&fx.tree);
            var it = follower.nodes.valueIterator();
            while (it.next()) |n| {
                n.name = try arena.allocator().dupe(u8, n.name);
                n.value = try arena.allocator().dupe(u8, n.value);
            }
        }
    }
}

test "an allocation failure during sync keeps the previous snapshot" {
    var sem = semantics.SemanticTree.init(testing.allocator);
    defer sem.deinit();
    var w = semantics.SemanticWriter{ .tree = &sem, .clip_bounds = FULL };
    w.emit(.{ .id = "first" }, SPOT);

    var failures: usize = 0;
    for (0..64) |extra| {
        var failing = testing.FailingAllocator.init(testing.allocator, .{});
        var tree = A11yTree.init(failing.allocator());
        defer tree.deinit();
        sem.reset();
        w.emit(.{ .id = "first" }, SPOT);
        _ = try tree.sync(&sem, 0, 0, 1);
        failing.fail_index = failing.alloc_index + extra;
        failing.resize_fail_index = failing.resize_index;
        for (0..200) |i| {
            var buf: [16]u8 = undefined;
            w.emit(.{ .id = try std.fmt.bufPrint(&buf, "more{d}", .{i}) }, SPOT);
        }
        if (tree.sync(&sem, 0, 0, 1)) |_| break else |err| try testing.expectEqual(error.OutOfMemory, err);
        failures += 1;
        try testing.expectEqual(@as(usize, 1), tree.nodes().len);
        try testing.expectEqualStrings("first", tree.nodes()[0].id);
        try testing.expect(tree.findById("first") != null);
        failing.fail_index = std.math.maxInt(usize);
        try testing.expectEqual(@as(usize, 200), (try tree.sync(&sem, 0, 0, 1)).len);
    } else return error.NeverSucceeded;
    try testing.expect(failures > 0);
}

test "semanticAction translates supported requests and rejects the rest" {
    var fx = Fixture.init();
    defer fx.deinit();
    _ = try fx.sync(&.{
        .{ .id = "covered", .actions = .{ .click = true } },
        .{ .id = "modal", .role = .dialog, .modal = true },
        .{ .id = "go", .role = .button, .actions = .{ .click = true, .focus = true } },
        .{ .id = "off", .role = .button, .disabled = true, .actions = .{ .click = true } },
        .{ .id = "gain", .role = .slider, .value_min = -10, .value_max = 10, .value_now = 2, .actions = .{ .adjust = true } },
        .{ .id = "bare", .role = .slider, .actions = .{ .adjust = true } },
        .{ .id = "pin", .role = .input, .privacy = .secret, .actions = .{ .text = true } },
    });
    const t = &fx.tree;
    const press = try t.semanticAction(.{ .press = nodeIdFor("go") });
    try testing.expectEqualStrings("go", press.target);
    try testing.expectEqualStrings("click", press.action);
    try testing.expectEqualStrings("focus", (try t.semanticAction(.{ .focus = nodeIdFor("go") })).action);
    try testing.expectEqualStrings("scroll_into_view", (try t.semanticAction(.{ .scroll_into_view = nodeIdFor("off") })).action);
    try testing.expectEqual(@as(f32, 1), (try t.semanticAction(.{ .increment = nodeIdFor("gain") })).delta.?);
    try testing.expectEqual(@as(f32, -1), (try t.semanticAction(.{ .decrement = nodeIdFor("bare") })).delta.?);
    try testing.expectEqual(@as(f32, 8), (try t.semanticAction(.{ .set_value = .{ .node_id = nodeIdFor("gain"), .value = "99" } })).delta.?);
    const typed = try t.semanticAction(.{ .set_value = .{ .node_id = nodeIdFor("pin"), .value = "1234" } });
    try testing.expectEqualStrings("text", typed.action);
    try testing.expectEqualStrings("1234", typed.value.?);

    try testing.expectError(error.NodeOccluded, t.semanticAction(.{ .press = nodeIdFor("covered") }));
    try testing.expectError(error.NodeDisabled, t.semanticAction(.{ .press = nodeIdFor("off") }));
    try testing.expectError(error.UnknownNode, t.semanticAction(.{ .press = nodeIdFor("gone") }));
    try testing.expectError(error.UnsupportedAction, t.semanticAction(.{ .press = nodeIdFor("gain") }));
    try testing.expectError(error.UnsupportedAction, t.semanticAction(.{ .set_value = .{ .node_id = nodeIdFor("bare"), .value = "1" } }));
    for ([_][]const u8{ "loud", "nan", "" }) |bad| {
        try testing.expectError(error.InvalidValue, t.semanticAction(.{ .set_value = .{ .node_id = nodeIdFor("gain"), .value = bad } }));
    }
}

test "PlatformBackend drives a custom backend and every bundled bridge" {
    const Recorder = struct {
        events: usize = 0,
        pending: ?A11yActionRequest = null,
        closed: bool = false,

        fn publish(self: *@This(), _: *const A11yTree, events: []const A11yEvent) !void {
            if (events.len == 0) return error.NothingToPublish;
            self.events += events.len;
        }
        fn pollAction(self: *@This()) ?A11yActionRequest {
            defer self.pending = null;
            return self.pending;
        }
        fn deinit(self: *@This()) void {
            self.closed = true;
        }
    };
    var fx = Fixture.init();
    defer fx.deinit();
    const events = try fx.sync(&.{.{ .id = "x" }});
    var recorder = Recorder{ .pending = .{ .press = nodeIdFor("x") } };
    const custom = PlatformBackend.from(&recorder);
    try custom.publish(&fx.tree, events);
    try testing.expectError(error.NothingToPublish, custom.publish(&fx.tree, &.{}));
    try testing.expectEqual(nodeIdFor("x"), custom.pollAction().?.nodeId());
    try testing.expectEqual(null, custom.pollAction());
    custom.deinit();
    try testing.expect(recorder.closed and recorder.events == 1);

    // `.auto` must be safe on any host, with or without a session bus or display.
    var atspi = AtSpiBridge.init(testing.allocator, .auto);
    var ns = NsAccessibilityBridge.init(testing.allocator, null);
    var uia = UiaBridge.init(testing.allocator, .auto);
    for ([_]PlatformBackend{ atspi.backend(), ns.backend(), uia.backend() }) |b| {
        defer b.deinit();
        try b.publish(&fx.tree, events);
        try testing.expectEqual(null, b.pollAction());
    }
}

test "ActionQueue is FIFO, bounded, and owns its payloads" {
    var queue = ActionQueue{ .allocator = testing.allocator };
    defer queue.deinit();
    var text = "secret".*;
    try queue.push(.{ .set_value = .{ .node_id = 1, .value = &text } });
    @memset(&text, 'x');
    for (1..MAX_PENDING_ACTIONS) |i| try queue.push(.{ .press = i });
    try testing.expectError(error.ActionQueueFull, queue.push(.{ .press = 0 }));
    try testing.expectEqualStrings("secret", queue.pop().?.set_value.value);
    try testing.expectEqual(@as(u64, 1), queue.pop().?.press);
    // Left queued so `deinit` has an owned payload to free.
    try queue.push(.{ .set_value = .{ .node_id = 2, .value = "pending" } });
}

test "AtSpiBridge records AT-SPI2 objects and signals" {
    var fx = Fixture.init();
    defer fx.deinit();
    var bridge = AtSpiBridge.init(testing.allocator, .always);
    defer bridge.deinit();
    var anns = [_]semantics.Annotation{
        .{ .id = "panel", .role = .panel },
        .{ .id = "mute", .role = .toggle, .label = "Mute", .checked = true, .parent_id = "panel", .actions = .{ .click = true, .focus = true } },
        .{ .id = "pin", .role = .input, .privacy = .secret, .actions = .{ .text = true } },
        .{ .id = "level", .role = .progress, .value_now = 0.5 },
    };
    try bridge.publish(&fx.tree, try fx.sync(&anns));
    try testing.expect(bridge.rebuilt and bridge.signals.len == 0);

    const mute = bridge.objects[1];
    try testing.expectEqualStrings(bridge.objects[0].path, mute.parent_path);
    try testing.expectEqualStrings(AtSpiBridge.ROOT_PATH, bridge.objects[0].parent_path);
    try testing.expectEqualStrings(mute.path, bridge.objects[0].child_paths[0]);
    for (bridge.objects) |o| {
        // D-Bus object paths allow only [A-Za-z0-9_] between slashes.
        try testing.expectEqual(AtSpiBridge.PATH_PREFIX.len + 16, o.path.len);
        for (o.path[AtSpiBridge.PATH_PREFIX.len..]) |ch| try testing.expect(std.ascii.isAlphanumeric(ch));
    }
    try testing.expectEqual(@as(u32, 7), mute.role);
    try testing.expectEqual(@as(u32, 40), bridge.objects[2].role);
    try testing.expectEqualStrings(semantics.REDACTED_VALUE, bridge.objects[2].text);
    for ([_]AtSpiBridge.State{ .checked, .checkable, .enabled, .focusable, .showing, .visible }) |s| try testing.expect(mute.hasState(s));
    for ([_]AtSpiBridge.State{ .focused, .modal, .selected, .editable }) |s| try testing.expect(!mute.hasState(s));
    // CHECKABLE is bit 41, so it lands in the second word.
    try testing.expectEqual(@as(u32, 1 << 9), mute.states[1]);
    try testing.expectEqual([4]i32{ 10, 20, 100, 40 }, mute.extents);
    try testing.expectEqualStrings("org.a11y.atspi.Value", bridge.objects[3].interfaces[2]);

    anns[1].checked = false;
    anns[1].focused = true;
    try bridge.publish(&fx.tree, try fx.sync(anns[0..3]));
    try testing.expectEqual(@as(usize, 3), bridge.signals.len);
    try testing.expectEqualStrings("remove", bridge.signals[0].detail);
    try testing.expectEqualStrings(AtSpiBridge.ROOT_PATH, bridge.signals[0].path);
    try testing.expectEqualStrings("checked", bridge.signals[1].detail);
    try testing.expectEqual(@as(i32, 0), bridge.signals[1].detail1);
    try testing.expectEqualStrings("focused", bridge.signals[2].detail);
    try testing.expectEqual(@as(i32, 1), bridge.signals[2].detail1);
}

test "NsAccessibilityBridge and UiaBridge derive minimal platform notifications" {
    var fx = Fixture.init();
    defer fx.deinit();
    var ns = NsAccessibilityBridge.init(testing.allocator, null);
    defer ns.deinit();
    var uia = UiaBridge.init(testing.allocator, .always);
    defer uia.deinit();
    var anns = [_]semantics.Annotation{
        .{ .id = "mute", .role = .toggle, .checked = false, .value = "off" },
        .{ .id = "gain", .role = .slider, .value_now = 1 },
    };
    _ = try fx.sync(&anns);
    anns[0].checked = true;
    anns[0].value = "on";
    anns[1].value_now = 2;
    anns[1].focused = true;
    const events = try fx.sync(&.{ anns[0], anns[1], .{ .id = "n1" }, .{ .id = "n2" } });
    const mute = nodeIdFor("mute");
    const gain = nodeIdFor("gain");

    try ns.publish(&fx.tree, events);
    try testing.expectEqualSlices(NsAccessibilityBridge.Notification, &.{
        .{ .node_id = mute, .kind = .value_changed },
        .{ .node_id = gain, .kind = .value_changed },
        .{ .node_id = gain, .kind = .focused_ui_element_changed },
        .{ .node_id = ROOT_NODE_ID, .kind = .layout_changed },
    }, ns.notifications.items);
    try testing.expectEqual(@as(usize, 0), ns.posted);

    try uia.publish(&fx.tree, events);
    try testing.expectEqualSlices(UiaBridge.Event, &.{
        .{ .node_id = ROOT_NODE_ID, .id = .structure_changed },
        .{ .node_id = mute, .id = .property_changed, .property = .toggle_state },
        .{ .node_id = mute, .id = .property_changed, .property = .value },
        .{ .node_id = gain, .id = .property_changed, .property = .range_value },
        .{ .node_id = gain, .id = .focus_changed },
    }, uia.raised.items);

    // Changing only slider bounds must raise range_minimum / range_maximum, not range_value.
    anns[1].value_min = 0;
    anns[1].value_max = 10;
    const range_events = try fx.sync(&.{ anns[0], anns[1], .{ .id = "n1" }, .{ .id = "n2" } });
    try uia.publish(&fx.tree, range_events);
    try testing.expectEqualSlices(UiaBridge.Event, &.{
        .{ .node_id = gain, .id = .property_changed, .property = .range_minimum },
        .{ .node_id = gain, .id = .property_changed, .property = .range_maximum },
    }, uia.raised.items);
}
