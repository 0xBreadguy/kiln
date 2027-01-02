//! Zero-steady-alloc semantic element tree for headless/live agent observability and
//! post-layout pointer hit-testing.
//! Apps annotate Clay elements (and custom 3D viewports via `SemanticWriter`) during layout;
//! post-layout resolution attaches exact Clay bounding boxes, nested scissor/scroll clip bounds,
//! modal occlusion state, privacy rules, and focus state.
const std = @import("std");
const clay_mod = @import("clay.zig");
const clay = clay_mod.c;

pub const REDACTED_VALUE: []const u8 = "[redacted]";

/// Semantic/accessibility role for an annotated UI or viewport node.
/// Non-exhaustive `enum(u8)` so future `v1.x` minor releases can add standard roles
/// without breaking consumer `switch` statements (always include an `else` prong —
/// not `_`, which only matches unnamed values — and call `Role.name()` rather than
/// `@tagName()`).
pub const Role = enum(u8) {
    button = 0,
    slider = 1,
    toggle = 2,
    input = 3,
    tab = 4,
    list_item = 5,
    viewport = 6,
    viewport_object = 7,
    text = 8,
    dialog = 9,
    panel = 10,
    custom = 11,
    image = 12,
    progress = 13,
    list = 14,
    grid = 15,
    link = 16,
    _,

    /// Returns the stable snake_case wire name for this role.
    /// Unnamed open-enum values safely fall back to `"custom"` without panicking.
    pub fn name(self: Role) []const u8 {
        return switch (self) {
            _ => "custom",
            inline else => |tag| @tagName(tag),
        };
    }

    /// Returns true if this role represents a `GpuViewport` surface or a projected
    /// object inside a `GpuViewport`.
    pub fn isViewport(self: Role) bool {
        return self == .viewport or self == .viewport_object;
    }
};

pub const Privacy = enum(u8) {
    /// Emitted verbatim in semantic snapshots and visible in captures.
    public = 0,
    /// Value is redacted to `"[redacted]"` (and `meta_json` omitted) in snapshots;
    /// readback captures mask the node's visible rect.
    secret = 1,
    /// Omitted completely from semantic snapshots and target resolution;
    /// readback captures blank the node's visible rect.
    hidden = 2,
};

pub const ActionFlags = packed struct(u8) {
    click: bool = false,
    adjust: bool = false,
    drag: bool = false,
    focus: bool = false,
    text: bool = false,
    _pad: u3 = 0,

    pub fn any(self: ActionFlags) bool {
        return self.click or self.adjust or self.drag or self.focus or self.text;
    }
};

pub const Annotation = struct {
    id: []const u8,
    role: Role = .custom,
    label: []const u8 = "",
    value: []const u8 = "",
    focused: bool = false,
    disabled: bool = false,
    /// When true and visible, occludes every semantic node declared earlier in paint order
    /// (for modal dialogs/sheets that trap pointer hit-testing and agent interaction).
    modal: bool = false,
    privacy: Privacy = .public,
    actions: ActionFlags = .{},
    /// Optional domain-specific JSON fragment (e.g. `{"coc_px":1.2}`) emitted verbatim under `"meta"`.
    meta_json: ?[]const u8 = null,
    /// Optional explicit semantic parent `id`. When `null`, `SemanticTree.resolve()` fills it with
    /// the nearest annotated non-`.hidden` Clay ancestor, and `SemanticWriter.emit()` fills it with
    /// the owning viewport's `id`.
    parent_id: ?[]const u8 = null,
    /// Numeric range and position for sliders, progress bars, and spin buttons.
    /// Never serialized for `privacy == .secret`.
    value_min: ?f64 = null,
    value_max: ?f64 = null,
    value_now: ?f64 = null,
    /// Toggle/checkbox state (`null` = not checkable). Never serialized for `privacy == .secret`.
    checked: ?bool = null,
    /// Tab/list-item/option selection (`null` = not selectable). Never serialized for `privacy == .secret`.
    selected: ?bool = null,
};

pub const Bounds = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,

    pub fn center(self: Bounds) [2]f32 {
        return .{ self.x + self.w * 0.5, self.y + self.h * 0.5 };
    }

    pub fn containsPoint(self: Bounds, px: f32, py: f32) bool {
        return self.w > 0.0 and self.h > 0.0 and
            px >= self.x and px <= self.x + self.w and
            py >= self.y and py <= self.y + self.h;
    }

    pub fn intersect(a: Bounds, b: Bounds) Bounds {
        const x0 = @max(a.x, b.x);
        const y0 = @max(a.y, b.y);
        const x1 = @min(a.x + a.w, b.x + b.w);
        const y1 = @min(a.y + a.h, b.y + b.h);
        return .{
            .x = x0,
            .y = y0,
            .w = if (x1 > x0) x1 - x0 else 0.0,
            .h = if (y1 > y0) y1 - y0 else 0.0,
        };
    }
};

pub const ResolvedNode = struct {
    id: []const u8,
    role: Role,
    label: []const u8,
    value: []const u8,
    /// Unclipped Clay (or projected viewport) bounding box in logical coordinates.
    bounds: Bounds,
    /// Intersection of `bounds` with the active Clay scissor axes and the viewport.
    visible_bounds: Bounds,
    visible: bool,
    clipped: bool,
    /// True when a later visible `modal == true` node covers this node in paint order.
    occluded: bool = false,
    focused: bool,
    disabled: bool,
    modal: bool = false,
    privacy: Privacy = .public,
    actions: ActionFlags,
    meta_json: ?[]const u8 = null,
    /// `id` of the nearest annotated ancestor (`null` = top level). See `Annotation.parent_id`.
    parent_id: ?[]const u8 = null,
    value_min: ?f64 = null,
    value_max: ?f64 = null,
    value_now: ?f64 = null,
    checked: ?bool = null,
    selected: ?bool = null,

    /// Center of the visible (clipped) region, safe for pointer targeting.
    pub fn hitCenter(self: ResolvedNode) [2]f32 {
        return self.visible_bounds.center();
    }
};

pub const TargetResolution = union(enum) {
    found: *const ResolvedNode,
    not_found,
    ambiguous,
};

const PendingEntry = struct {
    clay_id: clay.Clay_ElementId,
    ann: Annotation,
};

const PAINT_FLOATING_BIT: u32 = 0x8000_0000;
const PAINT_RANK_MASK: u32 = 0x7FFF_FFFF;

inline fn unpackRank(packed_rank: u32) u32 {
    return packed_rank & PAINT_RANK_MASK;
}

inline fn isFloatingRank(packed_rank: u32) bool {
    return (packed_rank & PAINT_FLOATING_BIT) != 0;
}

const NodeMeta = struct {
    clay_id: u32 = 0,
    paint_rank: u32 = 0,
    /// True when `parent_id` came from the Clay hierarchy, which never names a `.hidden` node.
    /// Caller-supplied parents are re-checked before serialization.
    parent_derived: bool = false,
};

const NO_ELEMENT: u32 = std.math.maxInt(u32);
/// Bounds the climb through caller-declared `.hidden` parents, which may form a cycle.
const MAX_HIDDEN_PARENT_HOPS: usize = 64;

/// Read-only mirrors of the `deps/clay.h` records that hold Clay's child lists and floating attach
/// targets. Clay keeps no parent links, so `captureHierarchy()` inverts the child lists.
/// The "parent_id" tests below fail if these layouts drift from `clay.h`.
const ClayElementConfig = extern struct {
    const TEXT: u8 = 6;
    const FLOATING: u8 = 2;

    kind: u8,
    config: ?*const anyopaque,
};

const ClayElement = extern struct {
    /// Aliases `textElementData` when the element carries a `TEXT` config.
    children: extern struct { indices: [*c]const i32, len: u16 },
    dimensions: clay.Clay_Dimensions,
    min_dimensions: clay.Clay_Dimensions,
    layout_config: ?*const anyopaque,
    configs: extern struct { len: i32, items: [*c]const ClayElementConfig },
    id: u32,
    root_clip_id: u32,
    tree_root_index: i32,

    fn config(self: *const ClayElement, kind: u8) ?*const anyopaque {
        if (self.configs.len <= 0) return null;
        for (self.configs.items[0..@intCast(self.configs.len)]) |cfg| {
            if (cfg.kind == kind) return cfg.config;
        }
        return null;
    }

    fn childIndices(self: *const ClayElement) []const i32 {
        if (self.children.len == 0 or self.config(ClayElementConfig.TEXT) != null) return &.{};
        return self.children.indices[0..self.children.len];
    }
};

const ClayHashMapItem = extern struct {
    bounding_box: clay.Clay_BoundingBox,
    element_id: clay.Clay_ElementId,
    element: ?[*]const ClayElement,
};

extern "c" fn Clay__GetHashMapItem(id: u32) ?*const ClayHashMapItem;

const ViewportRouteScope = union(enum) {
    any,
    element: struct { rank: u32, allow_higher: bool },
};

/// Passed to `ViewportHooks.describe` so 3D/custom GPU viewports can publish projected 2D
/// handles, targets, and telemetry directly into Kiln's semantic snapshot.
pub const SemanticWriter = struct {
    tree: *SemanticTree,
    clip_bounds: Bounds,
    /// When true, emitted nodes inherit occlusion (for viewports behind a modal barrier or
    /// callers explicitly emitting occluded viewport children). Occluded emitted nodes never
    /// establish a new modal barrier or steal focus from an active node.
    occluded: bool = false,
    /// When set, `emit()` appends in O(1) and `finish()` rotates the emitted slice into this
    /// paint-order index in a single O(N + K) pass so `ViewportHooks.describe` children sit
    /// immediately after their owning `GpuViewport` and behind later floating overlays/modals.
    insert_index: ?usize = null,
    owner_clay_id: u32 = 0,
    paint_rank: u32 = 0,
    owner_disabled: bool = false,
    emitted_count: usize = 0,
    emitted_modal_offset: ?usize = null,
    /// Default `parent_id` for emitted nodes: the owning viewport's annotation, or the viewport's
    /// nearest annotated ancestor when the viewport itself is unannotated or `.hidden`.
    owner_id: ?[]const u8 = null,

    pub fn emit(self: *SemanticWriter, ann: Annotation, bounds: Bounds) void {
        var owned = self.tree.dupeAnnotation(ann);
        const derived = owned.parent_id == null;
        if (derived) owned.parent_id = self.parentFor(owned.id);
        var resolved = buildResolvedNode(
            owned,
            bounds,
            self.clip_bounds,
            self.occluded,
            self.owner_disabled,
        );
        const meta = NodeMeta{ .clay_id = self.owner_clay_id, .paint_rank = self.paint_rank, .parent_derived = derived };
        const idx = self.insert_index orelse {
            _ = self.tree.appendWithMeta(resolved, meta);
            return;
        };
        const clamped_idx = @min(idx, self.tree.nodes.items.len -| self.emitted_count);
        if (self.tree.modal_barrier_index) |m| {
            if (clamped_idx <= m) resolved.occluded = true;
        }
        // Append BEFORE mutating earlier nodes or modal offsets so an OOM leaves tree state clean.
        if (!self.tree.appendRaw(resolved, meta)) return;
        const prev_emitted = self.emitted_count;
        self.applyDeferredState(resolved, clamped_idx, prev_emitted);
        self.emitted_count = prev_emitted + 1;
    }

    fn parentFor(self: *const SemanticWriter, node_id: []const u8) ?[]const u8 {
        const owner = self.owner_id orelse return null;
        return if (std.mem.eql(u8, owner, node_id)) null else owner;
    }

    fn applyDeferredState(self: *SemanticWriter, resolved: ResolvedNode, clamped_idx: usize, prev_emitted: usize) void {
        const items = self.tree.nodes.items;
        const base_len = items.len - 1 - prev_emitted;
        if (resolved.modal and resolved.visible and !resolved.occluded) {
            for (items[0..clamped_idx]) |*prev| prev.occluded = true;
            for (items[base_len .. items.len - 1]) |*prev| prev.occluded = true;
            self.emitted_modal_offset = prev_emitted;
        }
        if (!resolved.focused) return;
        if (resolved.occluded) {
            if (self.tree.focus_id == null) self.tree.setFocus(resolved);
            return;
        }
        for (items[clamped_idx..base_len]) |later| {
            if (later.focused) return;
        }
        self.tree.setFocus(resolved);
    }

    /// Commits any deferred paint-order insertion in one O(N + K) in-place rotation.
    /// Safe and idempotent to call multiple times (no-op when `insert_index == null` or 0 emitted).
    pub fn finish(self: *SemanticWriter) void {
        const count = self.emitted_count;
        if (count == 0) return;
        const idx = self.insert_index orelse return;
        const total = self.tree.nodes.items.len;
        if (count > total) {
            self.emitted_count = 0;
            return;
        }
        const base_len = total - count;
        const clamped_idx = @min(idx, base_len);
        if (clamped_idx < base_len) {
            const rot = (total - clamped_idx) - count;
            std.mem.rotate(ResolvedNode, self.tree.nodes.items[clamped_idx..total], rot);
            std.mem.rotate(NodeMeta, self.tree.meta.items[clamped_idx..total], rot);
        }
        if (self.tree.modal_barrier_index) |m| {
            if (clamped_idx <= m) {
                self.tree.modal_barrier_index = m + count;
            } else if (self.emitted_modal_offset) |moff| {
                self.tree.modal_barrier_index = clamped_idx + moff;
            }
        } else if (self.emitted_modal_offset) |moff| {
            self.tree.modal_barrier_index = clamped_idx + moff;
        }
        self.insert_index = clamped_idx + count;
        self.emitted_count = 0;
        self.emitted_modal_offset = null;
    }
};

fn buildResolvedNode(ann: Annotation, bounds: Bounds, clip: Bounds, occluded: bool, force_disabled: bool) ResolvedNode {
    const vis_bounds = Bounds.intersect(bounds, clip);
    const vis = vis_bounds.w > 0.0 and vis_bounds.h > 0.0;
    return .{
        .id = ann.id,
        .role = ann.role,
        .label = ann.label,
        .value = ann.value,
        .bounds = bounds,
        .visible_bounds = vis_bounds,
        .visible = vis,
        .clipped = !vis or !contains(clip, bounds),
        .occluded = occluded,
        .focused = ann.focused,
        .disabled = ann.disabled or force_disabled,
        .modal = ann.modal,
        .privacy = ann.privacy,
        .actions = ann.actions,
        .meta_json = ann.meta_json,
        .parent_id = ann.parent_id,
        .value_min = ann.value_min,
        .value_max = ann.value_max,
        .value_now = ann.value_now,
        .checked = ann.checked,
        .selected = ann.selected,
    };
}

pub const SemanticTree = struct {
    arena: std.heap.ArenaAllocator,
    pending: std.ArrayList(PendingEntry) = .empty,
    nodes: std.ArrayList(ResolvedNode) = .empty,
    meta: std.ArrayList(NodeMeta) = .empty,
    clay_element_ids: []u32 = &.{},
    clay_element_ranks: []u32 = &.{},
    /// Parent element index per Clay element index (`NO_ELEMENT` = root), always lower than the
    /// child's own index. Floating elements parent to their attach target.
    clay_element_parents: []u32 = &.{},
    /// 1-based `pending` index of the annotation naming each Clay element (`0` = none).
    clay_element_owners: []u32 = &.{},
    focus_id: ?[]const u8 = null,
    focus_privacy: Privacy = .public,
    modal_barrier_index: ?usize = null,
    /// Number of nodes already present in `nodes` when `resolve()` ran, so `viewportWriter()`
    /// does not treat pre-resolve rank-0 nodes as painting above ranked Clay elements.
    pre_resolve_len: usize = 0,
    /// Set to `true` when Clay truncates the layout or a semantic arena allocation fails
    /// (`dupe`, `annotate`, `resolve`, `appendResolved`, `SemanticWriter.emit`).
    /// Reset to `false` on `reset()`. Privacy-sensitive capture/probe paths fail closed while `true`.
    truncated: bool = false,

    pub fn init(allocator: std.mem.Allocator) SemanticTree {
        return .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    }

    pub fn deinit(self: *SemanticTree) void {
        self.arena.deinit();
    }

    pub fn reset(self: *SemanticTree) void {
        _ = self.arena.reset(.retain_capacity);
        self.pending = .empty;
        self.nodes = .empty;
        self.meta = .empty;
        self.clay_element_ids = &.{};
        self.clay_element_ranks = &.{};
        self.clay_element_parents = &.{};
        self.clay_element_owners = &.{};
        self.focus_id = null;
        self.focus_privacy = .public;
        self.modal_barrier_index = null;
        self.pre_resolve_len = 0;
        self.truncated = false;
    }

    fn setFocus(self: *SemanticTree, node: ResolvedNode) void {
        self.focus_id = node.id;
        self.focus_privacy = node.privacy;
    }

    fn dupe(self: *SemanticTree, s: []const u8) []const u8 {
        if (s.len == 0) return "";
        return self.arena.allocator().dupe(u8, s) catch {
            self.truncated = true;
            return "";
        };
    }

    fn dupeOpt(self: *SemanticTree, opt: ?[]const u8) ?[]const u8 {
        const s = opt orelse return null;
        if (s.len == 0) return null;
        return self.arena.allocator().dupe(u8, s) catch {
            self.truncated = true;
            return null;
        };
    }

    fn dupeAnnotation(self: *SemanticTree, ann: Annotation) Annotation {
        var copy = ann;
        copy.id = self.dupe(ann.id);
        copy.label = self.dupe(ann.label);
        copy.value = self.dupe(ann.value);
        copy.meta_json = self.dupeOpt(ann.meta_json);
        copy.parent_id = self.dupeOpt(ann.parent_id);
        return copy;
    }

    /// Annotate a Clay element during layout. Resolved after `endLayout()`.
    pub fn annotate(self: *SemanticTree, clay_id: clay.Clay_ElementId, ann: Annotation) void {
        self.pending.append(self.arena.allocator(), .{
            .clay_id = clay_id,
            .ann = self.dupeAnnotation(ann),
        }) catch {
            self.truncated = true;
        };
    }

    pub fn appendResolved(self: *SemanticTree, node: ResolvedNode) void {
        _ = self.appendWithMeta(node, .{});
    }

    fn appendRaw(self: *SemanticTree, node: ResolvedNode, m: NodeMeta) bool {
        const a = self.arena.allocator();
        self.nodes.ensureUnusedCapacity(a, 1) catch {
            self.truncated = true;
            return false;
        };
        self.meta.ensureUnusedCapacity(a, 1) catch {
            self.truncated = true;
            return false;
        };
        self.nodes.appendAssumeCapacity(node);
        self.meta.appendAssumeCapacity(m);
        return true;
    }

    fn appendWithMeta(self: *SemanticTree, node: ResolvedNode, m: NodeMeta) bool {
        if (!self.appendRaw(node, m)) return false;
        const new_idx = self.nodes.items.len - 1;
        if (node.modal and node.visible and !node.occluded) {
            for (self.nodes.items[0..new_idx]) |*prev| prev.occluded = true;
            self.modal_barrier_index = new_idx;
        }
        if (node.focused and (!node.occluded or self.focus_id == null)) self.setFocus(node);
        return true;
    }

    /// Returns the Clay element ID associated with a resolved node pointer belonging to this tree
    /// (including `ViewportHooks.describe` nodes, which inherit their owning viewport's Clay ID),
    /// or `0` if none.
    pub fn clayIdForNode(self: *const SemanticTree, node: *const ResolvedNode) u32 {
        if (self.nodes.items.len == 0) return 0;
        const base = @intFromPtr(self.nodes.items.ptr);
        const ptr = @intFromPtr(node);
        const stride = @sizeOf(ResolvedNode);
        if (ptr < base) return 0;
        const off = ptr - base;
        if (off % stride != 0) return 0;
        const idx = off / stride;
        return if (idx < self.meta.items.len) self.meta.items[idx].clay_id else 0;
    }

    /// O(1) Clay paint-rank lookup for `clay_id` using `layout`'s element hash map and the
    /// paint-rank table captured during `resolve(layout)`. Returns `0` if unknown.
    pub fn clayPaintRank(self: *const SemanticTree, layout: *clay_mod.LayoutContext, clay_id: u32) u32 {
        return unpackRank(self.clayPackedRank(layout, clay_id));
    }

    fn clayPackedRank(self: *const SemanticTree, layout: *clay_mod.LayoutContext, clay_id: u32) u32 {
        const elem_idx = layout.elementIndex(clay_id) orelse return 0;
        return if (elem_idx < self.clay_element_ranks.len) self.clay_element_ranks[elem_idx] else 0;
    }

    fn packedRankForClayId(self: *const SemanticTree, clay_id: u32) u32 {
        if (clay_id == 0) return 0;
        for (self.clay_element_ids, 0..) |cid, idx| {
            if (cid == clay_id) return self.clay_element_ranks[idx];
        }
        return 0;
    }

    /// Creates a `SemanticWriter` anchored at the exact Clay paint rank of `clay_id` (even when
    /// the viewport itself is unannotated or wrapped in another annotated container), so
    /// `ViewportHooks.describe` children inherit paint order, modal occlusion, and disabled state
    /// relative to their owning viewport and later floating overlays. Call `writer.finish()` after emitting.
    pub fn viewportWriter(self: *SemanticTree, clay_id: u32, clip_bounds: Bounds) SemanticWriter {
        const vp_packed = self.packedRankForClayId(clay_id);
        const vp_rank = unpackRank(vp_packed);
        var owner_disabled = false;
        var last_owner_idx: ?usize = null;
        if (clay_id != 0) {
            for (self.meta.items, 0..) |m, i| {
                if (m.clay_id == clay_id) {
                    last_owner_idx = i;
                    if (self.nodes.items[i].disabled) owner_disabled = true;
                }
            }
        }
        const insert_index = self.findViewportInsertIndex(vp_rank, last_owner_idx);
        const occluded = blk: {
            const m = self.modal_barrier_index orelse break :blk false;
            if (insert_index) |idx| break :blk idx <= m;
            if (last_owner_idx) |owner_idx| break :blk self.nodes.items[owner_idx].occluded;
            break :blk vp_rank == 0 and self.truncated;
        };
        return .{
            .tree = self,
            .clip_bounds = clip_bounds,
            .occluded = occluded,
            .insert_index = insert_index,
            .owner_clay_id = clay_id,
            .paint_rank = vp_packed,
            .owner_disabled = owner_disabled,
            .owner_id = self.ownerIdForClayId(clay_id),
        };
    }

    fn ownerIdForClayId(self: *const SemanticTree, clay_id: u32) ?[]const u8 {
        if (clay_id == 0 or self.clay_element_owners.len == 0) return null;
        const idx = std.mem.findScalar(u32, self.clay_element_ids, clay_id) orelse return null;
        return self.nearestOwnerId(@intCast(idx), "");
    }

    /// `id` of the closest nameable annotation at or above Clay element `start`, skipping `self_id`.
    /// Terminates because every parent index is lower than its child's.
    fn nearestOwnerId(self: *const SemanticTree, start: u32, self_id: []const u8) ?[]const u8 {
        var idx = start;
        while (idx != NO_ELEMENT) : (idx = self.clay_element_parents[idx]) {
            const owner = self.clay_element_owners[idx];
            if (owner == 0) continue;
            const owner_id = self.pending.items[owner - 1].ann.id;
            if (!std.mem.eql(u8, owner_id, self_id)) return owner_id;
        }
        return null;
    }

    fn findViewportInsertIndex(self: *const SemanticTree, vp_rank: u32, last_owner_idx: ?usize) ?usize {
        if (vp_rank != 0) {
            const scan_start = @min(self.pre_resolve_len, self.meta.items.len);
            for (self.meta.items[scan_start..], scan_start..) |m, i| {
                const ur = unpackRank(m.paint_rank);
                if ((if (ur == 0) std.math.maxInt(u32) else ur) > vp_rank) return i;
            }
            return null;
        }
        const owner_idx = last_owner_idx orelse return null;
        return if (owner_idx + 1 < self.nodes.items.len) owner_idx + 1 else null;
    }

    fn capturePaintRanks(self: *SemanticTree, layout: *clay_mod.LayoutContext) void {
        const elem_count = layout.elementCount();
        if (elem_count <= 0) return;
        const a = self.arena.allocator();
        const n: usize = @intCast(elem_count);
        const ids = a.alloc(u32, n) catch {
            self.truncated = true;
            return;
        };
        const ranks = a.alloc(u32, n) catch {
            self.truncated = true;
            return;
        };
        const filled = layout.fillPaintRanks(ids, ranks);
        self.clay_element_ids = ids[0..filled];
        self.clay_element_ranks = ranks[0..filled];
    }

    /// Inverts Clay's child lists into `clay_element_parents` and records which annotation names
    /// each element. Leaves both tables empty (so no parent is derived) if Clay has no usable layout.
    fn captureHierarchy(self: *SemanticTree, layout: *clay_mod.LayoutContext) void {
        const ids = self.clay_element_ids;
        if (ids.len == 0 or self.pending.items.len == 0) return;
        const root_idx = layout.elementIndex(ids[0]) orelse return;
        if (root_idx != 0) return;
        const root_item = Clay__GetHashMapItem(ids[0]) orelse return;
        const elements = (root_item.element orelse return)[0..ids.len];

        const a = self.arena.allocator();
        const parents = a.alloc(u32, ids.len) catch {
            self.truncated = true;
            return;
        };
        const owners = a.alloc(u32, ids.len) catch {
            self.truncated = true;
            return;
        };
        @memset(parents, NO_ELEMENT);
        @memset(owners, 0);
        for (elements, ids, 0..) |*el, expected_id, i| {
            if (el.id != expected_id) return;
            linkElement(layout, parents, el, i);
        }
        for (self.pending.items, 1..) |entry, n| {
            if (entry.ann.privacy == .hidden or entry.ann.id.len == 0) continue;
            const idx = layout.elementIndex(entry.clay_id.id) orelse continue;
            if (idx < owners.len) owners[idx] = @intCast(n);
        }
        self.clay_element_parents = parents;
        self.clay_element_owners = owners;
    }

    fn linkElement(layout: *clay_mod.LayoutContext, parents: []u32, el: *const ClayElement, i: usize) void {
        for (el.childIndices()) |child_raw| {
            const child = std.math.cast(usize, child_raw) orelse continue;
            if (child > i and child < parents.len) parents[child] = @intCast(i);
        }
        // Floating elements are paint-tree roots, absent from every child list.
        const raw = el.config(ClayElementConfig.FLOATING) orelse return;
        const floating: *const clay.Clay_FloatingElementConfig = @ptrCast(@alignCast(raw));
        const target = layout.elementIndex(floating.parentId) orelse return;
        if (target < i) parents[i] = @intCast(target);
    }

    fn resolvePending(self: *const SemanticTree, layout: *clay_mod.LayoutContext, entry: PendingEntry) ResolvedNode {
        var node = resolveEntry(layout, entry);
        if (node.parent_id != null or self.clay_element_parents.len == 0) return node;
        const idx = layout.elementIndex(entry.clay_id.id) orelse return node;
        if (idx < self.clay_element_parents.len) {
            node.parent_id = self.nearestOwnerId(self.clay_element_parents[idx], node.id);
        }
        return node;
    }

    /// Resolves all pending Clay annotations against post-layout bounding boxes, nested Clay
    /// scissor/scroll clip ancestors, and exact Clay `zIndex` + tree pre-order paint order.
    /// Fills each node's `parent_id` from Clay's element hierarchy unless the annotation set one.
    pub fn resolve(self: *SemanticTree, layout: *clay_mod.LayoutContext) void {
        if (layout.isTruncated()) self.truncated = true;
        self.capturePaintRanks(layout);
        self.captureHierarchy(layout);
        self.pre_resolve_len = self.nodes.items.len;
        const pending_len = self.pending.items.len;
        if (pending_len == 0) return;

        const SortItem = struct {
            node: ResolvedNode,
            meta: NodeMeta,
            orig_idx: usize,

            fn lessThan(_: void, lhs: @This(), rhs: @This()) bool {
                const lr_raw = unpackRank(lhs.meta.paint_rank);
                const rr_raw = unpackRank(rhs.meta.paint_rank);
                const lr: u32 = if (lr_raw == 0) std.math.maxInt(u32) else lr_raw;
                const rr: u32 = if (rr_raw == 0) std.math.maxInt(u32) else rr_raw;
                return if (lr != rr) lr < rr else lhs.orig_idx < rhs.orig_idx;
            }
        };

        const items = self.arena.allocator().alloc(SortItem, pending_len) catch {
            self.truncated = true;
            self.clay_element_ids = &.{};
            self.clay_element_ranks = &.{};
            for (self.pending.items) |entry| {
                _ = self.appendWithMeta(self.resolvePending(layout, entry), .{ .clay_id = entry.clay_id.id, .parent_derived = entry.ann.parent_id == null });
            }
            return;
        };

        for (self.pending.items, 0..) |entry, idx| {
            items[idx] = .{
                .node = self.resolvePending(layout, entry),
                .meta = .{
                    .clay_id = entry.clay_id.id,
                    .paint_rank = self.clayPackedRank(layout, entry.clay_id.id),
                    .parent_derived = entry.ann.parent_id == null,
                },
                .orig_idx = idx,
            };
        }
        std.mem.sortUnstable(SortItem, items, {}, SortItem.lessThan);
        for (items) |it| _ = self.appendWithMeta(it.node, it.meta);
    }

    fn resolveEntry(layout: *clay_mod.LayoutContext, entry: PendingEntry) ResolvedNode {
        if (layout.resolveElementBox(entry.clay_id)) |box| {
            return buildResolvedNode(
                entry.ann,
                .{ .x = box.x, .y = box.y, .w = box.w, .h = box.h },
                .{ .x = box.clip_x, .y = box.clip_y, .w = box.clip_w, .h = box.clip_h },
                false,
                false,
            );
        }
        const empty = Bounds{ .x = 0, .y = 0, .w = 0, .h = 0 };
        return buildResolvedNode(entry.ann, empty, empty, false, false);
    }

    /// Focused node ID suitable for external/agent snapshots (`null` if focused node is `.hidden`).
    pub fn publicFocusId(self: *const SemanticTree) ?[]const u8 {
        return if (self.focus_privacy == .hidden) null else self.focus_id;
    }

    /// Direct exact-ID lookup across all resolved nodes (for internal app/test queries).
    pub fn find(self: *const SemanticTree, target_id: []const u8) ?*const ResolvedNode {
        for (self.nodes.items) |*n| {
            if (std.mem.eql(u8, n.id, target_id)) return n;
        }
        return null;
    }

    /// Agent-safe target lookup by exact `id` or `label`, skipping `.hidden` nodes and
    /// rejecting ambiguous matches (duplicate ids, duplicate labels, or an id matching
    /// another node's label).
    pub fn resolveTarget(self: *const SemanticTree, query: []const u8) TargetResolution {
        if (query.len == 0) return .not_found;
        var id_match: ?*const ResolvedNode = null;
        var label_match: ?*const ResolvedNode = null;
        for (self.nodes.items) |*n| {
            if (n.privacy == .hidden) continue;
            if (std.mem.eql(u8, n.id, query)) {
                if (id_match != null) return .ambiguous;
                id_match = n;
            }
            if (n.label.len > 0 and std.mem.eql(u8, n.label, query)) {
                if (label_match != null) return .ambiguous;
                label_match = n;
            }
        }
        if (id_match) |by_id| {
            if (label_match) |by_label| if (by_label != by_id) return .ambiguous;
            return .{ .found = by_id };
        }
        return if (label_match) |by_label| .{ .found = by_label } else .not_found;
    }

    /// Returns the topmost visible, non-occluded, non-disabled interactive node
    /// (`actions.any() == true`) whose `visible_bounds` contains `(x, y)`.
    pub fn hitTest(self: *const SemanticTree, x: f32, y: f32) ?*const ResolvedNode {
        return self.hitTestImpl(x, y, true);
    }

    /// Returns the topmost visible, non-occluded, non-disabled node (interactive or not)
    /// whose `visible_bounds` contains `(x, y)`.
    pub fn hitTestAll(self: *const SemanticTree, x: f32, y: f32) ?*const ResolvedNode {
        return self.hitTestImpl(x, y, false);
    }

    fn hitTestImpl(self: *const SemanticTree, x: f32, y: f32, interactive_only: bool) ?*const ResolvedNode {
        const min_idx = self.modal_barrier_index orelse 0;
        var i = self.nodes.items.len;
        while (i > min_idx) {
            i -= 1;
            const n = &self.nodes.items[i];
            if (!n.visible or n.occluded or n.disabled) continue;
            if (interactive_only and !n.actions.any()) continue;
            if (n.visible_bounds.containsPoint(x, y)) return n;
        }
        return null;
    }

    fn hasViewportBelow(self: *const SemanticTree, upper_idx: usize, min_idx: usize, x: f32, y: f32) bool {
        var j = upper_idx;
        while (j > min_idx) {
            j -= 1;
            const lower = &self.nodes.items[j];
            if (lower.visible and !lower.occluded and lower.role.isViewport() and lower.visible_bounds.containsPoint(x, y)) return true;
        }
        return false;
    }

    fn blocksViewportRouting(self: *const SemanticTree, idx: usize, min_idx: usize, x: f32, y: f32, known_over_viewport: bool) bool {
        const n = &self.nodes.items[idx];
        if (n.modal or n.disabled or n.actions.any()) return true;
        return switch (n.role) {
            .button, .slider, .toggle, .input, .tab, .list_item, .dialog, .list, .grid, .link => true,
            .panel => known_over_viewport or isFloatingRank(self.meta.items[idx].paint_rank) or self.hasViewportBelow(idx, min_idx, x, y),
            .viewport, .viewport_object => false,
            else => false,
        };
    }

    fn hasDisabledViewportAtRank(self: *const SemanticTree, upper_idx: usize, min_idx: usize, rank: u32, x: f32, y: f32) bool {
        if (rank == 0) return false;
        var j = upper_idx;
        while (j > min_idx) {
            j -= 1;
            if (unpackRank(self.meta.items[j].paint_rank) != rank) break;
            const lower = &self.nodes.items[j];
            if (lower.visible and !lower.occluded and lower.role.isViewport() and lower.disabled and lower.visible_bounds.containsPoint(x, y)) return true;
        }
        return false;
    }

    /// Returns true when a pointer or wheel event at logical `(x, y)` may route to a
    /// `GpuViewport` without being intercepted by an active modal barrier or an overlying
    /// non-viewport semantic node.
    pub fn canRouteToViewport(self: *const SemanticTree, x: f32, y: f32) bool {
        return self.scanViewportRoute(.any, x, y);
    }

    /// Per-element Clay-aware viewport routing gate for a specific `GpuViewport` Clay element
    /// (`vp_elem_id`) during raw pointer routing.
    pub fn canRouteToViewportElement(
        self: *const SemanticTree,
        layout: *clay_mod.LayoutContext,
        vp_elem_id: u32,
        x: f32,
        y: f32,
    ) bool {
        return self.canRouteToViewportElementImpl(layout, vp_elem_id, x, y, true, true);
    }

    /// Variant of `canRouteToViewportElement` for callers (such as `Renderer`) that have
    /// already verified containment against the viewport's effective (possibly group-moved)
    /// clip and logical bounds, keeping modal-barrier and occlusion checks intact.
    pub fn canRouteToViewportElementWithEffectiveClip(
        self: *const SemanticTree,
        layout: *clay_mod.LayoutContext,
        vp_elem_id: u32,
        x: f32,
        y: f32,
    ) bool {
        return self.canRouteToViewportElementImpl(layout, vp_elem_id, x, y, true, false);
    }

    /// Strict targeted-action variant of `canRouteToViewportElement`: also returns `false` if
    /// another visible viewport overlaps `vp_elem_id` at `(x, y)` from a higher paint rank.
    pub fn canRouteToViewportTarget(
        self: *const SemanticTree,
        layout: *clay_mod.LayoutContext,
        vp_elem_id: u32,
        x: f32,
        y: f32,
    ) bool {
        return self.canRouteToViewportElementImpl(layout, vp_elem_id, x, y, false, true);
    }

    fn canRouteToViewportElementImpl(
        self: *const SemanticTree,
        layout: *clay_mod.LayoutContext,
        vp_elem_id: u32,
        x: f32,
        y: f32,
        allow_higher_viewport: bool,
        check_clay_clip: bool,
    ) bool {
        if (self.truncated) return false;
        if (vp_elem_id != 0) {
            const hits = if (check_clay_clip)
                layout.pointHitsElement(vp_elem_id, x, y)
            else
                layout.pointHitsElementWithEffectiveClip(vp_elem_id, x, y);
            if (!hits) return false;
        }

        const vp_rank = self.clayPaintRank(layout, vp_elem_id);
        if (vp_rank == 0) return self.scanViewportRoute(.any, x, y);
        if (self.modalBlocksRank(vp_rank)) return false;
        return self.scanViewportRoute(.{ .element = .{ .rank = vp_rank, .allow_higher = allow_higher_viewport } }, x, y);
    }

    fn modalBlocksRank(self: *const SemanticTree, vp_rank: u32) bool {
        const m = self.modal_barrier_index orelse return false;
        if (m >= self.meta.items.len) return false;
        const mr = unpackRank(self.meta.items[m].paint_rank);
        return mr == 0 or mr > vp_rank;
    }

    fn scanViewportRoute(self: *const SemanticTree, scope: ViewportRouteScope, x: f32, y: f32) bool {
        if (self.truncated) return false;
        const min_idx = self.modal_barrier_index orelse 0;
        var i = self.nodes.items.len;
        while (i > min_idx) {
            i -= 1;
            const rank = unpackRank(self.meta.items[i].paint_rank);
            if (scope == .element and rank != 0 and rank < scope.element.rank) break;
            const n = &self.nodes.items[i];
            if (!n.visible or n.occluded or !n.visible_bounds.containsPoint(x, y)) continue;
            if (n.role.isViewport()) {
                switch (scope) {
                    .any => return !n.disabled and !self.hasDisabledViewportAtRank(i, min_idx, rank, x, y),
                    .element => |el| {
                        if (rank == el.rank and n.disabled) return false;
                        if (rank != el.rank and !el.allow_higher) return false;
                        continue;
                    },
                }
            }
            const known_over = scope == .element and rank != 0;
            if (self.blocksViewportRouting(i, min_idx, x, y, known_over)) return false;
        }
        return scope == .element or self.modal_barrier_index == null;
    }

    /// `parent_id` of node `idx` with `.hidden` ancestors skipped, so a caller-supplied parent can
    /// never disclose a hidden node's `id`.
    fn publicParentId(self: *const SemanticTree, idx: usize) ?[]const u8 {
        var parent = self.nodes.items[idx].parent_id orelse return null;
        if (idx < self.meta.items.len and self.meta.items[idx].parent_derived) return parent;
        for (0..MAX_HIDDEN_PARENT_HOPS) |_| {
            const hidden = self.hiddenOnlyNode(parent) orelse return parent;
            parent = hidden.parent_id orelse return null;
        }
        return null;
    }

    fn hiddenOnlyNode(self: *const SemanticTree, target_id: []const u8) ?*const ResolvedNode {
        var hidden: ?*const ResolvedNode = null;
        for (self.nodes.items) |*n| {
            if (!std.mem.eql(u8, n.id, target_id)) continue;
            if (n.privacy != .hidden) return null;
            if (hidden == null) hidden = n;
        }
        return hidden;
    }

    /// Writes semantic nodes as a JSON array.
    /// `include_clipped` includes off-screen/clipped nodes (`!visible`), while nodes marked
    /// `privacy == .hidden` are always omitted and `privacy == .secret` nodes redact `value`
    /// and omit `meta_json`, `value_min`/`value_max`/`value_now`, `checked`, and `selected`.
    /// `parent_id` and the numeric/state fields are emitted only when set; `parent_id` may name a
    /// node omitted from this array because it is clipped.
    pub fn writeNodesJson(self: *const SemanticTree, writer: *std.Io.Writer, include_clipped: bool) !void {
        try writer.writeByte('[');
        var first = true;
        for (self.nodes.items, 0..) |n, idx| {
            if (n.privacy == .hidden or (!include_clipped and !n.visible)) continue;
            if (!first) try writer.writeByte(',');
            first = false;
            try writeSingleNodeJson(writer, n, self.publicParentId(idx));
        }
        try writer.writeByte(']');
    }
};

fn writeStateJson(writer: *std.Io.Writer, n: ResolvedNode) !void {
    inline for (.{ "checked", "selected" }) |field| {
        if (@field(n, field)) |v| try writer.print(",\"" ++ field ++ "\":{}", .{v});
    }
    inline for (.{ "value_min", "value_max", "value_now" }) |field| {
        // JSON has no NaN/Infinity literal.
        if (@field(n, field)) |v| if (std.math.isFinite(v)) try writer.print(",\"" ++ field ++ "\":{d}", .{v});
    }
}

fn writeSingleNodeJson(writer: *std.Io.Writer, n: ResolvedNode, parent_id: ?[]const u8) !void {
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.print(",\"role\":\"{s}\",\"label\":", .{n.role.name()});
    try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(if (n.privacy == .secret) REDACTED_VALUE else n.value, .{}, writer);
    try writer.print(
        ",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible_bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"clipped\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}",
        .{
            n.bounds.x,         n.bounds.y,         n.bounds.w,         n.bounds.h,
            n.visible_bounds.x, n.visible_bounds.y, n.visible_bounds.w, n.visible_bounds.h,
            n.visible,          n.clipped,          n.occluded,         n.focused,
            n.disabled,
        },
    );
    if (n.modal) try writer.writeAll(",\"modal\":true");
    if (n.privacy == .secret) try writer.writeAll(",\"privacy\":\"secret\"");
    if (parent_id) |p| {
        try writer.writeAll(",\"parent_id\":");
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
    }
    if (n.privacy != .secret) try writeStateJson(writer, n);
    try writer.writeAll(",\"actions\":[");
    var afirst = true;
    inline for (.{ "click", "adjust", "drag", "focus", "text" }) |act| {
        if (@field(n.actions, act)) {
            if (!afirst) try writer.writeByte(',');
            afirst = false;
            try writer.writeAll("\"" ++ act ++ "\"");
        }
    }
    try writer.writeByte(']');
    if (n.privacy != .secret) {
        if (n.meta_json) |m| if (m.len > 0) {
            try writer.writeAll(",\"meta\":");
            try writer.writeAll(m);
        };
    }
    try writer.writeByte('}');
}

fn contains(outer: Bounds, inner: Bounds) bool {
    return inner.x >= outer.x - 0.5 and inner.y >= outer.y - 0.5 and
        inner.x + inner.w <= outer.x + outer.w + 0.5 and inner.y + inner.h <= outer.y + outer.h + 0.5;
}

fn dummyMeasure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.Clay_Dimensions {
    return .{ .width = 40, .height = @floatFromInt(sz) };
}

fn testOpenRoot(dir: ?clay.Clay_LayoutDirection) void {
    clay_mod.openElement(.{
        .id = clay_mod.id("root"),
        .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() }, .layoutDirection = dir orelse clay.CLAY_LEFT_TO_RIGHT },
    });
}

fn testFixed(name: []const u8, w: f32, h: f32) clay.Clay_ElementId {
    const cid = clay_mod.id(name);
    clay_mod.openElement(.{ .id = cid, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(w), .height = clay_mod.sizingFixed(h) } } });
    return cid;
}

fn testGrow(name: []const u8) clay.Clay_ElementId {
    const cid = clay_mod.id(name);
    clay_mod.openElement(.{ .id = cid, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
    return cid;
}

fn testFloat(name: []const u8, x: f32, y: f32, w: f32, h: f32, z: i16) clay.Clay_ElementId {
    const cid = clay_mod.id(name);
    clay_mod.openElement(.{
        .id = cid,
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(w), .height = clay_mod.sizingFixed(h) } },
        .floating = .{ .offset = .{ .x = x, .y = y }, .zIndex = z, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
    });
    return cid;
}

fn testEmitVp(tree: *SemanticTree, vp_clay_id: u32, clip: Bounds, node: Annotation, bounds: Bounds) void {
    var vw = tree.viewportWriter(vp_clay_id, clip);
    vw.emit(node, bounds);
    vw.finish();
}

fn testResolvedNode(id: []const u8, role: Role, b: Bounds, opts: struct { label: []const u8 = "", value: []const u8 = "", privacy: Privacy = .public, modal: bool = false, focused: bool = false, occluded: bool = false, actions: ActionFlags = .{} }) ResolvedNode {
    return .{
        .id = id,
        .role = role,
        .label = opts.label,
        .value = opts.value,
        .bounds = b,
        .visible_bounds = b,
        .visible = true,
        .clipped = false,
        .occluded = opts.occluded,
        .focused = opts.focused,
        .disabled = false,
        .modal = opts.modal,
        .privacy = opts.privacy,
        .actions = opts.actions,
    };
}

fn testValidateJson(tree: *const SemanticTree, include_hidden: bool) ![]u8 {
    var json_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    errdefer json_buf.deinit();
    try tree.writeNodesJson(&json_buf.writer, include_hidden);
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_buf.written(), .{});
    parsed.deinit();
    return try json_buf.toOwnedSlice();
}

test "SemanticTree resolves Clay bounds and emits clean JSON" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    tree.reset();
    clay_mod.openElement(.{
        .id = clay_mod.id("root"),
        .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() }, .padding = clay_mod.paddingAll(24) },
    });
    const btn_id = testFixed("export.render_4k", 180, 44);
    tree.annotate(btn_id, .{ .id = "export.render_4k", .role = .button, .label = "Render 4K", .focused = true, .actions = .{ .click = true } });
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();

    tree.resolve(layout);
    const node = tree.find("export.render_4k").?;
    try std.testing.expect(node.visible and !node.clipped and !node.occluded);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), node.bounds.x, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 180.0), node.visible_bounds.w, 0.5);
    try std.testing.expectEqualStrings("export.render_4k", tree.publicFocusId().?);

    const json = try testValidateJson(&tree, false);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.find(u8, json, "\"id\":\"export.render_4k\"") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"actions\":[\"click\"]") != null);
}

test "unclipped floating secrets escape the parent scissor but retain local clips" {
    const session = @import("../headless/session.zig");
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, dummyMeasure, null);
    defer layout.deinit();
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    clay_mod.openElement(.{
        .id = clay_mod.id("parent"),
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(40), .height = clay_mod.sizingFixed(40) } },
        .clip = .{ .horizontal = true, .vertical = true },
    });
    const popup = clay_mod.id("popup");
    clay_mod.openElement(.{
        .id = popup,
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(150), .height = clay_mod.sizingFixed(80) } },
        .floating = .{ .attachTo = clay.CLAY_ATTACH_TO_PARENT, .clipTo = clay.CLAY_CLIP_TO_NONE, .offset = .{ .x = 90, .y = 80 }, .zIndex = 1 },
    });
    tree.annotate(popup, .{ .id = "popup", .role = .dialog, .privacy = .secret });
    const child = testFixed("child", 50, 80);
    tree.annotate(child, .{ .id = "child", .role = .input, .privacy = .secret, .actions = .{ .click = true } });
    clay_mod.closeElement();
    clay_mod.openElement(.{
        .id = clay_mod.id("local"),
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(30) } },
        .clip = .{ .vertical = true },
    });
    const field = testFixed("field", 100, 80);
    tree.annotate(field, .{ .id = "field", .role = .input, .privacy = .secret, .actions = .{ .click = true } });
    for (0..4) |_| clay_mod.closeElement();
    _ = layout.endLayout();
    tree.resolve(layout);

    try std.testing.expect(!tree.truncated);
    for ([_]clay.Clay_ElementId{ popup, child }) |target| {
        const box = layout.resolveElementBox(target).?;
        try std.testing.expectEqual(@as(f32, 400), box.clip_w);
        try std.testing.expectEqual(@as(f32, 300), box.clip_h);
        try std.testing.expect(layout.pointHitsElement(target.id, 100, 120));
    }
    const node = tree.find("popup").?;
    try std.testing.expect(node.visible and !node.clipped);
    try std.testing.expectEqual([4]usize{ 180, 160, 480, 320 }, session.nodePhysicalRect(node.*, 800, 600, 2).?);
    try std.testing.expectEqualStrings("child", tree.hitTest(100, 120).?.id);
    const local = tree.find("field").?;
    try std.testing.expect(local.visible and local.clipped);
    try std.testing.expectEqual([4]usize{ 280, 160, 480, 220 }, session.nodePhysicalRect(local.*, 800, 600, 2).?);
    try std.testing.expect(layout.pointHitsElement(field.id, 160, 100));
    try std.testing.expect(!layout.pointHitsElement(field.id, 160, 120));
    try std.testing.expect(tree.hitTest(160, 120) == null);
}

test "single-axis semantic clips leave overflow on the other axis visible and interactive" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, dummyMeasure, null);
    defer layout.deinit();
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    for ([_]bool{ true, false }) |horizontal| {
        tree.reset();
        layout.beginLayout();
        clay_mod.openElement(.{
            .id = clay_mod.id("clip"),
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(100) } },
            .clip = .{ .horizontal = horizontal, .vertical = !horizontal },
        });
        const target = testFixed("target", 160, 160);
        tree.annotate(target, .{ .id = "target", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        const node = tree.find("target").?;
        try std.testing.expect(node.visible and node.clipped);
        try std.testing.expectEqual(@as(f32, if (horizontal) 100 else 160), node.visible_bounds.w);
        try std.testing.expectEqual(@as(f32, if (horizontal) 160 else 100), node.visible_bounds.h);
        try std.testing.expectEqual(horizontal, tree.hitTest(50, 130) != null);
        try std.testing.expectEqual(!horizontal, tree.hitTest(130, 50) != null);
        try std.testing.expectEqual(horizontal, layout.pointHitsElement(target.id, 50, 130));
        try std.testing.expectEqual(!horizontal, layout.pointHitsElement(target.id, 130, 50));
    }
}

test "element overflow truncates semantics even without annotations and the next frame resolves fresh IDs" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .max_elements = 16 }, dummyMeasure, null);
    defer layout.deinit();
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    for (0..20) |i| {
        clay_mod.openElement(.{ .id = clay_mod.idIndexed("item", @intCast(i)) });
        clay_mod.closeElement();
    }
    // The element warning is already set before EndLayout reports the error.
    try std.testing.expect(layout.isTruncated());
    _ = layout.endLayout();
    tree.resolve(layout);
    try std.testing.expect(layout.isTruncated() and tree.truncated);
    try std.testing.expectEqual(clay.CLAY_ERROR_TYPE_ELEMENTS_CAPACITY_EXCEEDED, layout.lastError().?);

    tree.reset();
    layout.beginLayout();
    try std.testing.expect(!layout.isTruncated());
    try std.testing.expectEqual(null, layout.lastError());
    const target = testFixed("fresh", 80, 40);
    tree.annotate(target, .{ .id = "fresh", .role = .button, .actions = .{ .click = true } });
    clay_mod.closeElement();
    _ = layout.endLayout();
    tree.resolve(layout);
    try std.testing.expect(!layout.isTruncated() and !tree.truncated);
    try std.testing.expectEqualStrings("fresh", tree.hitTest(20, 20).?.id);
}

test "SemanticTree intersects nested Clay clip/scroll containers for visible and hitTest" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    tree.reset();
    clay_mod.openElement(.{
        .id = clay_mod.id("root"),
        .layout = .{
            .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() },
            .padding = .{ .left = 40, .top = 100, .right = 0, .bottom = 0 },
        },
    });
    // Vertical clip box at (40, 100, 300, 120) scrolled up by 100px:
    // item0 (y=0..60) -> completely above clip y=100
    // item1 (y=60..120) -> top 40px clipped, bottom 20px visible at y=100..120
    // item2 (y=120..180) -> fully visible at y=120..180
    // item3 (y=180..240) -> bottom 20px clipped, visible at y=180..220
    // item4 (y=240..300) -> completely below clip y=220
    clay_mod.openElement(.{
        .id = clay_mod.id("scroll_panel"),
        .layout = .{
            .sizing = .{ .width = clay_mod.sizingFixed(300), .height = clay_mod.sizingFixed(120) },
            .layoutDirection = clay.CLAY_TOP_TO_BOTTOM,
        },
        .clip = .{ .vertical = true, .childOffset = .{ .x = 0, .y = -100 } },
    });
    for ([_][]const u8{ "item.0", "item.1", "item.2", "item.3", "item.4" }) |name| {
        const cid = testFixed(name, 200, 60);
        tree.annotate(cid, .{ .id = name, .role = .list_item, .label = name, .actions = .{ .click = true } });
        clay_mod.closeElement();
    }
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();

    tree.resolve(layout);

    const n0 = tree.find("item.0").?;
    try std.testing.expect(!n0.visible);
    try std.testing.expect(n0.clipped);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), n0.visible_bounds.h, 0.5);

    const n1 = tree.find("item.1").?;
    try std.testing.expect(n1.visible);
    try std.testing.expect(n1.clipped);
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), n1.visible_bounds.y, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), n1.visible_bounds.h, 0.5);

    const n2 = tree.find("item.2").?;
    try std.testing.expect(n2.visible);
    try std.testing.expect(!n2.clipped);
    try std.testing.expectApproxEqAbs(@as(f32, 120.0), n2.visible_bounds.y, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 60.0), n2.visible_bounds.h, 0.5);

    const n3 = tree.find("item.3").?;
    try std.testing.expect(n3.visible);
    try std.testing.expect(n3.clipped);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), n3.visible_bounds.h, 0.5);

    const n4 = tree.find("item.4").?;
    try std.testing.expect(!n4.visible);
    try std.testing.expect(n4.clipped);

    // Hit-testing outside the clip box must miss scrolled/clipped portions.
    try std.testing.expect(tree.hitTest(80, 50) == null);
    try std.testing.expect(tree.hitTest(80, 90) == null);
    try std.testing.expectEqualStrings("item.1", tree.hitTest(80, 110).?.id);
    try std.testing.expectEqualStrings("item.2", tree.hitTest(80, 150).?.id);
    try std.testing.expectEqualStrings("item.3", tree.hitTest(80, 200).?.id);
    try std.testing.expect(tree.hitTest(80, 230) == null);
    try std.testing.expect(tree.hitTest(80, 270) == null);
}

test "SemanticTree modal occlusion, privacy redaction/hiding, and target ambiguity" {
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    const full = Bounds{ .x = 0, .y = 0, .w = 800, .h = 600 };
    var w = SemanticWriter{ .tree = &tree, .clip_bounds = full };

    w.emit(.{ .id = "bg.btn", .role = .button, .label = "Background", .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 120, .h = 40 });
    w.emit(.{
        .id = "auth.pin",
        .role = .input,
        .label = "Pairing PIN",
        .value = "8421-9034",
        .privacy = .secret,
        .meta_json = "{\"raw\":\"8421\"}",
        .actions = .{ .text = true },
    }, .{ .x = 20, .y = 80, .w = 200, .h = 40 });
    w.emit(.{
        .id = "auth.bearer",
        .role = .text,
        .label = "Bearer Token",
        .value = "tok_live_secret",
        .focused = true,
        .privacy = .hidden,
    }, .{ .x = 20, .y = 140, .w = 200, .h = 20 });

    // Non-visible modal must NOT occlude background.
    w.emit(.{ .id = "modal.closed", .role = .dialog, .modal = true }, .{ .x = 900, .y = 900, .w = 100, .h = 100 });
    try std.testing.expect(!tree.find("bg.btn").?.occluded);
    try std.testing.expectEqualStrings("bg.btn", tree.hitTest(50, 40).?.id);

    // Visible modal occludes everything before it.
    w.emit(.{ .id = "modal.confirm", .role = .dialog, .label = "Confirm", .modal = true }, .{ .x = 200, .y = 150, .w = 400, .h = 300 });
    w.emit(.{ .id = "modal.ok", .role = .button, .label = "Apply", .actions = .{ .click = true } }, .{ .x = 220, .y = 380, .w = 120, .h = 40 });
    w.emit(.{ .id = "modal.apply_alt", .role = .button, .label = "Apply", .actions = .{ .click = true } }, .{ .x = 360, .y = 380, .w = 120, .h = 40 });
    w.emit(.{ .id = "modal.ok.label", .role = .text, .label = "OK Text" }, .{ .x = 230, .y = 390, .w = 60, .h = 20 });

    try std.testing.expect(tree.find("bg.btn").?.occluded);
    try std.testing.expect(tree.find("auth.pin").?.occluded);
    try std.testing.expect(!tree.find("modal.confirm").?.occluded);
    try std.testing.expect(!tree.find("modal.ok").?.occluded);

    try std.testing.expect(tree.hitTest(50, 40) == null);
    try std.testing.expectEqualStrings("modal.ok", tree.hitTest(250, 395).?.id);
    try std.testing.expectEqualStrings("modal.ok.label", tree.hitTestAll(250, 395).?.id);

    try std.testing.expect(tree.publicFocusId() == null);
    try std.testing.expect(tree.resolveTarget("auth.bearer") == .not_found);
    try std.testing.expect(tree.resolveTarget("Bearer Token") == .not_found);

    try std.testing.expectEqualStrings("modal.ok", tree.resolveTarget("modal.ok").found.id);
    try std.testing.expectEqualStrings("auth.pin", tree.resolveTarget("Pairing PIN").found.id);
    try std.testing.expect(tree.resolveTarget("Apply") == .ambiguous);

    w.emit(.{ .id = "Confirm", .role = .button, .label = "Unique", .actions = .{ .click = true } }, .{ .x = 500, .y = 380, .w = 80, .h = 40 });
    try std.testing.expect(tree.resolveTarget("Confirm") == .ambiguous);

    var json_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json_buf.deinit();
    try tree.writeNodesJson(&json_buf.writer, true);
    const out = json_buf.written();
    try std.testing.expect(std.mem.find(u8, out, "8421-9034") == null);
    try std.testing.expect(std.mem.find(u8, out, "\"raw\"") == null);
    try std.testing.expect(std.mem.find(u8, out, "\"value\":\"[redacted]\"") != null);
    try std.testing.expect(std.mem.find(u8, out, "\"privacy\":\"secret\"") != null);
    try std.testing.expect(std.mem.find(u8, out, "auth.bearer") == null);
    try std.testing.expect(std.mem.find(u8, out, "tok_live_secret") == null);
    try std.testing.expect(std.mem.find(u8, out, "\"modal\":true") != null);
}

test "Role is non-exhaustive u8 and serializes named and unnamed values safely" {
    const info = @typeInfo(Role).@"enum";
    try std.testing.expect(info.mode == .nonexhaustive);
    try std.testing.expect(info.tag_type == u8);
    try std.testing.expectEqual(@as(usize, 1), @sizeOf(Role));

    const expected = [_]struct { role: Role, discriminant: u8, wire: []const u8 }{
        .{ .role = .button, .discriminant = 0, .wire = "button" },
        .{ .role = .slider, .discriminant = 1, .wire = "slider" },
        .{ .role = .toggle, .discriminant = 2, .wire = "toggle" },
        .{ .role = .input, .discriminant = 3, .wire = "input" },
        .{ .role = .tab, .discriminant = 4, .wire = "tab" },
        .{ .role = .list_item, .discriminant = 5, .wire = "list_item" },
        .{ .role = .viewport, .discriminant = 6, .wire = "viewport" },
        .{ .role = .viewport_object, .discriminant = 7, .wire = "viewport_object" },
        .{ .role = .text, .discriminant = 8, .wire = "text" },
        .{ .role = .dialog, .discriminant = 9, .wire = "dialog" },
        .{ .role = .panel, .discriminant = 10, .wire = "panel" },
        .{ .role = .custom, .discriminant = 11, .wire = "custom" },
        .{ .role = .image, .discriminant = 12, .wire = "image" },
        .{ .role = .progress, .discriminant = 13, .wire = "progress" },
        .{ .role = .list, .discriminant = 14, .wire = "list" },
        .{ .role = .grid, .discriminant = 15, .wire = "grid" },
        .{ .role = .link, .discriminant = 16, .wire = "link" },
    };
    try std.testing.expectEqual(info.field_names.len, expected.len);

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();
    var w = SemanticWriter{ .tree = &tree, .clip_bounds = .{ .x = 0, .y = 0, .w = 800, .h = 600 } };

    for (expected, 0..) |case, idx| {
        try std.testing.expectEqual(case.discriminant, @backingInt(case.role));
        try std.testing.expectEqualStrings(case.wire, case.role.name());
        var id_buf: [32]u8 = undefined;
        const node_id = std.fmt.bufPrint(&id_buf, "role.{d}", .{idx}) catch unreachable;
        w.emit(.{ .id = node_id, .role = case.role, .label = case.wire }, .{ .x = 0, .y = 0, .w = 10, .h = 10 });
    }

    // Exhaustively check all 256 u8 values: named roles match their wire name,
    // and unnamed open-enum values fall back to "custom" without panicking.
    for (0..256) |raw| {
        const role: Role = @fromBackingInt(@as(u8, @intCast(raw)));
        if (raw < expected.len) {
            try std.testing.expectEqualStrings(expected[raw].wire, role.name());
        } else {
            try std.testing.expectEqualStrings("custom", role.name());
        }
    }
    comptime {
        std.debug.assert(std.mem.eql(u8, Role.image.name(), "image"));
        std.debug.assert(std.mem.eql(u8, (@as(Role, @fromBackingInt(200))).name(), "custom"));
    }

    const unknown_role: Role = @fromBackingInt(200);
    w.emit(.{ .id = "role.unknown", .role = unknown_role, .label = "Future Role" }, .{ .x = 0, .y = 0, .w = 10, .h = 10 });

    var json_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json_buf.deinit();
    try tree.writeNodesJson(&json_buf.writer, true);
    const out = json_buf.written();

    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out, .{});
    defer parsed.deinit();
    const arr = parsed.value.array.items;
    try std.testing.expectEqual(expected.len + 1, arr.len);
    for (expected, 0..) |case, idx| {
        try std.testing.expectEqualStrings(case.wire, arr[idx].object.get("role").?.string);
    }
    try std.testing.expectEqualStrings("role.unknown", arr[expected.len].object.get("id").?.string);
    try std.testing.expectEqualStrings("custom", arr[expected.len].object.get("role").?.string);
}

test "SemanticTree.canRouteToViewport and viewportWriter respect modals, floating overlays, disabled overlays, and unannotated viewports" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    // 1. Empty tree (unannotated GpuViewport, no overlays) -> allowed.
    try std.testing.expect(tree.canRouteToViewport(400, 300));

    // 2. Annotated viewport + floating non-modal toast + disabled button + HUD text + describe() viewport_object.
    layout.beginLayout();
    tree.reset();
    testOpenRoot(null);
    const vp_id = testGrow("stage.viewport");
    tree.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .label = "Stage", .actions = .{ .click = true, .drag = true } });
    clay_mod.closeElement();

    const toast_id = clay_mod.id("notice.bar");
    clay_mod.openElement(.{
        .id = toast_id,
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(220), .height = clay_mod.sizingFixed(60) }, .padding = clay_mod.paddingAll(8) },
        .floating = .{ .offset = .{ .x = 290, .y = 270 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
    });
    tree.annotate(toast_id, .{ .id = "notice.bar", .role = .panel, .label = "Notice" });
    const undo_id = testFixed("notice.undo", 80, 36);
    tree.annotate(undo_id, .{ .id = "notice.undo", .role = .button, .label = "Undo", .actions = .{ .click = true } });
    clay_mod.closeElement();
    clay_mod.closeElement();

    const dis_id = testFloat("overlay.disabled", 50, 50, 100, 40, 10);
    tree.annotate(dis_id, .{ .id = "overlay.disabled", .role = .button, .label = "Disabled", .disabled = true });
    clay_mod.closeElement();

    const hud_id = testFloat("hud.fps", 650, 20, 80, 20, 5);
    tree.annotate(hud_id, .{ .id = "hud.fps", .role = .text, .label = "60 FPS" });
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();
    tree.resolve(layout);

    // Simulate ViewportHooks.describe emitting a viewport_object overlapping notice.bar/notice.undo.
    testEmitVp(&tree, vp_id.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .{ .id = "stage.focus_target", .role = .viewport_object, .label = "Beacon", .actions = .{ .click = true } }, .{ .x = 280, .y = 260, .w = 120, .h = 80 });

    // Because viewportWriter inserts right after stage.viewport, notice.undo wins hitTest over stage.focus_target.
    try std.testing.expectEqualStrings("notice.undo", tree.hitTest(320, 295).?.id);
    try std.testing.expect(!tree.canRouteToViewport(320, 295)); // notice.undo button
    try std.testing.expect(!tree.canRouteToViewport(480, 300)); // notice.bar panel padding over viewport
    try std.testing.expect(!tree.canRouteToViewport(80, 70)); // disabled button overlay (even with empty actions)
    try std.testing.expect(tree.canRouteToViewport(680, 30)); // non-interactive HUD text passes through to viewport
    try std.testing.expect(tree.canRouteToViewport(285, 265)); // unoccluded part of stage.focus_target
    try std.testing.expect(tree.canRouteToViewport(150, 400)); // unoccluded viewport

    // 3. Modal dialog occludes background viewport AND its viewportWriter children, trapping backdrop clicks too.
    layout.beginLayout();
    tree.reset();
    testOpenRoot(null);
    _ = testGrow("stage.viewport");
    tree.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
    clay_mod.closeElement();

    const modal_id = clay_mod.id("presets.menu");
    clay_mod.openElement(.{
        .id = modal_id,
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(300), .height = clay_mod.sizingFixed(260) }, .padding = clay_mod.paddingAll(16), .layoutDirection = clay.CLAY_TOP_TO_BOTTOM, .childGap = 12 },
        .floating = .{ .offset = .{ .x = 250, .y = 170 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
    });
    tree.annotate(modal_id, .{ .id = "presets.menu", .role = .dialog, .label = "Presets", .modal = true });
    const item_id = testFixed("preset.cinematic_orbit", 200, 40);
    tree.annotate(item_id, .{ .id = "preset.cinematic_orbit", .role = .button, .label = "Cinematic Orbit", .actions = .{ .click = true } });
    clay_mod.closeElement();
    const modal_vp_id = testFixed("modal.preview", 160, 100);
    tree.annotate(modal_vp_id, .{ .id = "modal.preview", .role = .viewport, .label = "Modal Preview", .actions = .{ .click = true } });
    clay_mod.closeElement();
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();
    tree.resolve(layout);

    testEmitVp(&tree, vp_id.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .{ .id = "stage.focus_target", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 260, .y = 180, .w = 100, .h = 100 });
    testEmitVp(&tree, modal_vp_id.id, .{ .x = 266, .y = 238, .w = 160, .h = 100 }, .{ .id = "modal.preview_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 280, .y = 250, .w = 40, .h = 40 });

    try std.testing.expect(tree.find("stage.viewport").?.occluded);
    try std.testing.expect(tree.find("stage.focus_target").?.occluded);
    try std.testing.expect(!tree.find("modal.preview").?.occluded);
    try std.testing.expect(!tree.find("modal.preview_obj").?.occluded);
    try std.testing.expect(!tree.canRouteToViewport(50, 50)); // modal backdrop outside dialog
    try std.testing.expect(!tree.canRouteToViewport(540, 420)); // modal dialog padding
    try std.testing.expect(!tree.canRouteToViewport(300, 200)); // button inside modal (over stage.focus_target)
    try std.testing.expect(tree.canRouteToViewport(300, 270)); // viewport inside modal IS unoccluded!
}

test "SemanticTree paint-order resolution and canRouteToViewportElement handle adversarial layouts (ADV-A..G)" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    const vp_id = clay_mod.id("stage.viewport");

    // ADV-A: Floating modal attached to a toolbar declared BEFORE stage.viewport.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(clay.CLAY_TOP_TO_BOTTOM);
        clay_mod.openElement(.{ .id = clay_mod.id("toolbar"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingFixed(40) } } });
        const modal_id = clay_mod.id("presets.menu");
        clay_mod.openElement(.{
            .id = modal_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(220), .height = clay_mod.sizingFixed(160) }, .padding = clay_mod.paddingAll(10) },
            .floating = .{ .offset = .{ .x = 100, .y = 100 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(modal_id, .{ .id = "presets.menu", .role = .dialog, .modal = true });
        tree.annotate(testFixed("preset.orbit", 180, 40), .{ .id = "preset.orbit", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement(); // toolbar
        tree.annotate(testGrow("stage.viewport"), .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        try std.testing.expect(tree.find("stage.viewport").?.occluded);
        try std.testing.expect(!tree.canRouteToViewport(600, 500)); // backdrop
        try std.testing.expect(!tree.canRouteToViewport(150, 120)); // inside modal
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 600, 500));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 150, 120));
    }

    // ADV-B: Non-modal floating Undo button declared BEFORE stage.viewport.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        tree.annotate(testFloat("notice.undo", 300, 300, 100, 40, 10), .{ .id = "notice.undo", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        tree.annotate(testGrow("stage.viewport"), .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        try std.testing.expect(!tree.canRouteToViewport(320, 320));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 320, 320));
        try std.testing.expect(tree.canRouteToViewportElement(layout, vp_id.id, 50, 50));
    }

    // ADV-C: Unannotated viewport (and wrapper-annotated viewport) with describe() under a later floating Undo
    // AND under a transparent modal container (zero background/border render commands).
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        tree.annotate(testGrow("stage.wrapper"), .{ .id = "stage.wrapper", .role = .viewport, .actions = .{ .click = true } });
        _ = testGrow("stage.viewport");
        clay_mod.closeElement();
        clay_mod.closeElement();
        tree.annotate(testFloat("notice.undo", 300, 300, 100, 40, 10), .{ .id = "notice.undo", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        tree.annotate(testFloat("transparent.modal", 50, 50, 200, 120, 20), .{ .id = "transparent.modal", .role = .dialog, .modal = true });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        var vw = tree.viewportWriter(vp_id.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 });
        vw.emit(.{ .id = "stage.obj_1", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 290, .y = 290, .w = 120, .h = 60 });
        vw.emit(.{ .id = "stage.obj_2", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 400, .y = 400, .w = 60, .h = 60 });
        vw.finish();

        try std.testing.expect(tree.find("stage.obj_1").?.occluded);
        try std.testing.expect(tree.find("stage.obj_2").?.occluded);
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 320, 320));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 700, 500));
    }

    // ADV-D: Container (.panel / .list) annotated AFTER its child viewport must NOT block the viewport.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        const panel_id = testGrow("outer.panel");
        tree.annotate(testGrow("stage.viewport"), .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        tree.annotate(panel_id, .{ .id = "outer.panel", .role = .list }); // annotated AFTER child!
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        try std.testing.expect(tree.canRouteToViewport(400, 300));
        try std.testing.expect(tree.canRouteToViewportElement(layout, vp_id.id, 400, 300));
    }

    // ADV-F & ADV-G: Unannotated GpuViewport inside a modal .dialog (ADV-F) and inside a .list (ADV-G),
    // plus an unannotated capturing floating overlay blocking a viewport.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        _ = testGrow("stage.viewport");
        clay_mod.closeElement(); // unannotated background viewport
        const modal_id = clay_mod.id("export.modal");
        clay_mod.openElement(.{
            .id = modal_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(300), .height = clay_mod.sizingFixed(200) }, .padding = clay_mod.paddingAll(10) },
            .floating = .{ .offset = .{ .x = 200, .y = 150 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(modal_id, .{ .id = "export.modal", .role = .dialog, .modal = true });
        const modal_vp = testFixed("export.unannotated_vp", 200, 120);
        clay_mod.closeElement(); // unannotated viewport inside modal!
        clay_mod.closeElement();
        _ = testFloat("unannotated.float", 220, 170, 60, 40, 30);
        clay_mod.closeElement(); // unannotated floating overlay over part of modal_vp!
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        // Unannotated viewport inside modal works where unoccluded, blocked under higher unannotated float.
        try std.testing.expect(tree.canRouteToViewportElement(layout, modal_vp.id, 350, 220));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, modal_vp.id, 240, 190));
        // Unannotated background viewport is blocked on backdrop by the modal!
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 50, 50));
    }

    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        tree.annotate(testGrow("cards.list"), .{ .id = "cards.list", .role = .list });
        const list_vp = testFixed("cards.unannotated_vp", 240, 160);
        clay_mod.closeElement(); // unannotated viewport inside .list!
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        try std.testing.expect(tree.canRouteToViewportElement(layout, list_vp.id, 100, 80));
    }

    // Round 2 #1 & #3: Overlapping viewports with an intervening button between them.
    {
        layout.beginLayout();
        tree.reset();
        const bot_id = clay_mod.id("vp.bottom");
        const mid_btn = clay_mod.id("btn.between");
        const top_id = clay_mod.id("vp.top");
        clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = bot_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(300), .height = clay_mod.sizingFixed(300) } } });
        tree.annotate(bot_id, .{ .id = "vp.bottom", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.openElement(.{
            .id = mid_btn,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } },
            .floating = .{ .offset = .{ .x = 50, .y = 50 }, .zIndex = 5, .pointerCaptureMode = clay.CLAY_POINTER_CAPTURE_MODE_PASSTHROUGH, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(mid_btn, .{ .id = "btn.between", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.openElement(.{
            .id = top_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(200) } },
            .floating = .{ .offset = .{ .x = 20, .y = 20 }, .zIndex = 10, .pointerCaptureMode = clay.CLAY_POINTER_CAPTURE_MODE_PASSTHROUGH, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(top_id, .{ .id = "vp.top", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        // At (80, 70): btn.between lies between vp.top and vp.bottom -> bottom must NOT pass!
        try std.testing.expect(!tree.canRouteToViewportElement(layout, bot_id.id, 80, 70));
        // At (180, 180): vp.top overlaps vp.bottom (no button) -> raw fallthrough allowed, targeted strict blocked!
        try std.testing.expect(tree.canRouteToViewportElement(layout, bot_id.id, 180, 180));
        try std.testing.expect(!tree.canRouteToViewportTarget(layout, bot_id.id, 180, 180));
    }

    // Round 2 #2: Floating overlay attached inside nested clips (100px outer, 200px inner):
    // Clay scissors floating root only to its immediate `root->clipElementId` (200px), so x=150
    // hits the floating overlay and must block the viewport behind it.
    {
        layout.beginLayout();
        tree.reset();
        const outer_clip = clay_mod.id("clip.outer");
        const inner_clip = clay_mod.id("clip.inner");
        const float_ov = clay_mod.id("clip.float");
        clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = vp_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        tree.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.openElement(.{
            .id = outer_clip,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(100) } },
            .clip = .{ .horizontal = true, .vertical = true },
        });
        clay_mod.openElement(.{
            .id = inner_clip,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(100) } },
            .clip = .{ .horizontal = true, .vertical = true },
        });
        clay_mod.openElement(.{
            .id = float_ov,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(180), .height = clay_mod.sizingFixed(60) } },
            .floating = .{
                .offset = .{ .x = 0, .y = 0 },
                .zIndex = 10,
                .attachTo = clay.CLAY_ATTACH_TO_PARENT,
                .clipTo = clay.CLAY_CLIP_TO_ATTACHED_PARENT,
            },
        });
        tree.annotate(float_ov, .{ .id = "clip.float", .role = .panel, .privacy = .secret });
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        const secret = tree.find("clip.float").?;
        try std.testing.expect(secret.visible and !secret.clipped);
        try std.testing.expectEqual(@as(f32, 180), secret.visible_bounds.w);
        try std.testing.expect(!layout.pointHitsElement(vp_id.id, 150, 30));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 150, 30));
    }

    // Round 2 #5: Disabled viewport propagates disabled state to viewportWriter children and blocks routing.
    {
        layout.beginLayout();
        tree.reset();
        clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = vp_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        tree.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .disabled = true, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        var vw = tree.viewportWriter(vp_id.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 });
        vw.emit(.{ .id = "stage.focus_target", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 200, .y = 200, .w = 80, .h = 80 });
        vw.finish();

        try std.testing.expect(tree.find("stage.focus_target").?.disabled);
        try std.testing.expect(!tree.canRouteToViewport(240, 240));
        try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 240, 240));
    }

    // Round 2 #6: Calling pointHitsElement from inside Clay_OnHover must not corrupt Clay_SetPointerState traversal.
    {
        const HoverCtx = struct {
            layout: *clay_mod.LayoutContext,
            probe_id: u32,
            sibling_hovered: bool = false,
            fn onFirst(_: clay.Clay_ElementId, _: clay.Clay_PointerData, user_data: isize) callconv(.c) void {
                const self: *@This() = @ptrFromInt(@as(usize, @bitCast(user_data)));
                _ = self.layout.pointHitsElement(self.probe_id, 50, 50);
            }
            fn onSecond(_: clay.Clay_ElementId, _: clay.Clay_PointerData, user_data: isize) callconv(.c) void {
                const self: *@This() = @ptrFromInt(@as(usize, @bitCast(user_data)));
                self.sibling_hovered = true;
            }
        };
        const a_id = clay_mod.id("hover.a");
        const b_id = clay_mod.id("hover.b");
        var hctx = HoverCtx{ .layout = layout, .probe_id = b_id.id };
        const ud: isize = @bitCast(@intFromPtr(&hctx));

        layout.beginLayout();
        clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = a_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(200) } } });
        clay.Clay_OnHover(HoverCtx.onFirst, ud);
        clay_mod.openElement(.{ .id = b_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(100) } } });
        clay.Clay_OnHover(HoverCtx.onSecond, ud);
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();

        layout.setPointerState(50, 50, false);
        try std.testing.expect(hctx.sibling_hovered);
        try std.testing.expect(layout.pointerOver(b_id));
    }

    // Round 2 #7: Floating `.panel` padding over an unannotated viewport blocks even in standalone canRouteToViewport.
    {
        layout.beginLayout();
        tree.reset();
        const float_panel = clay_mod.id("toast.panel");
        clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = vp_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.closeElement(); // unannotated viewport
        clay_mod.openElement(.{
            .id = float_panel,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(60) } },
            .floating = .{ .offset = .{ .x = 200, .y = 200 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(float_panel, .{ .id = "toast.panel", .role = .panel });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        try std.testing.expect(!tree.canRouteToViewport(250, 220));
        try std.testing.expect(tree.canRouteToViewport(50, 50));
    }
}

test "SemanticTree sets truncated on arena OOM across annotate, dupe, resolve, appendResolved, and SemanticWriter.emit, and clears on reset" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, dummyMeasure, null);
    defer layout.deinit();

    // Build oversized strings (> 4 KiB arena slab) so every individual dupe/append/resolve
    // hits its own backing allocation and can be deterministically failed via FailingAllocator.
    const big_id = try std.testing.allocator.alloc(u8, 4200);
    defer std.testing.allocator.free(big_id);
    @memset(big_id, 'i');
    const big_label = try std.testing.allocator.alloc(u8, 4200);
    defer std.testing.allocator.free(big_label);
    @memset(big_label, 'l');
    const big_val = try std.testing.allocator.alloc(u8, 4200);
    defer std.testing.allocator.free(big_val);
    @memset(big_val, 's');
    const meta_prefix = "{\"k\":\"";
    const meta_suffix = "\"}";
    const big_meta = try std.testing.allocator.alloc(u8, 4200);
    defer std.testing.allocator.free(big_meta);
    @memcpy(big_meta[0..meta_prefix.len], meta_prefix);
    @memset(big_meta[meta_prefix.len .. big_meta.len - meta_suffix.len], 'm');
    @memcpy(big_meta[big_meta.len - meta_suffix.len ..], meta_suffix);

    // 1. Sweep FailingAllocator fail_index across annotate() + resolve() + viewportWriter.emit().
    var induced_count: usize = 0;
    var saw_clean = false;
    for (0..32) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        var tree = SemanticTree.init(fa.allocator());
        defer tree.deinit();

        layout.beginLayout();
        tree.reset();
        const root_id = clay_mod.id("oom.root");
        const sec_id = clay_mod.id("oom.secret");
        const pub_id = clay_mod.id("oom.public");
        const vp_id = clay_mod.id("oom.vp");
        clay_mod.openElement(.{ .id = root_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
        clay_mod.openElement(.{ .id = sec_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } } });
        tree.annotate(sec_id, .{
            .id = big_id,
            .role = .input,
            .label = big_label,
            .value = big_val,
            .privacy = .secret,
            .meta_json = big_meta,
            .actions = .{ .text = true },
        });
        clay_mod.closeElement();
        clay_mod.openElement(.{ .id = pub_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } } });
        tree.annotate(pub_id, .{
            .id = "oom.pub",
            .role = .text,
            .label = "Pub",
            .value = "ok",
            .meta_json = big_meta,
        });
        clay_mod.closeElement();
        clay_mod.openElement(.{ .id = vp_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(40) } } });
        tree.annotate(vp_id, .{ .id = "oom.vp", .role = .viewport });
        clay_mod.closeElement();
        // Annotate a higher-z floating overlay after `oom.vp` so `viewportWriter` uses
        // insert-mode (`insert_index != null` -> `appendRaw` + `finish()` rotation).
        const overlay_id = clay_mod.id("oom.overlay");
        clay_mod.openElement(.{
            .id = overlay_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(80), .height = clay_mod.sizingFixed(30) } },
            .floating = .{ .offset = .{ .x = 10, .y = 10 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(overlay_id, .{ .id = "oom.overlay", .role = .button, .label = "Top", .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();

        tree.resolve(layout);
        var vw = tree.viewportWriter(vp_id.id, .{ .x = 0, .y = 0, .w = 100, .h = 40 });
        vw.emit(.{
            .id = big_id,
            .role = .viewport_object,
            .label = big_label,
            .value = big_val,
            .privacy = .secret,
            .meta_json = big_meta,
        }, .{ .x = 10, .y = 10, .w = 20, .h = 20 });
        vw.finish();

        if (fa.has_induced_failure) {
            induced_count += 1;
            try std.testing.expect(tree.truncated);
            try std.testing.expect(!tree.canRouteToViewport(50, 20));
            try std.testing.expect(!tree.canRouteToViewportElement(layout, vp_id.id, 50, 20));
            try std.testing.expect(!tree.canRouteToViewportTarget(layout, vp_id.id, 50, 20));
        } else {
            saw_clean = true;
            try std.testing.expect(!tree.truncated);
            try std.testing.expect(vw.insert_index != null);
        }

        // JSON serialization must remain valid JSON even when meta_json dupe failed,
        // and must never leak the secret value.
        const out_json = try testValidateJson(&tree, true);
        defer std.testing.allocator.free(out_json);
        try std.testing.expect(std.mem.find(u8, out_json, big_val) == null);

        // reset() must clear truncated.
        tree.reset();
        try std.testing.expect(!tree.truncated);

        if (saw_clean) break;
    }
    try std.testing.expect(induced_count >= 3);
    try std.testing.expect(saw_clean);

    // 1b. Partial dupe failure on `meta_json` alone (warmup populates the arena slab and list
    //     capacities; arming fail_index at the next backing allocation makes `huge_meta` fail
    //     `dupeOpt` while `id`/`label`/`value` and `appendWithMeta` succeed): tree must set
    //     `truncated == true`, store `meta_json == null`, and still emit valid JSON.
    {
        const huge_meta = try std.testing.allocator.alloc(u8, 16_384);
        defer std.testing.allocator.free(huge_meta);
        @memcpy(huge_meta[0..meta_prefix.len], meta_prefix);
        @memset(huge_meta[meta_prefix.len .. huge_meta.len - meta_suffix.len], 'm');
        @memcpy(huge_meta[huge_meta.len - meta_suffix.len ..], meta_suffix);

        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var tree = SemanticTree.init(fa.allocator());
        defer tree.deinit();

        var w = SemanticWriter{ .tree = &tree, .clip_bounds = .{ .x = 0, .y = 0, .w = 200, .h = 100 } };
        w.emit(.{ .id = "warmup", .role = .text, .label = "Warm", .value = "ok" }, .{ .x = 0, .y = 0, .w = 40, .h = 20 });
        try std.testing.expect(!tree.truncated);

        fa.fail_index = fa.alloc_index;
        w.emit(.{ .id = "partial.meta", .role = .text, .label = "Partial", .value = "ok", .meta_json = huge_meta }, .{ .x = 0, .y = 0, .w = 80, .h = 20 });

        try std.testing.expect(fa.has_induced_failure);
        try std.testing.expect(tree.truncated);
        try std.testing.expect(tree.find("partial.meta").?.meta_json == null);
        std.testing.allocator.free(try testValidateJson(&tree, true));
    }

    // 2. appendResolved OOM sets truncated and resets cleanly.
    {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var tree = SemanticTree.init(fa.allocator());
        defer tree.deinit();

        tree.appendResolved(testResolvedNode("sec.direct", .input, .{ .x = 0, .y = 0, .w = 20, .h = 20 }, .{ .label = "PIN", .value = "1234", .privacy = .secret }));
        try std.testing.expect(fa.has_induced_failure);
        try std.testing.expect(tree.truncated);
        try std.testing.expectEqual(@as(usize, 0), tree.nodes.items.len);

        tree.reset();
        try std.testing.expect(!tree.truncated);
    }

    // 3. Standalone SemanticWriter.emit (insert_index == null) OOM sets truncated.
    {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var tree = SemanticTree.init(fa.allocator());
        defer tree.deinit();

        var w = SemanticWriter{ .tree = &tree, .clip_bounds = .{ .x = 0, .y = 0, .w = 100, .h = 100 } };
        w.emit(.{ .id = "sec.emit", .role = .input, .value = "9999", .privacy = .secret }, .{ .x = 0, .y = 0, .w = 50, .h = 20 });
        try std.testing.expect(fa.has_induced_failure);
        try std.testing.expect(tree.truncated);
        tree.reset();
        try std.testing.expect(!tree.truncated);
    }

    // 4. Insert-mode SemanticWriter.emit (`insert_index != null`) OOM inside `appendRaw` sets truncated
    //    and leaves `finish()` + JSON serialization clean.
    {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var tree = SemanticTree.init(fa.allocator());
        defer tree.deinit();

        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        const vp_id = testFixed("ins.vp", 100, 40);
        tree.annotate(vp_id, .{ .id = "ins.vp", .role = .viewport });
        clay_mod.closeElement();
        tree.annotate(testFloat("ins.ov", 10, 10, 80, 30, 10), .{ .id = "ins.ov", .role = .button, .label = "Top", .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();

        tree.resolve(layout);
        try std.testing.expect(!tree.truncated);

        var vw = tree.viewportWriter(vp_id.id, .{ .x = 0, .y = 0, .w = 100, .h = 40 });
        try std.testing.expect(vw.insert_index != null);
        // Arm failure at the next backing allocation and emit enough empty-string nodes to exhaust
        // `nodes`/`clay_ids`/`paint_ranks` spare capacity so `appendRaw` itself hits OOM.
        fa.fail_index = fa.alloc_index;
        for (0..64) |_| {
            vw.emit(.{ .id = "", .role = .viewport_object, .privacy = .secret }, .{ .x = 0, .y = 0, .w = 10, .h = 10 });
            if (tree.truncated) break;
        }
        vw.finish();
        try std.testing.expect(fa.has_induced_failure);
        try std.testing.expect(tree.truncated);
        std.testing.allocator.free(try testValidateJson(&tree, true));
    }
}

test "SemanticWriter modal occlusion edge cases: direct occluded, manual modal, nested/clipped modals, focus, and duplicate clay_id" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    // 1. Direct SemanticWriter with `.occluded = true` and appendResolved with `.occluded = true`:
    //    must NOT establish a new modal barrier, must NOT occlude active modal controls,
    //    must NOT steal focus from an active control, and must be skipped by hitTest/hitTestAll.
    {
        tree.reset();
        const full = Bounds{ .x = 0, .y = 0, .w = 800, .h = 600 };
        var base_w = SemanticWriter{ .tree = &tree, .clip_bounds = full };
        base_w.emit(.{ .id = "bg.btn", .role = .button, .actions = .{ .click = true } }, .{ .x = 10, .y = 10, .w = 80, .h = 40 });
        base_w.emit(.{ .id = "modal.dlg", .role = .dialog, .modal = true }, .{ .x = 100, .y = 100, .w = 300, .h = 200 });
        base_w.emit(.{ .id = "modal.ok", .role = .button, .focused = true, .actions = .{ .click = true } }, .{ .x = 120, .y = 120, .w = 100, .h = 40 });
        const orig_barrier = tree.modal_barrier_index;
        try std.testing.expectEqual(@as(?usize, 1), orig_barrier);

        var occ_w = SemanticWriter{ .tree = &tree, .clip_bounds = full, .occluded = true };
        occ_w.emit(.{ .id = "stage.camera_focus", .role = .viewport_object, .modal = true, .focused = true, .actions = .{ .click = true } }, .{ .x = 120, .y = 120, .w = 100, .h = 40 });

        tree.appendResolved(testResolvedNode("stage.direct_occ", .viewport_object, .{ .x = 120, .y = 120, .w = 100, .h = 40 }, .{ .occluded = true, .focused = true, .modal = true, .actions = .{ .click = true } }));

        try std.testing.expectEqual(orig_barrier, tree.modal_barrier_index);
        try std.testing.expect(!tree.find("modal.dlg").?.occluded);
        try std.testing.expect(!tree.find("modal.ok").?.occluded);
        try std.testing.expect(tree.find("stage.camera_focus").?.occluded);
        try std.testing.expect(tree.find("stage.direct_occ").?.occluded);
        try std.testing.expectEqualStrings("modal.ok", tree.publicFocusId().?);
        try std.testing.expectEqualStrings("modal.ok", tree.hitTest(150, 140).?.id);
        try std.testing.expectEqualStrings("modal.ok", tree.hitTestAll(150, 140).?.id);
    }

    // 2. Manually appended modal (`paint_rank == 0`) after `resolve(layout)` still occludes
    //    viewportWriter children (both annotated and unannotated viewports).
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        const vp_id = testFixed("stage.viewport", 300, 300);
        tree.annotate(vp_id, .{ .id = "stage.viewport", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        const unann_vp = testFixed("stage.unannotated", 300, 300);
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        tree.appendResolved(testResolvedNode("manual.modal", .dialog, .{ .x = 100, .y = 100, .w = 200, .h = 150 }, .{ .label = "Manual Modal", .modal = true }));

        var w1 = tree.viewportWriter(vp_id.id, .{ .x = 0, .y = 0, .w = 300, .h = 300 });
        try std.testing.expect(w1.occluded);
        w1.emit(.{ .id = "stage.focus_1", .role = .viewport_object, .modal = true, .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 60, .h = 60 });
        w1.finish();

        var w2 = tree.viewportWriter(unann_vp.id, .{ .x = 300, .y = 0, .w = 300, .h = 300 });
        try std.testing.expect(w2.occluded);
        w2.emit(.{ .id = "stage.focus_2", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 320, .y = 20, .w = 60, .h = 60 });
        w2.finish();

        try std.testing.expect(tree.find("stage.viewport").?.occluded);
        try std.testing.expect(tree.find("stage.focus_1").?.occluded);
        try std.testing.expect(tree.find("stage.focus_2").?.occluded);
        try std.testing.expect(!tree.find("manual.modal").?.occluded);
        try std.testing.expect(tree.hitTest(50, 50) == null);
        try std.testing.expect(tree.hitTest(350, 50) == null);
    }

    // 3. Nested modals + non-visible/clipped modal + modal-hosted viewport focus precedence.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        const bg_vp = testGrow("nested.bg_vp");
        tree.annotate(bg_vp, .{ .id = "nested.bg_vp", .role = .viewport, .focused = true, .actions = .{ .click = true } });
        clay_mod.closeElement();

        tree.annotate(testFloat("nested.m1", 50, 50, 400, 300, 10), .{ .id = "nested.m1", .role = .dialog, .modal = true });
        const m1_vp = testFixed("nested.m1_vp", 200, 150);
        clay_mod.closeElement();
        clay_mod.closeElement();

        const m2_id = clay_mod.id("nested.m2");
        clay_mod.openElement(.{
            .id = m2_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(300), .height = clay_mod.sizingFixed(220) }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM },
            .floating = .{ .offset = .{ .x = 200, .y = 150 }, .zIndex = 20, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(m2_id, .{ .id = "nested.m2", .role = .dialog, .modal = true });
        const m2_vp = testFixed("nested.m2_vp", 180, 120);
        clay_mod.closeElement();
        tree.annotate(testFixed("nested.m2_close", 80, 36), .{ .id = "nested.m2_close", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();

        // Offscreen/clipped modal with higher zIndex must NOT occlude m2 or m2_vp.
        tree.annotate(testFloat("nested.m3_offscreen", 1200, 1200, 100, 100, 30), .{ .id = "nested.m3_offscreen", .role = .dialog, .modal = true });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        testEmitVp(&tree, bg_vp.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .{ .id = "bg.obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 10, .y = 10, .w = 40, .h = 40 });
        testEmitVp(&tree, m1_vp.id, .{ .x = 50, .y = 50, .w = 200, .h = 150 }, .{ .id = "m1.obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 70, .y = 70, .w = 40, .h = 40 });

        // m2_vp sits before m2_close (`insert_index != null`) and emits a focused viewport_object:
        // it must stay un-occluded AND take `publicFocusId()` over the occluded `nested.bg_vp`.
        var w_m2 = tree.viewportWriter(m2_vp.id, .{ .x = 200, .y = 150, .w = 180, .h = 120 });
        try std.testing.expect(!w_m2.occluded);
        try std.testing.expect(w_m2.insert_index != null);
        w_m2.emit(.{ .id = "m2.obj", .role = .viewport_object, .focused = true, .actions = .{ .click = true } }, .{ .x = 220, .y = 170, .w = 60, .h = 60 });
        w_m2.finish();

        try std.testing.expect(!tree.find("nested.m3_offscreen").?.visible);
        try std.testing.expect(tree.find("bg.obj").?.occluded);
        try std.testing.expect(tree.find("m1.obj").?.occluded);
        try std.testing.expect(!tree.find("m2.obj").?.occluded);
        try std.testing.expect(tree.hitTest(25, 25) == null);
        try std.testing.expect(tree.hitTest(90, 90) == null);
        try std.testing.expectEqualStrings("m2.obj", tree.hitTest(250, 200).?.id);
        try std.testing.expectEqualStrings("m2.obj", tree.publicFocusId().?);
    }

    // 4. Duplicate clay_id annotations on the same viewport element before a modal AND on a modal viewport.
    {
        layout.beginLayout();
        tree.reset();
        testOpenRoot(null);
        const dup_vp = testFixed("dup.vp", 200, 200);
        tree.annotate(dup_vp, .{ .id = "dup.vp.a", .role = .viewport, .actions = .{ .click = true } });
        tree.annotate(dup_vp, .{ .id = "dup.vp.b", .role = .panel });
        clay_mod.closeElement();
        const modal_vp = testFloat("dup.modal_vp", 300, 100, 200, 200, 10);
        tree.annotate(modal_vp, .{ .id = "dup.modal.a", .role = .viewport, .actions = .{ .click = true } });
        tree.annotate(modal_vp, .{ .id = "dup.modal.b", .role = .dialog, .modal = true });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        testEmitVp(&tree, dup_vp.id, .{ .x = 0, .y = 0, .w = 200, .h = 200 }, .{ .id = "dup.bg_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 40, .h = 40 });
        testEmitVp(&tree, modal_vp.id, .{ .x = 300, .y = 100, .w = 200, .h = 200 }, .{ .id = "dup.modal_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 320, .y = 120, .w = 40, .h = 40 });

        try std.testing.expect(tree.find("dup.bg_obj").?.occluded);
        try std.testing.expect(!tree.find("dup.modal_obj").?.occluded);
        try std.testing.expect(tree.hitTest(40, 40) == null);
        try std.testing.expectEqualStrings("dup.modal_obj", tree.hitTest(340, 140).?.id);
    }

    // 5. OOM fallback in resolve() (paint-rank table cleared, `truncated == true`) still marks
    //    viewportWriter children occluded when behind a visible modal.
    {
        layout.beginLayout();
        testOpenRoot(null);
        const vp_id = testGrow("oom.modal.vp");
        clay_mod.closeElement();
        const modal_id = testFloat("oom.modal.dlg", 100, 100, 200, 120, 20);
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();

        tree.reset();
        tree.truncated = true;
        const vb = Bounds{ .x = 0, .y = 0, .w = 800, .h = 600 };
        const mb = Bounds{ .x = 100, .y = 100, .w = 200, .h = 120 };
        _ = tree.appendWithMeta(testResolvedNode("oom.modal.vp", .viewport, vb, .{ .actions = .{ .click = true } }), .{ .clay_id = vp_id.id });
        _ = tree.appendWithMeta(testResolvedNode("oom.modal.dlg", .dialog, mb, .{ .modal = true }), .{ .clay_id = modal_id.id });

        var w_ann = tree.viewportWriter(vp_id.id, vb);
        try std.testing.expect(w_ann.occluded);
        w_ann.emit(.{ .id = "oom.vp_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 40, .h = 40 });
        w_ann.finish();

        var w_unann = tree.viewportWriter(clay_mod.id("oom.unannotated_vp").id, vb);
        try std.testing.expect(w_unann.occluded);
        w_unann.emit(.{ .id = "oom.unann_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 500, .y = 400, .w = 40, .h = 40 });
        w_unann.finish();

        try std.testing.expect(tree.find("oom.vp_obj").?.occluded);
        try std.testing.expect(tree.find("oom.unann_obj").?.occluded);
        try std.testing.expect(tree.hitTest(40, 40) == null);
        try std.testing.expect(tree.hitTest(520, 420) == null);
    }

    // 6. Nodes appended via `appendResolved` BEFORE `resolve(layout)` (e.g. during layout())
    //    must NOT pull viewportWriter children ahead of their owning viewport or behind a modal,
    //    while post-resolve rank-0 modals STILL occlude unannotated viewports even with 0 pending annotations.
    {
        const hud_node = testResolvedNode("hud.fps", .text, .{ .x = 0, .y = 0, .w = 80, .h = 20 }, .{ .label = "60 FPS" });
        const bg_vp = clay_mod.id("preres.bg_vp");

        // 6a. Pre-resolve HUD + modal + modal-hosted unannotated viewport before m.close.
        layout.beginLayout();
        tree.reset();
        tree.appendResolved(hud_node);
        testOpenRoot(null);
        tree.annotate(testGrow("preres.bg_vp"), .{ .id = "preres.bg_vp", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        const m_id = clay_mod.id("preres.modal");
        clay_mod.openElement(.{
            .id = m_id,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(260), .height = clay_mod.sizingFixed(220) }, .layoutDirection = clay.CLAY_TOP_TO_BOTTOM },
            .floating = .{ .offset = .{ .x = 100, .y = 100 }, .zIndex = 10, .attachTo = clay.CLAY_ATTACH_TO_ROOT },
        });
        tree.annotate(m_id, .{ .id = "preres.modal", .role = .dialog, .modal = true });
        const m_vp = testFixed("preres.m_vp", 160, 120);
        clay_mod.closeElement();
        tree.annotate(testFixed("preres.m_close", 80, 36), .{ .id = "preres.m_close", .role = .button, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        testEmitVp(&tree, bg_vp.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .{ .id = "preres.bg_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 40, .h = 40 });
        var w_m = tree.viewportWriter(m_vp.id, .{ .x = 100, .y = 100, .w = 160, .h = 120 });
        try std.testing.expect(!w_m.occluded);
        w_m.emit(.{ .id = "preres.m_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 120, .y = 120, .w = 40, .h = 40 });
        w_m.finish();

        try std.testing.expect(tree.find("preres.bg_obj").?.occluded);
        try std.testing.expect(!tree.find("preres.m_obj").?.occluded);
        try std.testing.expect(tree.hitTest(40, 40) == null);
        try std.testing.expectEqualStrings("preres.m_obj", tree.hitTest(140, 140).?.id);

        // 6b. Pre-resolve HUD WITHOUT a modal: viewport_object must land AFTER its owning viewport.
        layout.beginLayout();
        tree.reset();
        tree.appendResolved(hud_node);
        testOpenRoot(null);
        tree.annotate(testGrow("preres.bg_vp"), .{ .id = "preres.bg_vp", .role = .viewport, .actions = .{ .click = true } });
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        testEmitVp(&tree, bg_vp.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 }, .{ .id = "preres.bg_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 200, .y = 200, .w = 60, .h = 60 });
        try std.testing.expect(!tree.find("preres.bg_obj").?.occluded);
        try std.testing.expectEqualStrings("preres.bg_obj", tree.hitTest(230, 230).?.id);

        // 6c. Pre-resolve HUD + 0 pending Clay annotations + unannotated viewport + post-resolve manual modal.
        layout.beginLayout();
        tree.reset();
        tree.appendResolved(hud_node);
        testOpenRoot(null);
        _ = testGrow("preres.bg_vp");
        clay_mod.closeElement();
        clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);

        tree.appendResolved(testResolvedNode("postres.modal", .dialog, .{ .x = 100, .y = 100, .w = 200, .h = 150 }, .{ .label = "Post Modal", .modal = true }));
        var w_post = tree.viewportWriter(bg_vp.id, .{ .x = 0, .y = 0, .w = 800, .h = 600 });
        try std.testing.expect(w_post.occluded);
        w_post.emit(.{ .id = "preres.unann_obj", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = 20, .y = 20, .w = 40, .h = 40 });
        w_post.finish();

        try std.testing.expect(tree.find("preres.unann_obj").?.occluded);
        try std.testing.expect(tree.hitTest(40, 40) == null);
    }
}

fn expectParent(tree: *const SemanticTree, child: []const u8, parent: ?[]const u8) !void {
    const actual = (tree.find(child) orelse return error.NodeMissing).parent_id;
    if (parent) |want| return std.testing.expectEqualStrings(want, actual orelse return error.ParentMissing);
    try std.testing.expectEqual(null, actual);
}

test "resolve derives parent_id from Clay ancestry, floating attach targets, and owning viewports" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    tree.reset();
    testOpenRoot(null);
    const form = testFixed("form", 400, 400);
    _ = testFixed("unannotated.wrapper", 300, 300);
    clay_mod.text("caption", .{ .fontSize = 16 });
    tree.annotate(testFixed("save", 80, 40), .{ .id = "save", .role = .button });
    clay_mod.closeElement();
    tree.annotate(testFixed("pinned", 80, 40), .{ .id = "pinned", .role = .button, .parent_id = "elsewhere" });
    clay_mod.closeElement();
    const secure = testFixed("secure", 80, 40);
    tree.annotate(secure, .{ .id = "secure.hidden", .role = .panel, .privacy = .hidden });
    tree.annotate(testFixed("under.hidden", 40, 20), .{ .id = "under.hidden", .role = .button });
    clay_mod.closeElement();
    clay_mod.closeElement();
    // Attached to its parent: a tooltip stays inside the form.
    clay_mod.openElement(.{ .id = clay_mod.id("tip"), .floating = .{ .attachTo = clay.CLAY_ATTACH_TO_PARENT } });
    tree.annotate(clay_mod.id("tip"), .{ .id = "tip", .role = .panel });
    tree.annotate(testFixed("tip.ok", 20, 20), .{ .id = "tip.ok", .role = .button });
    clay_mod.closeElement();
    clay_mod.closeElement();
    // Attached to the root: a dialog declared inside the form is still top level.
    tree.annotate(testFloat("dialog", 10, 10, 100, 100, 5), .{ .id = "dialog", .role = .dialog });
    clay_mod.closeElement();
    clay_mod.closeElement();
    // Annotating after the children must not change ancestry.
    tree.annotate(form, .{ .id = "form", .role = .panel });
    clay_mod.closeElement();
    const vp = testFixed("vp", 100, 100);
    tree.annotate(vp, .{ .id = "vp", .role = .viewport });
    clay_mod.closeElement();
    const stage = testFixed("stage", 200, 100);
    tree.annotate(stage, .{ .id = "stage", .role = .panel });
    const bare_vp = testFixed("vp.bare", 50, 50);
    clay_mod.closeElement();
    const hidden_vp = testFixed("vp.hidden", 50, 50);
    tree.annotate(hidden_vp, .{ .id = "vp.hidden", .role = .viewport, .privacy = .hidden });
    clay_mod.closeElement();
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();
    tree.resolve(layout);
    try std.testing.expect(!tree.truncated);

    const clip = Bounds{ .x = 0, .y = 0, .w = 800, .h = 600 };
    const spot = Bounds{ .x = 1, .y = 1, .w = 5, .h = 5 };
    testEmitVp(&tree, vp.id, clip, .{ .id = "obj", .role = .viewport_object }, spot);
    testEmitVp(&tree, vp.id, clip, .{ .id = "obj.sub", .role = .viewport_object, .parent_id = "obj" }, spot);
    testEmitVp(&tree, bare_vp.id, clip, .{ .id = "obj.bare", .role = .viewport_object }, spot);
    testEmitVp(&tree, hidden_vp.id, clip, .{ .id = "obj.hidden_vp", .role = .viewport_object }, spot);

    try expectParent(&tree, "form", null);
    try expectParent(&tree, "save", "form");
    try expectParent(&tree, "pinned", "elsewhere");
    try expectParent(&tree, "secure.hidden", "form");
    try expectParent(&tree, "under.hidden", "form");
    try expectParent(&tree, "tip", "form");
    try expectParent(&tree, "tip.ok", "tip");
    try expectParent(&tree, "dialog", null);
    try expectParent(&tree, "obj", "vp");
    try expectParent(&tree, "obj.sub", "obj");
    try expectParent(&tree, "obj.bare", "stage");
    try expectParent(&tree, "obj.hidden_vp", "stage");

    const json = try testValidateJson(&tree, true);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.find(u8, json, "secure.hidden") == null);
    try std.testing.expect(std.mem.find(u8, json, "\"vp.hidden\"") == null);
}

test "derived parent_id matches the declared nesting of random Clay trees" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600, .max_elements = 512 }, dummyMeasure, null);
    defer layout.deinit();
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    const COUNT = 100;
    for (0..50) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        var open: [COUNT]usize = undefined;
        var depth: usize = 0;
        var parents: [COUNT]?usize = @splat(null);
        var annotated: [COUNT]bool = @splat(false);

        layout.beginLayout();
        tree.reset();
        for (0..COUNT) |i| {
            while (depth > 0 and rand.uintLessThan(u8, 5) < 2) : (depth -= 1) clay_mod.closeElement();
            const floating = depth > 0 and rand.uintLessThan(u8, 8) == 0;
            const cid = clay_mod.idIndexed("n", @intCast(i));
            clay_mod.openElement(.{ .id = cid, .floating = .{ .attachTo = if (floating) clay.CLAY_ATTACH_TO_PARENT else clay.CLAY_ATTACH_TO_NONE } });
            if (rand.boolean()) clay_mod.text("t", .{ .fontSize = 8 });
            for (0..depth) |up| {
                const ancestor = open[depth - 1 - up];
                if (!annotated[ancestor]) continue;
                parents[i] = ancestor;
                break;
            }
            annotated[i] = rand.boolean();
            if (annotated[i]) tree.annotate(cid, .{ .id = layout.fmt("n{d}", .{i}) });
            open[depth] = i;
            depth += 1;
        }
        while (depth > 0) : (depth -= 1) clay_mod.closeElement();
        _ = layout.endLayout();
        tree.resolve(layout);
        try std.testing.expect(!tree.truncated);

        errdefer std.debug.print("seed: {d}\n", .{seed});
        for (annotated, parents, 0..) |present, parent, i| {
            if (!present) continue;
            try expectParent(&tree, layout.fmt("n{d}", .{i}), if (parent) |p| layout.fmt("n{d}", .{p}) else null);
        }
    }
}

test "hierarchy and state JSON is additive, finite, and never discloses private nodes" {
    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();
    const full = Bounds{ .x = 0, .y = 0, .w = 100, .h = 100 };
    var w = SemanticWriter{ .tree = &tree, .clip_bounds = full };

    // No new metadata: byte-identical to the v1.1.0 encoding.
    w.emit(.{ .id = "plain", .role = .button, .label = "Go" }, full);
    {
        const json = try testValidateJson(&tree, true);
        defer std.testing.allocator.free(json);
        try std.testing.expectEqualStrings("[{\"id\":\"plain\",\"role\":\"button\",\"label\":\"Go\",\"value\":\"\"," ++
            "\"bounds\":[0.0,0.0,100.0,100.0],\"visible_bounds\":[0.0,0.0,100.0,100.0],\"visible\":true," ++
            "\"clipped\":false,\"occluded\":false,\"focused\":false,\"disabled\":false,\"actions\":[]}]", json);
    }

    tree.reset();
    w.emit(.{ .id = "panel" }, full);
    w.emit(.{ .id = "vault", .privacy = .hidden, .parent_id = "panel", .value_now = 9.5 }, full);
    w.emit(.{ .id = "gain", .role = .slider, .parent_id = "vault", .value_min = -1, .value_max = std.math.inf(f64), .value_now = 0.25, .checked = false, .selected = true }, full);
    w.emit(.{ .id = "pin", .privacy = .secret, .value_min = 11, .value_max = 77, .value_now = 42, .checked = true, .selected = true }, full);
    const json = try testValidateJson(&tree, true);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.find(u8, json, "vault") == null);
    try std.testing.expect(std.mem.find(u8, json, ",\"parent_id\":\"panel\",\"checked\":false,\"selected\":true,\"value_min\":-1,\"value_now\":0.25,\"actions\"") != null);
    const secret = json[std.mem.find(u8, json, "\"id\":\"pin\"").?..];
    for ([_][]const u8{ "value_", "checked", "selected", "42", "77", "11" }) |leak| {
        try std.testing.expect(std.mem.find(u8, secret, leak) == null);
    }
}
