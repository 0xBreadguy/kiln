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
    /// Intersection of `bounds` with all enclosing Clay clip/scroll containers and the viewport.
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

/// Passed to `ViewportHooks.describe` so 3D/custom GPU viewports can publish projected 2D
/// handles, targets, and telemetry directly into Kiln's semantic snapshot.
pub const SemanticWriter = struct {
    tree: *SemanticTree,
    clip_bounds: Bounds,

    pub fn emit(self: *SemanticWriter, ann: Annotation, bounds: Bounds) void {
        const vis_bounds = Bounds.intersect(bounds, self.clip_bounds);
        const vis = vis_bounds.w > 0.0 and vis_bounds.h > 0.0;
        const clipped = !vis or !contains(self.clip_bounds, bounds);
        self.tree.appendResolved(.{
            .id = self.tree.dupe(ann.id),
            .role = ann.role,
            .label = self.tree.dupe(ann.label),
            .value = self.tree.dupe(ann.value),
            .bounds = bounds,
            .visible_bounds = vis_bounds,
            .visible = vis,
            .clipped = clipped,
            .focused = ann.focused,
            .disabled = ann.disabled,
            .modal = ann.modal,
            .privacy = ann.privacy,
            .actions = ann.actions,
            .meta_json = if (ann.meta_json) |m| self.tree.dupe(m) else null,
        });
    }
};

pub const SemanticTree = struct {
    arena: std.heap.ArenaAllocator,
    pending: std.ArrayList(PendingEntry) = .empty,
    nodes: std.ArrayList(ResolvedNode) = .empty,
    focus_id: ?[]const u8 = null,
    focus_privacy: Privacy = .public,
    modal_barrier_index: ?usize = null,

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
        self.focus_id = null;
        self.focus_privacy = .public;
        self.modal_barrier_index = null;
    }

    fn dupe(self: *SemanticTree, s: []const u8) []const u8 {
        if (s.len == 0) return "";
        return self.arena.allocator().dupe(u8, s) catch "";
    }

    /// Annotate a Clay element during layout. Resolved after `endLayout()`.
    pub fn annotate(self: *SemanticTree, clay_id: clay.Clay_ElementId, ann: Annotation) void {
        const a = self.arena.allocator();
        self.pending.append(a, .{
            .clay_id = clay_id,
            .ann = .{
                .id = self.dupe(ann.id),
                .role = ann.role,
                .label = self.dupe(ann.label),
                .value = self.dupe(ann.value),
                .focused = ann.focused,
                .disabled = ann.disabled,
                .modal = ann.modal,
                .privacy = ann.privacy,
                .actions = ann.actions,
                .meta_json = if (ann.meta_json) |m| self.dupe(m) else null,
            },
        }) catch {};
    }

    pub fn appendResolved(self: *SemanticTree, node: ResolvedNode) void {
        if (node.modal and node.visible) {
            for (self.nodes.items) |*prev| {
                prev.occluded = true;
            }
            self.modal_barrier_index = self.nodes.items.len;
        }
        if (node.focused) {
            self.focus_id = node.id;
            self.focus_privacy = node.privacy;
        }
        self.nodes.append(self.arena.allocator(), node) catch {};
    }

    /// Resolves all pending Clay annotations against post-layout bounding boxes and
    /// nested Clay scissor/scroll clip ancestors.
    pub fn resolve(self: *SemanticTree, layout: *clay_mod.LayoutContext) void {
        for (self.pending.items) |entry| {
            if (layout.resolveElementBox(entry.clay_id)) |box| {
                const bb = Bounds{ .x = box.x, .y = box.y, .w = box.w, .h = box.h };
                const clip = Bounds{ .x = box.clip_x, .y = box.clip_y, .w = box.clip_w, .h = box.clip_h };
                const vis_bounds = Bounds.intersect(bb, clip);
                const visible = vis_bounds.w > 0.0 and vis_bounds.h > 0.0;
                const clipped = !visible or !contains(clip, bb);
                self.appendResolved(.{
                    .id = entry.ann.id,
                    .role = entry.ann.role,
                    .label = entry.ann.label,
                    .value = entry.ann.value,
                    .bounds = bb,
                    .visible_bounds = vis_bounds,
                    .visible = visible,
                    .clipped = clipped,
                    .focused = entry.ann.focused,
                    .disabled = entry.ann.disabled,
                    .modal = entry.ann.modal,
                    .privacy = entry.ann.privacy,
                    .actions = entry.ann.actions,
                    .meta_json = entry.ann.meta_json,
                });
            } else {
                const empty = Bounds{ .x = 0, .y = 0, .w = 0, .h = 0 };
                self.appendResolved(.{
                    .id = entry.ann.id,
                    .role = entry.ann.role,
                    .label = entry.ann.label,
                    .value = entry.ann.value,
                    .bounds = empty,
                    .visible_bounds = empty,
                    .visible = false,
                    .clipped = true,
                    .focused = entry.ann.focused,
                    .disabled = entry.ann.disabled,
                    .modal = entry.ann.modal,
                    .privacy = entry.ann.privacy,
                    .actions = entry.ann.actions,
                    .meta_json = entry.ann.meta_json,
                });
            }
        }
    }

    /// Focused node ID suitable for external/agent snapshots (`null` if focused node is `.hidden`).
    pub fn publicFocusId(self: *const SemanticTree) ?[]const u8 {
        if (self.focus_privacy == .hidden) return null;
        return self.focus_id;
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
        var id_count: usize = 0;
        var label_count: usize = 0;

        for (self.nodes.items) |*n| {
            if (n.privacy == .hidden) continue;
            if (std.mem.eql(u8, n.id, query)) {
                id_count += 1;
                id_match = n;
            }
            if (n.label.len > 0 and std.mem.eql(u8, n.label, query)) {
                label_count += 1;
                label_match = n;
            }
        }

        if (id_count > 1 or label_count > 1) return .ambiguous;
        if (id_match) |by_id| {
            if (label_match) |by_label| {
                if (by_label != by_id) return .ambiguous;
            }
            return .{ .found = by_id };
        }
        if (label_match) |by_label| return .{ .found = by_label };
        return .not_found;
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

    /// Writes semantic nodes as a JSON array.
    /// `include_clipped` includes off-screen/clipped nodes (`!visible`), while nodes marked
    /// `privacy == .hidden` are always omitted and `privacy == .secret` nodes redact `value`
    /// and omit `meta_json`.
    pub fn writeNodesJson(self: *const SemanticTree, writer: *std.Io.Writer, include_clipped: bool) !void {
        try writer.writeByte('[');
        var first = true;
        for (self.nodes.items) |n| {
            if (n.privacy == .hidden) continue;
            if (!include_clipped and !n.visible) continue;
            if (!first) try writer.writeByte(',');
            first = false;
            try writer.writeAll("{\"id\":");
            try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
            try writer.print(",\"role\":\"{s}\",\"label\":", .{n.role.name()});
            try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
            try writer.writeAll(",\"value\":");
            try std.json.Stringify.encodeJsonString(if (n.privacy == .secret) REDACTED_VALUE else n.value, .{}, writer);
            try writer.print(
                ",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible_bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"clipped\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}",
                .{
                    n.bounds.x,
                    n.bounds.y,
                    n.bounds.w,
                    n.bounds.h,
                    n.visible_bounds.x,
                    n.visible_bounds.y,
                    n.visible_bounds.w,
                    n.visible_bounds.h,
                    n.visible,
                    n.clipped,
                    n.occluded,
                    n.focused,
                    n.disabled,
                },
            );
            if (n.modal) try writer.writeAll(",\"modal\":true");
            if (n.privacy == .secret) try writer.writeAll(",\"privacy\":\"secret\"");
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
                if (n.meta_json) |m| {
                    try writer.writeAll(",\"meta\":");
                    try writer.writeAll(m);
                }
            }
            try writer.writeByte('}');
        }
        try writer.writeByte(']');
    }
};

fn contains(outer: Bounds, inner: Bounds) bool {
    return inner.x >= outer.x - 0.5 and inner.y >= outer.y - 0.5 and
        inner.x + inner.w <= outer.x + outer.w + 0.5 and inner.y + inner.h <= outer.y + outer.h + 0.5;
}

fn dummyMeasure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.Clay_Dimensions {
    return .{ .width = 40, .height = @floatFromInt(sz) };
}

test "SemanticTree resolves Clay bounds and emits clean JSON" {
    const layout = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 800, .height = 600 }, dummyMeasure, null);
    defer layout.deinit();

    var tree = SemanticTree.init(std.testing.allocator);
    defer tree.deinit();

    layout.beginLayout();
    tree.reset();
    const btn_id = clay_mod.id("export.render_4k");
    clay_mod.openElement(.{
        .id = clay_mod.id("root"),
        .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() }, .padding = clay_mod.paddingAll(24) },
    });
    clay_mod.openElement(.{
        .id = btn_id,
        .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(180), .height = clay_mod.sizingFixed(44) } },
    });
    tree.annotate(btn_id, .{
        .id = "export.render_4k",
        .role = .button,
        .label = "Render 4K",
        .focused = true,
        .actions = .{ .click = true },
    });
    clay_mod.closeElement();
    clay_mod.closeElement();
    _ = layout.endLayout();

    tree.resolve(layout);
    const node = tree.find("export.render_4k").?;
    try std.testing.expect(node.visible);
    try std.testing.expect(!node.clipped);
    try std.testing.expect(!node.occluded);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), node.bounds.x, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 180.0), node.visible_bounds.w, 0.5);
    try std.testing.expectEqualStrings("export.render_4k", tree.publicFocusId().?);

    var json_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json_buf.deinit();
    try tree.writeNodesJson(&json_buf.writer, false);
    try std.testing.expect(std.mem.find(u8, json_buf.written(), "\"id\":\"export.render_4k\"") != null);
    try std.testing.expect(std.mem.find(u8, json_buf.written(), "\"actions\":[\"click\"]") != null);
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
    const ids = [_][]const u8{ "item.0", "item.1", "item.2", "item.3", "item.4" };
    for (ids) |name| {
        const cid = clay_mod.id(name);
        clay_mod.openElement(.{
            .id = cid,
            .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(60) } },
        });
        tree.annotate(cid, .{
            .id = name,
            .role = .list_item,
            .label = name,
            .actions = .{ .click = true },
        });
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
