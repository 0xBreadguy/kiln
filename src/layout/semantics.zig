//! Zero-steady-alloc semantic element tree for headless agent observability.
//! Apps annotate Clay elements (and custom 3D viewports via `SemanticWriter`) during layout;
//! post-layout resolution attaches exact Clay bounding boxes, clip visibility, and focus state.
const std = @import("std");
const clay_mod = @import("clay.zig");
const clay = clay_mod.c;

pub const Role = enum {
    button,
    slider,
    toggle,
    input,
    tab,
    list_item,
    viewport,
    viewport_object,
    text,
    dialog,
    panel,
    custom,
};

pub const ActionFlags = packed struct(u8) {
    click: bool = false,
    adjust: bool = false,
    drag: bool = false,
    focus: bool = false,
    text: bool = false,
    _pad: u3 = 0,
};

pub const Annotation = struct {
    id: []const u8,
    role: Role = .custom,
    label: []const u8 = "",
    value: []const u8 = "",
    focused: bool = false,
    disabled: bool = false,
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
};

pub const ResolvedNode = struct {
    id: []const u8,
    role: Role,
    label: []const u8,
    value: []const u8,
    bounds: Bounds,
    visible: bool,
    clipped: bool,
    focused: bool,
    disabled: bool,
    actions: ActionFlags,
    meta_json: ?[]const u8 = null,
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
        const vis = intersects(bounds, self.clip_bounds) and bounds.w > 0.0 and bounds.h > 0.0;
        const clipped = !contains(self.clip_bounds, bounds);
        self.tree.appendResolved(.{
            .id = self.tree.dupe(ann.id),
            .role = ann.role,
            .label = self.tree.dupe(ann.label),
            .value = self.tree.dupe(ann.value),
            .bounds = bounds,
            .visible = vis,
            .clipped = clipped,
            .focused = ann.focused,
            .disabled = ann.disabled,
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
                .actions = ann.actions,
                .meta_json = if (ann.meta_json) |m| self.dupe(m) else null,
            },
        }) catch {};
    }

    pub fn appendResolved(self: *SemanticTree, node: ResolvedNode) void {
        if (node.focused) self.focus_id = node.id;
        self.nodes.append(self.arena.allocator(), node) catch {};
    }

    /// Resolves all pending Clay annotations against actual post-layout bounding boxes.
    pub fn resolve(self: *SemanticTree, layout: *clay_mod.LayoutContext) void {
        const screen = Bounds{ .x = 0, .y = 0, .w = layout.logical_w, .h = layout.logical_h };
        for (self.pending.items) |entry| {
            const data = layout.getElementData(entry.clay_id);
            const bb: Bounds = if (data.found) .{
                .x = data.boundingBox.x,
                .y = data.boundingBox.y,
                .w = data.boundingBox.width,
                .h = data.boundingBox.height,
            } else .{ .x = 0, .y = 0, .w = 0, .h = 0 };
            const visible = data.found and bb.w > 0.0 and bb.h > 0.0 and intersects(bb, screen);
            const clipped = !data.found or !contains(screen, bb);
            self.appendResolved(.{
                .id = entry.ann.id,
                .role = entry.ann.role,
                .label = entry.ann.label,
                .value = entry.ann.value,
                .bounds = bb,
                .visible = visible,
                .clipped = clipped,
                .focused = entry.ann.focused,
                .disabled = entry.ann.disabled,
                .actions = entry.ann.actions,
                .meta_json = entry.ann.meta_json,
            });
        }
    }

    pub fn find(self: *const SemanticTree, target_id: []const u8) ?*const ResolvedNode {
        for (self.nodes.items) |*n| {
            if (std.mem.eql(u8, n.id, target_id)) return n;
        }
        return null;
    }

    pub fn writeNodesJson(self: *const SemanticTree, writer: *std.Io.Writer, include_hidden: bool) !void {
        try writer.writeByte('[');
        var first = true;
        for (self.nodes.items) |n| {
            if (!include_hidden and !n.visible) continue;
            if (!first) try writer.writeByte(',');
            first = false;
            try writer.writeAll("{\"id\":");
            try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
            try writer.print(",\"role\":\"{s}\",\"label\":", .{@tagName(n.role)});
            try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
            try writer.writeAll(",\"value\":");
            try std.json.Stringify.encodeJsonString(n.value, .{}, writer);
            try writer.print(
                ",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"clipped\":{},\"focused\":{},\"disabled\":{},\"actions\":[",
                .{ n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h, n.visible, n.clipped, n.focused, n.disabled },
            );
            var afirst = true;
            inline for (.{ "click", "adjust", "drag", "focus", "text" }) |act| {
                if (@field(n.actions, act)) {
                    if (!afirst) try writer.writeByte(',');
                    afirst = false;
                    try writer.writeAll("\"" ++ act ++ "\"");
                }
            }
            try writer.writeByte(']');
            if (n.meta_json) |m| {
                try writer.writeAll(",\"meta\":");
                try writer.writeAll(m);
            }
            try writer.writeByte('}');
        }
        try writer.writeByte(']');
    }
};

fn intersects(a: Bounds, b: Bounds) bool {
    return a.x < b.x + b.w and a.x + a.w > b.x and a.y < b.y + b.h and a.y + a.h > b.y;
}

fn contains(outer: Bounds, inner: Bounds) bool {
    return inner.x >= outer.x - 0.5 and inner.y >= outer.y - 0.5 and
        inner.x + inner.w <= outer.x + outer.w + 0.5 and inner.y + inner.h <= outer.y + outer.h + 0.5;
}

test "SemanticTree resolves Clay bounds and emits clean JSON" {
    const dummyMeasure = struct {
        fn call(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.Clay_Dimensions {
            return .{ .width = 40, .height = @floatFromInt(sz) };
        }
    }.call;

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
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), node.bounds.x, 0.5);
    try std.testing.expectEqualStrings("export.render_4k", tree.focus_id.?);

    var json_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json_buf.deinit();
    try tree.writeNodesJson(&json_buf.writer, false);
    try std.testing.expect(std.mem.find(u8, json_buf.written(), "\"id\":\"export.render_4k\"") != null);
    try std.testing.expect(std.mem.find(u8, json_buf.written(), "\"actions\":[\"click\"]") != null);
}
