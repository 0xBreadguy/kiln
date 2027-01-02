//! Automated paint contract: compares what a frame actually painted (the renderer's retained instances
//! and `frame_tables.zig`) with what its `SemanticTree` declares.
//!
//! - `low_contrast`: text of a visible node against the paint behind it, by WCAG 2.1 relative luminance.
//! - `unexpected_clip`: a node the layout reports as unclipped whose paint an enclosing clip or the canvas
//!   edge cuts, such as a label overflowing its button inside a panel.
//! - `broken_border`: a declared border side with no visible paint on it.
//! - `privacy_leak`: paint of a `.secret` / `.hidden` node outside the rect readback redacts, or a captured
//!   framebuffer that still shows unredacted pixels inside it.
//! - `incomplete_frame`: the frame or the tree was truncated, so nothing else can be trusted.
//!
//! Everything but the optional framebuffer check runs on retained CPU data: no GL, no readback.
const std = @import("std");
const tables = @import("../gfx/frame_tables.zig");
const renderer_mod = @import("../gfx/renderer.zig");
const semantics_mod = @import("../layout/semantics.zig");
const session_mod = @import("session.zig");

const Renderer = renderer_mod.Renderer;
const SemanticTree = semantics_mod.SemanticTree;
const Box = tables.Box;

/// WCAG 2.1 AA minimum for normal-size text; large text and UI components need `3.0`.
pub const BODY_TEXT_CONTRAST: f32 = 4.5;

/// A captured frame after privacy masking, as `HeadlessDriver` returns it.
pub const Framebuffer = struct {
    /// RGBA8, top row first.
    rgba: []const u8,
    width: i32,
    height: i32,
    /// Color the capture blanks `.hidden` nodes with; null uses the clear color of the last `render()`.
    clear_color: ?[4]f32 = null,
};

pub const Options = struct {
    min_contrast: f32 = 3.0,
    /// Stricter minimum for nodes with role `.text`, usually `BODY_TEXT_CONTRAST`. Null = `min_contrast`.
    min_body_contrast: ?f32 = null,
    /// Share of a primitive's box that may be cut before it counts as clipped.
    max_clipped: f32 = 0.1,
    /// Also scan private rects of this capture for pixels that are not redaction.
    framebuffer: ?Framebuffer = null,
};

pub const ViolationKind = enum { low_contrast, unexpected_clip, broken_border, privacy_leak, incomplete_frame };

pub const PaintContractViolation = struct {
    kind: ViolationKind,
    /// Borrowed from the `SemanticTree`. Null for a `.hidden` node, whose location is withheld as well.
    semantic_id: ?[]const u8 = null,
    clay_id: u32 = 0,
    /// Offending paint as `x, y, w, h` in logical px.
    bounds: [4]f32 = @splat(0.0),
    /// Contrast ratio, clipped share, painted share of the border, or px / pixels leaked.
    measured: f32 = 0.0,
    /// Limit `measured` broke: a minimum for contrast and borders, a maximum otherwise.
    required: f32 = 0.0,
};

pub const PaintContractReport = struct {
    ok: bool,
    violations: []PaintContractViolation,
    /// Visible, unobstructed nodes that were compared with their paint.
    checked_nodes: u32,
    /// Strings whose background Kiln cannot know (an image, a viewport, a custom pass). They are not
    /// counted as passing or failing.
    unknown_backgrounds: u32 = 0,

    pub fn deinit(self: *PaintContractReport, allocator: std.mem.Allocator) void {
        allocator.free(self.violations);
        self.violations = &.{};
    }

    pub fn writeJson(self: *const PaintContractReport, writer: *std.Io.Writer) !void {
        try writer.print("{{\"ok\":{},\"checked_nodes\":{d},\"unknown_backgrounds\":{d},\"violations\":[", .{ self.ok, self.checked_nodes, self.unknown_backgrounds });
        for (self.violations, 0..) |v, i| {
            if (i != 0) try writer.writeByte(',');
            try writer.print("{{\"kind\":\"{s}\",\"semantic_id\":", .{@tagName(v.kind)});
            try tables.writeOptString(v.semantic_id, writer);
            try writer.print(",\"clay_id\":{d},\"bounds\":[{d:.2},{d:.2},{d:.2},{d:.2}],\"measured\":{d:.3},\"required\":{d:.3}}}", .{
                v.clay_id, v.bounds[0], v.bounds[1], v.bounds[2], v.bounds[3], v.measured, v.required,
            });
        }
        try writer.writeAll("]}");
    }
};

/// See the module comment. `renderer` must hold a retained frame built from the layout `sem` was
/// resolved against. The report borrows ids from `sem`; free it with `deinit()`.
pub fn verify(allocator: std.mem.Allocator, renderer: *Renderer, sem: *const SemanticTree, opts: Options) !PaintContractReport {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var check = Check{ .arena = arena.allocator(), .gpa = allocator, .r = renderer, .sem = sem, .opts = opts };
    errdefer check.violations.deinit(allocator);
    if (renderer.frameTruncated() or sem.truncated) {
        try check.violations.append(allocator, .{ .kind = .incomplete_frame });
    } else {
        try check.collect();
        for (sem.nodes.items, 0..) |*n, i| try check.node(n, i);
        for (renderer.border_decls.items) |decl| try check.border(decl);
    }
    return .{
        .ok = check.violations.items.len == 0,
        .checked_nodes = check.checked,
        .unknown_backgrounds = check.unknown_backgrounds,
        .violations = try check.violations.toOwnedSlice(allocator),
    };
}

/// Relative-luminance contrast ratio (`1..21`) of two opaque sRGB colors with components in `0..1`.
pub fn contrastRatio(a: [3]f32, b: [3]f32) f32 {
    const la = luminance(a);
    const lb = luminance(b);
    return (@max(la, lb) + 0.05) / (@min(la, lb) + 0.05);
}

fn luminance(c: [3]f32) f32 {
    var lin: [3]f32 = undefined;
    for (&lin, c) |*l, v| l.* = if (v <= 0.04045) v / 12.92 else std.math.pow(f32, (v + 0.055) / 1.055, 2.4);
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}

fn blendOver(under: [3]f32, color: [4]u8) [3]f32 {
    const a = @as(f32, @floatFromInt(color[3])) / 255.0;
    var out: [3]f32 = undefined;
    for (&out, under, color[0..3]) |*o, u, c| o.* = u + (@as(f32, @floatFromInt(c)) / 255.0 - u) * a;
    return out;
}

fn sameBox(a: Box, b: Box) bool {
    for (a, b) |x, y| if (@abs(x - y) > 0.5) return false;
    return true;
}

fn rectOf(b: Box) [4]f32 {
    return .{ b[0], b[1], @max(b[2] - b[0], 0.0), @max(b[3] - b[1], 0.0) };
}

const Paint = struct {
    item: tables.PaintItem,
    node: ?usize,
    /// What the clips and the canvas leave of `item.box`.
    visible: Box,
};

const Check = struct {
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    r: *Renderer,
    sem: *const SemanticTree,
    opts: Options,
    paints: std.ArrayList(Paint) = .empty,
    violations: std.ArrayList(PaintContractViolation) = .empty,
    checked: u32 = 0,
    unknown_backgrounds: u32 = 0,

    fn collect(self: *Check) !void {
        self.r.owners.bindSemantics(self.sem);
        const canvas = self.r.clips.canvas.box();
        var it = try self.r.paintIterator();
        while (it.next()) |item| {
            const owner = self.r.owners.get(item.owner_id);
            const exact = if (owner) |o| o.semantic_index else tables.NO_SEMANTIC;
            const clip = self.r.clips.entry(self.r.clips.declared(item.clip_id)).rect;
            try self.paints.append(self.arena, .{
                .item = item,
                .node = if (exact != tables.NO_SEMANTIC) exact else tables.nodeByGeometry(self.sem, item.layout_box, item.lane == .text),
                .visible = tables.intersectBox(tables.intersectBox(item.box, clip), canvas),
            });
        }
    }

    fn report(self: *Check, v: PaintContractViolation) !void {
        try self.violations.append(self.gpa, v);
    }

    fn node(self: *Check, n: *const semantics_mod.ResolvedNode, index: usize) !void {
        // Private nodes are checked even when the layout hides them: a moved group can expose them.
        if (n.privacy != .public) try self.privacy(n, index);
        if (!n.visible or n.occluded) return;
        self.checked += 1;
        if (n.privacy == .hidden) return;
        if (n.privacy == .public and !n.disabled) try self.contrast(n, index);
        if (!n.clipped) try self.clipping(n, index);
    }

    // --- contrast -----------------------------------------------------------

    /// Reports the least readable string of the node. Disabled controls are exempt, as in WCAG.
    fn contrast(self: *Check, n: *const semantics_mod.ResolvedNode, index: usize) !void {
        const required = if (n.role == .text) self.opts.min_body_contrast orelse self.opts.min_contrast else self.opts.min_contrast;
        var worst: ?PaintContractViolation = null;
        for (self.paints.items, 0..) |p, i| {
            if (p.node != index or p.item.lane != .text or tables.boxArea(p.visible) <= 0.0) continue;
            const ratio = self.textContrast(p, i) orelse {
                self.unknown_backgrounds += 1;
                continue;
            };
            if (ratio >= required or (worst != null and worst.?.measured <= ratio)) continue;
            worst = .{ .kind = .low_contrast, .semantic_id = n.id, .clay_id = p.item.clay_id, .bounds = rectOf(p.visible), .measured = ratio, .required = required };
        }
        if (worst) |v| try self.report(v);
    }

    /// Lowest ratio at three points along the string, or null when none has a known background.
    fn textContrast(self: *Check, p: Paint, order: usize) ?f32 {
        const run = self.r.text_runs.items[p.item.index];
        var color = self.r.text_instances.items[run.first].color;
        const opacity = self.r.groups.entries[p.item.group_id].alpha();
        color[3] = @intFromFloat(@round(@as(f32, @floatFromInt(color[3])) * opacity));
        var lowest: ?f32 = null;
        for ([_]f32{ 0.2, 0.5, 0.8 }) |t| {
            const x = p.visible[0] + (p.visible[2] - p.visible[0]) * t;
            const y = (p.visible[1] + p.visible[3]) * 0.5;
            const under = self.backgroundAt(x, y, order) orelse continue;
            const ratio = contrastRatio(blendOver(under, color), under);
            lowest = if (lowest) |l| @min(l, ratio) else ratio;
        }
        return lowest;
    }

    /// Composites everything painted before `order` at a point, or null when part of it is not known.
    fn backgroundAt(self: *Check, x: f32, y: f32, order: usize) ?[3]f32 {
        const clear = self.r.last_clear_color;
        var known = !self.r.last_transparent_clear;
        var under = [3]f32{ clear[0], clear[1], clear[2] };
        for (self.paints.items[0..order]) |p| {
            if (!tables.boxContains(p.visible, x, y)) continue;
            const sample = self.r.paintSampleAt(p.item, x, y) orelse continue;
            if (!self.r.clipKeeps(p.item, x, y)) continue;
            if (!sample.known) known = false;
            if (sample.known and sample.color[3] == 255) known = true;
            under = blendOver(under, sample.color);
        }
        return if (known) under else null;
    }

    // --- clipping -----------------------------------------------------------

    fn clipping(self: *Check, n: *const semantics_mod.ResolvedNode, index: usize) !void {
        const nb = tables.nodeBox(n.bounds);
        var worst = PaintContractViolation{ .kind = .unexpected_clip, .required = self.opts.max_clipped };
        for (self.paints.items) |p| {
            if (p.node != index) continue;
            switch (p.item.lane) {
                .sdf_rect, .scrim, .image, .text => {},
                else => continue, // consumer drawing may ignore its box
            }
            const area = tables.boxArea(p.item.box);
            if (area <= 0.0 or self.clippedByOwnBox(p.item.clip_id, nb)) continue;
            const lost = 1.0 - tables.boxArea(p.visible) / area;
            if (lost <= self.opts.max_clipped or lost <= worst.measured) continue;
            worst.measured = lost;
            worst.semantic_id = n.id;
            worst.clay_id = p.item.clay_id;
            // A string's box would reveal the length of a secret.
            worst.bounds = rectOf(if (n.privacy == .public) p.item.box else nb);
        }
        if (worst.measured > 0.0) try self.report(worst);
    }

    /// A node that clips at its own box is a scroller: content beyond it is meant to be cut.
    fn clippedByOwnBox(self: *Check, clip_id: u32, nb: Box) bool {
        var i = clip_id;
        while (i != 0) {
            const src = self.r.clips.source(i);
            const free_x = src.local[0] == tables.UNBOUNDED[0];
            const free_y = src.local[1] == tables.UNBOUNDED[1];
            const own = Box{
                if (free_x) nb[0] else src.local[0], if (free_y) nb[1] else src.local[1],
                if (free_x) nb[2] else src.local[2], if (free_y) nb[3] else src.local[3],
            };
            if (!src.internal and sameBox(own, nb)) return true;
            i = src.parent;
        }
        return false;
    }

    // --- borders ------------------------------------------------------------

    fn border(self: *Check, decl: renderer_mod.BorderDecl) !void {
        const group = self.r.groups.entries[decl.group_id];
        if (group.alpha() <= 0.0) return;
        const i = tables.nodeByGeometry(self.sem, decl.box, false);
        const owner: ?*const semantics_mod.ResolvedNode = if (i) |at| &self.sem.nodes.items[at] else null;
        const own = owner != null and sameBox(tables.nodeBox(owner.?.bounds), decl.box);
        // Partly scrolled out of view is fine; what the layout calls fully visible must be painted in full.
        if (own) {
            if (!owner.?.visible or owner.?.clipped) return;
        } else {
            const clip = self.r.clips.entry(decl.clip_id).rect;
            const left = tables.intersectBox(tables.intersectBox(decl.box, clip), self.r.clips.canvas.box());
            if (!sameBox(left, decl.box)) return;
        }
        const painted = self.borderCoverage(decl);
        if (painted >= 1.0) return;
        const private = tables.privacyForPaint(self.sem, decl.clay_id, decl.box, false) == .hidden;
        try self.report(.{
            .kind = .broken_border,
            .semantic_id = if (own and !private) owner.?.id else null,
            .clay_id = if (private) 0 else decl.clay_id,
            .bounds = if (private) @splat(0.0) else rectOf(group.apply(decl.box)),
            .measured = painted,
            .required = 1.0,
        });
    }

    /// Share of sample points on the declared sides that show border paint.
    fn borderCoverage(self: *Check, decl: renderer_mod.BorderDecl) f32 {
        const b = decl.box;
        const group = self.r.groups.entries[decl.group_id];
        const size = [2]f32{ b[2] - b[0], b[3] - b[1] };
        const radii = tables.unpackRadii(decl.radii_q);
        const radius = @min(@max(radii[0], radii[1], radii[2], radii[3]), @min(size[0], size[1]) * 0.5);
        var hit: f32 = 0;
        var total: f32 = 0;
        for (decl.widths, 0..) |width, side| {
            if (width == 0) continue;
            const w: f32 = @floatFromInt(width);
            const along: usize = if (side == 0 or side == 2) 1 else 0;
            const straight = size[along] - 2.0 * radius;
            for ([_]f32{ -0.4, 0.0, 0.4 }) |t| {
                // Clay draws widths larger than the box clamped to it.
                const inset = @min(w, size[1 - along]) * 0.5;
                var p = [2]f32{ if (side == 2) b[2] - inset else b[0] + inset, if (side == 3) b[3] - inset else b[1] + inset };
                p[along] = (b[along] + b[along + 2]) * 0.5 + t * @max(straight - 2.0 * inset, 0.0);
                total += 1;
                const pose = group.apply(.{ p[0], p[1], p[0], p[1] });
                if (self.borderPaintedAt(decl, pose[0], pose[1])) hit += 1;
            }
        }
        return if (total == 0) 1.0 else hit / total;
    }

    fn borderPaintedAt(self: *Check, decl: renderer_mod.BorderDecl, x: f32, y: f32) bool {
        if (!tables.boxContains(self.r.clips.canvas.box(), x, y)) return false;
        for (self.paints.items) |p| {
            if (p.item.lane != .sdf_rect or p.item.index < decl.first or p.item.index >= decl.end) continue;
            const sample = self.r.paintSampleAt(p.item, x, y) orelse continue;
            if (sample.color[3] != 0 and self.r.clipKeeps(p.item, x, y)) return true;
        }
        return false;
    }

    // --- privacy ------------------------------------------------------------

    fn privacy(self: *Check, n: *const semantics_mod.ResolvedNode, index: usize) !void {
        const mask = tables.nodeBox(n.visible_bounds);
        var escaped: f32 = 0;
        for (self.paints.items) |p| {
            const item = p.item;
            if (tables.boxArea(p.visible) <= 0.0 or self.r.groups.entries[item.group_id].alpha() <= 0.0) continue;
            if (!tables.paintBelongsTo(self.sem, index, item.clay_id, item.layout_box, item.lane == .text)) continue;
            if (tables.boxArea(mask) <= 0.0) {
                escaped = @max(escaped, p.visible[2] - p.visible[0], p.visible[3] - p.visible[1]);
                continue;
            }
            const over = @max(mask[0] - p.visible[0], mask[1] - p.visible[1], p.visible[2] - mask[2], p.visible[3] - mask[3]);
            escaped = @max(escaped, over);
        }
        const slack = 2.0; // glyph side bearings and the anti-aliasing fringe
        if (escaped > slack) try self.report(privateViolation(n, self.sem, escaped, slack));
        const leaked = if (self.opts.framebuffer) |fb| try self.unredactedPixels(n, fb) else 0;
        if (leaked > 0) try self.report(privateViolation(n, self.sem, @floatFromInt(leaked), 0));
    }

    fn privateViolation(n: *const semantics_mod.ResolvedNode, sem: *const SemanticTree, measured: f32, required: f32) PaintContractViolation {
        if (n.privacy == .hidden) return .{ .kind = .privacy_leak, .measured = measured, .required = required };
        return .{
            .kind = .privacy_leak,
            .semantic_id = n.id,
            .clay_id = sem.clayIdForNode(n),
            .bounds = rectOf(tables.nodeBox(n.bounds)),
            .measured = measured,
            .required = required,
        };
    }

    /// Solid fill `FrameRecorder` uses for `.secret` nodes instead of the snapshot hatch.
    const RECORDER_FILL = [4]u8{ 24, 24, 28, 255 };

    fn unredactedPixels(self: *Check, n: *const semantics_mod.ResolvedNode, fb: Framebuffer) !usize {
        if (fb.width <= 0 or fb.height <= 0) return error.InvalidFramebuffer;
        const w: usize = @intCast(fb.width);
        const h: usize = @intCast(fb.height);
        if (fb.rgba.len < w * h * 4) return error.InvalidFramebuffer;
        if (!n.visible) return 0;
        const canvas = tables.Canvas{ .fb_w = fb.width, .fb_h = fb.height, .logical_w = self.r.logical_w, .logical_h = self.r.logical_h };
        const px = canvas.toPixels(tables.nodeBox(n.visible_bounds));
        const clear = fb.clear_color orelse self.r.last_clear_color;
        const scale = @as(f32, @floatFromInt(fb.width)) / self.r.logical_w;
        var leaked: usize = 0;
        for (0..@intCast(px[3])) |row| {
            const y = fb.height - px[1] - px[3] + @as(i32, @intCast(row));
            for (0..@intCast(px[2])) |col| {
                const x = px[0] + @as(i32, @intCast(col));
                const want = session_mod.maskedPixelAt(x, y, fb.width, fb.height, scale, self.sem, clear) orelse continue;
                const at = (@as(usize, @intCast(y)) * w + @as(usize, @intCast(x))) * 4;
                const got = fb.rgba[at..][0..4].*;
                if (!nearColor(got, want) and !(n.privacy == .secret and nearColor(got, RECORDER_FILL))) leaked += 1;
            }
        }
        return leaked;
    }

    /// One step per channel absorbs the rounding of a GPU clear.
    fn nearColor(a: [4]u8, b: [4]u8) bool {
        for (a, b) |x, y| if (@max(x, y) - @min(x, y) > 1) return false;
        return true;
    }
};

test "contrastRatio matches the WCAG reference values" {
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), contrastRatio(.{ 0, 0, 0 }, .{ 1, 1, 1 }), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), contrastRatio(.{ 0.3, 0.6, 0.1 }, .{ 0.3, 0.6, 0.1 }), 1e-6);
    // #767676 on white is the well-known darkest grey that still passes AA.
    const grey: f32 = 118.0 / 255.0;
    try std.testing.expectApproxEqAbs(@as(f32, 4.54), contrastRatio(@splat(grey), @splat(1)), 0.01);
}
