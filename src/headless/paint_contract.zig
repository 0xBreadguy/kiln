//! Automated paint contract: compares what a frame actually painted (the renderer's retained instances
//! and `frame_tables.zig`) with what its `SemanticTree` declares.
//!
//! - `low_contrast`: text of a visible node against the paint behind it, by WCAG 2.1 relative luminance.
//! - `unexpected_clip`: a node the layout reports as unclipped whose paint an enclosing clip or the canvas
//!   edge cuts, such as a label overflowing its button inside a panel.
//! - `broken_border`: a declared border side with no visible paint on it.
//! - `privacy_leak`: a captured framebuffer that still shows unredacted pixels where the frame painted a
//!   `.secret` / `.hidden` node (`Renderer.collectPrivateMaskRects()`), wherever groups moved it. Needs
//!   `Options.framebuffer`.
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
    /// Also scan this capture for pixels of private content that are not redaction.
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
    /// Contrast ratio, clipped share, painted share of the border, or pixels leaked.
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
    var check = Check{ .arena = arena.allocator(), .gpa = allocator, .r = renderer, .sem = sem, .opts = opts, .map = try .init(arena.allocator(), sem) };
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
    /// What the clip rect and the canvas leave of `item.box`.
    visible: Box,
    /// Part of `visible` that the rounded corners of the clip leave, as a box and as a share of the paint.
    shown: Box,
    share: f32 = 1.0,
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
    map: tables.PrivacyMap,
    masks: []const renderer_mod.PrivateMaskRect = &.{},

    fn collect(self: *Check) !void {
        self.r.owners.bindSemantics(self.sem);
        if (self.opts.framebuffer != null) self.masks = try self.r.collectPrivateMaskRects(self.arena, self.sem);
        const canvas = self.r.clips.canvas.box();
        var it = try self.r.paintIterator();
        while (it.next()) |item| {
            const owner = self.r.owners.get(item.owner_id);
            const exact = if (owner) |o| o.semantic_index else tables.NO_SEMANTIC;
            const clip_id = self.r.clips.declared(item.clip_id);
            const visible = tables.intersectBox(tables.intersectBox(item.box, self.r.clips.entry(clip_id).rect), canvas);
            var paint = Paint{
                .item = item,
                .node = if (exact != tables.NO_SEMANTIC) exact else tables.nodeByGeometry(self.sem, item.layout_box, item.lane == .text),
                .visible = visible,
                .shown = visible,
            };
            if (self.r.roundedClipForItem(item, clip_id)) |shape| self.cutCorners(&paint, shape);
            try self.paints.append(self.arena, paint);
        }
    }

    /// Estimates on a grid what the rounded clip `shape` leaves of `p.visible`.
    fn cutCorners(self: *const Check, p: *Paint, shape: tables.ClipEntry) void {
        const v = p.visible;
        if (tables.boxArea(v) <= 0.0) return;
        const x1 = v[2] - 0.01; // boxes are half open
        const y1 = v[3] - 0.01;
        if (shape.contains(v[0], v[1]) and shape.contains(x1, v[1]) and shape.contains(v[0], y1) and shape.contains(x1, y1)) return;
        const cells = 24;
        const step = [2]f32{ (v[2] - v[0]) / cells, (v[3] - v[1]) / cells };
        var painted: f32 = 0;
        var kept: f32 = 0;
        var shown = Box{ v[2], v[3], v[0], v[1] };
        for (0..cells * cells) |cell| {
            const x = v[0] + step[0] * @as(f32, @floatFromInt(cell % cells));
            const y = v[1] + step[1] * @as(f32, @floatFromInt(cell / cells));
            const centre = [2]f32{ x + step[0] * 0.5, y + step[1] * 0.5 };
            // A shape with round corners of its own loses nothing there. Glyph boxes are too sparse to ask.
            if (p.item.lane != .text and self.r.paintSampleAt(p.item, centre[0], centre[1]) == null) continue;
            painted += 1;
            if (!shape.contains(centre[0], centre[1])) continue;
            kept += 1;
            shown = .{ @min(shown[0], x), @min(shown[1], y), @max(shown[2], x + step[0]), @max(shown[3], y + step[1]) };
        }
        if (painted == 0) return;
        p.share = kept / painted;
        p.shown = shown;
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
            if (p.node != index or p.item.lane != .text or tables.boxArea(p.shown) <= 0.0) continue;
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
            const x = p.shown[0] + (p.shown[2] - p.shown[0]) * t;
            const y = for ([_]f32{ 0.5, 0.2, 0.8 }) |v| {
                const at = p.shown[1] + (p.shown[3] - p.shown[1]) * v;
                if (self.r.clipKeeps(p.item, x, at)) break at;
            } else continue;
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
            const lost = 1.0 - tables.boxArea(p.visible) * p.share / area;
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
        const private = self.map.privacy(.{ .clay_id = decl.clay_id, .layout_box = decl.box }) == .hidden;
        try self.report(.{
            .kind = .broken_border,
            .semantic_id = if (own and !private) owner.?.id else null,
            .clay_id = if (private) 0 else decl.clay_id,
            .bounds = if (private) @splat(0.0) else rectOf(group.apply(decl.box)),
            .measured = painted,
            .required = 1.0,
        });
    }

    /// Share of sample points on the declared sides that show border paint. Points that the rounded corner
    /// of a clip removes are meant to be cut and do not count.
    fn borderCoverage(self: *Check, decl: renderer_mod.BorderDecl) f32 {
        const b = decl.box;
        const group = self.r.groups.entries[decl.group_id];
        const size = [2]f32{ b[2] - b[0], b[3] - b[1] };
        const radii = tables.unpackRadii(decl.radii_q);
        const shape = self.r.roundedClip(.sdf_rect, decl.clip_id) orelse tables.ClipEntry{};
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
                const pose = group.apply(.{ p[0], p[1], p[0], p[1] });
                if (shape.rounded() and tables.boxContains(shape.rect, pose[0], pose[1]) and !shape.contains(pose[0], pose[1])) continue;
                total += 1;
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

    /// The masks cover everything the retained frame painted for the node, so only a capture can leak it.
    fn privacy(self: *Check, n: *const semantics_mod.ResolvedNode, index: usize) !void {
        const fb = self.opts.framebuffer orelse return;
        const leaked = try self.unredactedPixels(index, fb);
        if (leaked > 0) try self.report(privateViolation(n, self.sem, @floatFromInt(leaked)));
    }

    fn privateViolation(n: *const semantics_mod.ResolvedNode, sem: *const SemanticTree, measured: f32) PaintContractViolation {
        if (n.privacy == .hidden) return .{ .kind = .privacy_leak, .measured = measured };
        return .{
            .kind = .privacy_leak,
            .semantic_id = n.id,
            .clay_id = sem.clayIdForNode(n),
            .bounds = rectOf(tables.nodeBox(n.bounds)),
            .measured = measured,
        };
    }

    /// Solid fill `FrameRecorder` uses for `.secret` nodes instead of the snapshot hatch.
    const RECORDER_FILL = [4]u8{ 24, 24, 28, 255 };

    /// Pixels of node `index` that no mask over them explains.
    fn unredactedPixels(self: *Check, index: usize, fb: Framebuffer) !usize {
        if (fb.width <= 0 or fb.height <= 0) return error.InvalidFramebuffer;
        const w: usize = @intCast(fb.width);
        const h: usize = @intCast(fb.height);
        if (fb.rgba.len < w * h * 4) return error.InvalidFramebuffer;
        const canvas = tables.Canvas{ .fb_w = fb.width, .fb_h = fb.height, .logical_w = self.r.logical_w, .logical_h = self.r.logical_h };
        var min_x: usize = w;
        var min_y: usize = h;
        var max_x: usize = 0;
        var max_y: usize = 0;
        var rect_count: usize = 0;
        for (self.masks) |mask| {
            if (mask.node != index) continue;
            const px = canvas.toPixels(tables.nodeBox(mask.bounds));
            if (px[2] <= 0 or px[3] <= 0) continue;
            const x0: usize = @intCast(px[0]);
            const y0: usize = @intCast(fb.height - px[1] - px[3]);
            min_x = @min(min_x, x0);
            min_y = @min(min_y, y0);
            max_x = @max(max_x, x0 + @as(usize, @intCast(px[2])));
            max_y = @max(max_y, y0 + @as(usize, @intCast(px[3])));
            rect_count += 1;
        }
        if (rect_count == 0 or max_x <= min_x or max_y <= min_y) return 0;
        if (rect_count == 1) {
            var leaks: usize = 0;
            for (min_y..max_y) |y| for (min_x..max_x) |x| {
                if (!self.redacted(fb, x, y)) leaks += 1;
            };
            return leaks;
        }
        const bw = max_x - min_x;
        var leaked = try std.DynamicBitSetUnmanaged.initEmpty(self.arena, bw * (max_y - min_y));
        for (self.masks) |mask| {
            if (mask.node != index) continue;
            const px = canvas.toPixels(tables.nodeBox(mask.bounds));
            if (px[2] <= 0 or px[3] <= 0) continue;
            const x0: usize = @intCast(px[0]);
            const y0: usize = @intCast(fb.height - px[1] - px[3]);
            for (y0..y0 + @as(usize, @intCast(px[3]))) |y| for (x0..x0 + @as(usize, @intCast(px[2]))) |x| {
                if (!self.redacted(fb, x, y)) leaked.set((y - min_y) * bw + (x - min_x));
            };
        }
        return leaked.count();
    }

    /// Whether the pixel shows the fill of any mask that covers it.
    fn redacted(self: *const Check, fb: Framebuffer, x: usize, y: usize) bool {
        const got = fb.rgba[(y * @as(usize, @intCast(fb.width)) + x) * 4 ..][0..4].*;
        const clear = fb.clear_color orelse self.r.last_clear_color;
        const sx = @as(f32, @floatFromInt(fb.width)) / self.r.logical_w;
        const sy = @as(f32, @floatFromInt(fb.height)) / self.r.logical_h;
        for (self.masks) |mask| {
            const want = session_mod.maskedBoundsPixelAtXY(@intCast(x), @intCast(y), fb.width, fb.height, sx, sy, mask.bounds, mask.privacy, clear) orelse continue;
            if (nearColor(got, want) or (mask.privacy == .secret and nearColor(got, RECORDER_FILL))) return true;
        }
        return false;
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
