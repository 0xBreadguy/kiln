//! Controls Inspector example (~290 lines):
//! Demonstrates composing `kiln` (Clay layout, `KLA1` baked font metrics, `SemanticTree` clip/privacy
//! truth, batched semantic `act`, `Spring` motion) with opt-in `kiln-behaviors` (`SliderState`,
//! `TextEdit`, `ScrollState`, `TabFocusOrder`) — verified deterministically via `CpuDriver`.
const std = @import("std");
const kiln = @import("kiln");
const behaviors = @import("kiln-behaviors");

const clay = kiln.layout.clay;
const semantics = kiln.layout.semantics;
const host = kiln.host.types;
const session_mod = kiln.headless.session;
const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

const DEMO_ATLAS = @embedFile("demo_atlas");

const InspectorApp = struct {
    allocator: std.mem.Allocator,
    gain: behaviors.SliderState = behaviors.SliderState.init(0.0, 100.0, 50.0, 5.0),
    gain_smooth: kiln.motion.Spring = kiln.motion.Spring.init(50.0),
    preset_name: behaviors.TextEdit = .{},
    api_token: behaviors.TextEdit = .{},
    scroll: behaviors.ScrollState = .{},
    /// Always one of `focus_ring`'s static ids, so it stays valid across frames.
    focused_id: []const u8 = "ctrl.name",

    const focus_ring = [_]behaviors.FocusItem{
        .{ .id = "ctrl.name" },
        .{ .id = "ctrl.gain" },
        .{ .id = "ctrl.token" },
    };

    /// Maps a callback's borrowed target id (valid only for that frame) to its static `focus_ring` id.
    fn focusRingId(target: []const u8) ?[]const u8 {
        for (focus_ring) |item| {
            if (std.mem.eql(u8, item.id, target)) return item.id;
        }
        return null;
    }

    fn deinit(self: *InspectorApp) void {
        self.preset_name.deinit(self.allocator);
        self.api_token.deinit(self.allocator);
    }

    fn callbacks(self: *InspectorApp) session_mod.AppCallbacks {
        return .{
            .ctx = self,
            .update = update,
            .layout = layout,
            .on_event = onEvent,
            .scroll_into_view = reveal,
            .on_action = onAction,
        };
    }

    fn update(raw: *anyopaque, dt: f32, _: f64, _: u64) bool {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.gain_smooth.step(dt, false);
        const scrolling = self.scroll.step(dt);
        return !self.gain_smooth.isSettled() or scrolling;
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const name_id = clay.id("ctrl.name");
        const gain_id = clay.id("ctrl.gain");
        const token_id = clay.id("ctrl.token");
        const scroll_id = clay.id("panel.list");

        self.scroll.setExtents(280, 120, 280, 320);

        clay.openElement(.{
            .id = clay.id("root"),
            .layout = .{
                .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() },
                .padding = clay.paddingAll(20),
                .childGap = 12,
                .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM,
            },
            .backgroundColor = clay.rgba(14, 15, 18, 255),
        });

        // 1. Editable preset name
        clay.openElement(.{ .id = name_id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(280), .height = clay.sizingFixed(36) }, .padding = .{ .left = 10, .right = 10, .top = 8, .bottom = 8 } } });
        const name_val = l.dupeStr(self.preset_name.text());
        clay.text(if (name_val.len > 0) name_val else "Untitled", .{ .fontId = 0, .fontSize = 16, .textColor = clay.rgba(235, 238, 244, 255) });
        sem.annotate(name_id, .{
            .id = "ctrl.name",
            .role = .input,
            .label = "Preset Name",
            .value = name_val,
            .focused = std.mem.eql(u8, self.focused_id, "ctrl.name"),
            .actions = .{ .focus = true, .text = true },
        });
        clay.closeElement();

        // 2. Stepped slider backed by SliderState + Spring
        clay.openElement(.{ .id = gain_id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(280), .height = clay.sizingFixed(36) }, .padding = .{ .left = 10, .right = 10, .top = 8, .bottom = 8 } } });
        const gain_label = l.fmt("Gain {d:.1}%", .{self.gain_smooth.value});
        clay.text(gain_label, .{ .fontId = 2, .fontSize = 14, .textColor = clay.rgba(210, 220, 240, 255) });
        sem.annotate(gain_id, .{
            .id = "ctrl.gain",
            .role = .slider,
            .label = "Master Gain",
            .value = l.fmt("{d:.1}", .{self.gain.value}),
            .focused = std.mem.eql(u8, self.focused_id, "ctrl.gain"),
            .actions = .{ .focus = true, .adjust = true },
        });
        clay.closeElement();

        // 3. Privacy-masked secret input (redacted in snapshot + masked in PNG/probes)
        clay.openElement(.{ .id = token_id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(280), .height = clay.sizingFixed(36) }, .padding = .{ .left = 10, .right = 10, .top = 8, .bottom = 8 } } });
        clay.text("••••••••", .{ .fontId = 2, .fontSize = 14, .textColor = clay.rgba(180, 185, 195, 255) });
        sem.annotate(token_id, .{
            .id = "ctrl.token",
            .role = .input,
            .label = "API Token",
            .value = l.dupeStr(self.api_token.text()),
            .privacy = .secret,
            .focused = std.mem.eql(u8, self.focused_id, "ctrl.token"),
            .actions = .{ .focus = true, .text = true },
        });
        clay.closeElement();

        // 4. Clipped scroll panel (first rows visible, bottom rows clipped out of visible_bounds)
        clay.openElement(.{
            .id = scroll_id,
            .layout = .{
                .sizing = .{ .width = clay.sizingFixed(280), .height = clay.sizingFixed(120) },
                .childGap = 6,
                .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM,
            },
            .clip = .{ .vertical = true, .childOffset = .{ .x = 0, .y = -self.scroll.offset[1] } },
        });
        for (0..8) |i| {
            const row_id = clay.idIndexed("item", @intCast(i));
            clay.openElement(.{ .id = row_id, .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingFixed(34) }, .padding = .{ .left = 8, .right = 8, .top = 6, .bottom = 6 } } });
            const lbl = l.fmt("Layer {d}", .{i});
            clay.text(lbl, .{ .fontId = 0, .fontSize = 14, .textColor = clay.rgba(220, 224, 232, 255) });
            sem.annotate(row_id, .{ .id = l.fmt("item.{d}", .{i}), .role = .list_item, .label = lbl, .actions = .{ .click = true } });
            clay.closeElement();
        }
        clay.closeElement();

        clay.closeElement();
    }

    fn reveal(raw: *anyopaque, node: *const semantics.ResolvedNode) bool {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const suffix = std.mem.cutPrefix(u8, node.id, "item.") orelse return false;
        const index = std.fmt.parseInt(u8, suffix, 10) catch return false;
        return self.scroll.ensureVisibleY(@as(f32, @floatFromInt(index)) * 40, 34, 0);
    }

    fn onEvent(raw: *anyopaque, ev: host.Event) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        switch (ev) {
            .key_down => |k| {
                if (k.key == .tab) {
                    if (behaviors.TabFocusOrder.step(&focus_ring, self.focused_id, k.mods.shift)) |next_id| {
                        self.focused_id = next_id;
                    }
                }
            },
            .wheel => |w| {
                _ = self.scroll.scrollBy(0.0, -w.dy * 32.0);
            },
            else => {},
        }
    }

    fn onAction(raw: *anyopaque, act: session_mod.SemanticAction) session_mod.ActionResult {
        const self: *@This() = @ptrCast(@alignCast(raw));
        if (std.mem.eql(u8, act.action, "focus")) {
            self.focused_id = focusRingId(act.target) orelse return .{ .err = "unhandled" };
            return .ok;
        }
        if (std.mem.eql(u8, act.action, "text")) {
            const val = act.value orelse return .{ .err = "missing_text" };
            const ed: *behaviors.TextEdit = if (std.mem.eql(u8, act.target, "ctrl.token"))
                &self.api_token
            else
                &self.preset_name;
            _ = ed.insertText(self.allocator, val) catch return .{ .err = "oom" };
            return .ok;
        }
        if (std.mem.eql(u8, act.action, "adjust") and std.mem.eql(u8, act.target, "ctrl.gain")) {
            if (act.delta) |d| {
                _ = self.gain.nudge(d, false);
                self.gain_smooth.setTarget(self.gain.value, false);
            }
            return .ok;
        }
        return .{ .err = "unhandled" };
    }
};

pub fn main() !void {
    var gpa: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    const result = runControlsInspector(gpa.allocator());
    if (gpa.deinit() != 0) return error.MemoryLeak;
    return result;
}

fn runControlsInspector(allocator: std.mem.Allocator) !void {
    var app = InspectorApp{ .allocator = allocator };
    defer app.deinit();
    try app.api_token.setText(allocator, "sk-live-secret-token");

    var drv = try CpuDriver.init(allocator, .{ .width = 640, .height = 480 }, DEMO_ATLAS, app.callbacks());
    defer drv.deinit();

    // Batched multi-step semantic workflow + inline snapshot
    const batch =
        "{\"op\":\"act\",\"include_snapshot\":true,\"steps\":[" ++
        "{\"action\":\"text\",\"target\":\"Preset Name\",\"text\":\"Warm Studio\"}," ++
        "{\"action\":\"adjust\",\"target\":\"Master Gain\",\"delta\":4}," ++
        "{\"action\":\"key\",\"key\":\"tab\"}" ++
        "]}";
    const resp = try drv.commandAlloc(allocator, batch);
    defer allocator.free(resp);

    try std.testing.expect(std.mem.find(u8, resp, "\"ok\":true") != null);
    try std.testing.expectEqualStrings("Warm Studio", app.preset_name.text());
    try std.testing.expectEqual(@as(f32, 70.0), app.gain.value);
    try std.testing.expectEqualStrings("ctrl.gain", app.focused_id);
    // Secret value is redacted in snapshot JSON
    try std.testing.expect(std.mem.find(u8, resp, "sk-live-secret-token") == null);
    try std.testing.expect(std.mem.find(u8, resp, "\"value\":\"[redacted]\"") != null);

    // Bottom row starts clipped outside the 120px scroll panel
    try std.testing.expect(!drv.find("item.7").?.visible);
    const deny = struct {
        fn allow(_: ?*anyopaque, _: session_mod.PolicyAction) bool {
            return false;
        }
    }.allow;
    drv.setPolicyGate(deny, null);
    const refused = try drv.click("Layer 7");
    defer allocator.free(refused);
    try std.testing.expect(std.mem.find(u8, refused, "action_refused") != null);
    try std.testing.expectEqual(@as(f32, 0), app.scroll.offset[1]);
    drv.setPolicyGate(null, null);
    const clicked = try drv.click("Layer 7");
    defer allocator.free(clicked);
    try std.testing.expect(std.mem.find(u8, clicked, "\"ok\":true") != null);
    try std.testing.expect(drv.find("item.7").?.visible);
    const frame_before = drv.session.clock.frame_index;
    const pointed = try drv.commandAlloc(allocator, "{\"op\":\"act\",\"target\":\"Layer 7\",\"move_to\":[0.25,0.5]}");
    defer allocator.free(pointed);
    try std.testing.expect(std.mem.find(u8, pointed, "\"ok\":true") != null);
    try std.testing.expectEqual(frame_before + 1, drv.session.clock.frame_index);
    const box = drv.find("item.7").?.visible_bounds;
    try std.testing.expectEqual(box.x + 0.25 * box.w, drv.session.last_pointer_pos[0]);
    try std.testing.expect(drv.session.pointer_capture == .none);
    // Settle the spring deterministically
    _ = drv.settle(180);
    try std.testing.expectApproxEqAbs(@as(f32, 70.0), app.gain_smooth.value, 0.25);
}

test "controls_inspector verifies behaviors, clip truth, privacy redaction, and batched act" {
    try runControlsInspector(std.testing.allocator);
}

test "focus set by a semantic action outlives the semantic tree that named it" {
    const allocator = std.testing.allocator;
    var app = InspectorApp{ .allocator = allocator };
    defer app.deinit();
    {
        var drv = try CpuDriver.init(allocator, .{ .width = 640, .height = 480 }, DEMO_ATLAS, app.callbacks());
        defer drv.deinit();

        const focused = try drv.commandAlloc(allocator, "{\"op\":\"act\",\"action\":\"focus\",\"target\":\"API Token\"}");
        defer allocator.free(focused);
        try std.testing.expect(std.mem.find(u8, focused, "\"ok\":true") != null);

        // Each new value length shifts every later allocation in the per-frame semantic arena.
        for (0..4) |_| {
            _ = try app.preset_name.insertText(allocator, "preset ");
            drv.stepOne();
            try std.testing.expectEqualStrings("ctrl.token", app.focused_id);
            try std.testing.expect(drv.find("ctrl.token").?.focused);
        }
    }
    // The driver freed its arenas, so a borrowed id would dangle here.
    try std.testing.expectEqualStrings("ctrl.token", app.focused_id);
}
