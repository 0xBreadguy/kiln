//! Pure-CPU `CpuDriver` (`TestHarness`) running `LayoutContext` + optional metrics-only `TextAtlas`
//! + `SemanticTree` + `VirtualClock` + `AgentSession` with zero EGL/GL dependency.
//! Ideal for microsecond-fast deterministic layout, wrapping, spring-settle, and semantic `act`
//! unit tests directly inside `zig build test`.
const std = @import("std");
const clock_mod = @import("kiln-core").headless.clock;
const motion_mod = @import("kiln-core").motion;
const clay_mod = @import("../layout/clay.zig");
const semantics_mod = @import("../layout/semantics.zig");
const text_atlas = @import("../text/atlas.zig");
const host_mod = @import("../host/host.zig");
const session_mod = @import("session.zig");

pub const Config = struct {
    width: i32 = 1280,
    height: i32 = 720,
    dpr: f32 = 1.0,
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    seed: u64 = 0x4B49_4C4E_0000_0001,
    max_elements: i32 = 2048,

    pub fn validate(self: Config) !f32 {
        const safe_dpr = try session_mod.validateViewport(self.width, self.height, self.dpr);
        try clay_mod.validateMaxElements(self.max_elements);
        return safe_dpr;
    }
};

pub const CpuDriver = struct {
    allocator: std.mem.Allocator,
    atlas: ?*text_atlas.TextAtlas = null,
    layout_ctx: *clay_mod.LayoutContext,
    session: session_mod.AgentSession,
    width: i32,
    height: i32,
    dpr: f32,
    last_command_count: i32 = 0,

    pub fn init(allocator: std.mem.Allocator, cfg: Config, atlas_blob: ?[]const u8, app: session_mod.AppCallbacks) !CpuDriver {
        const safe_dpr = try cfg.validate();
        const atlas: ?*text_atlas.TextAtlas = if (atlas_blob) |blob|
            try text_atlas.TextAtlas.init(allocator, blob, .{ .upload = false })
        else
            null;
        errdefer if (atlas) |a| a.deinitEx(false);

        const logical_w = @as(f32, @floatFromInt(cfg.width)) / safe_dpr;
        const logical_h = @as(f32, @floatFromInt(cfg.height)) / safe_dpr;
        const measure_fn: clay_mod.MeasureTextFn = if (atlas != null) text_atlas.TextAtlas.measureCallback else fallbackMeasure;
        const layout_ctx = try clay_mod.LayoutContext.init(allocator, .{
            .width = logical_w,
            .height = logical_h,
            .max_elements = cfg.max_elements,
        }, measure_fn, atlas);
        errdefer layout_ctx.deinit();

        const clock = clock_mod.VirtualClock.init(cfg.fps_num, cfg.fps_den, cfg.seed);
        return .{
            .allocator = allocator,
            .atlas = atlas,
            .layout_ctx = layout_ctx,
            .session = session_mod.AgentSession.init(allocator, layout_ctx, clock, app),
            .width = cfg.width,
            .height = cfg.height,
            .dpr = safe_dpr,
        };
    }

    pub fn deinit(self: *CpuDriver) void {
        self.session.deinit();
        self.layout_ctx.deinit();
        if (self.atlas) |a| a.deinitEx(false);
    }

    fn fallbackMeasure(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
        return .{ .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.55, .height = @floatFromInt(size) };
    }

    fn backendHooks(self: *CpuDriver) session_mod.BackendHooks {
        return .{
            .ctx = self,
            .render_frame = renderFrameCb,
            .viewport_info = viewportInfoCb,
            .resize = resizeCb,
        };
    }

    fn renderFrameCb(raw: *anyopaque, cmds: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {
        const self: *CpuDriver = @ptrCast(@alignCast(raw));
        self.last_command_count = cmds.length;
    }

    fn viewportInfoCb(raw: *anyopaque) session_mod.ViewportInfo {
        const self: *CpuDriver = @ptrCast(@alignCast(raw));
        return .{ .width = self.width, .height = self.height, .dpr = self.dpr };
    }

    fn resizeCb(raw: *anyopaque, width: i32, height: i32, dpr: f32) anyerror!void {
        const self: *CpuDriver = @ptrCast(@alignCast(raw));
        try self.resize(width, height, dpr);
    }

    pub fn setPolicyGate(self: *CpuDriver, allow_fn: ?session_mod.AllowFn, ctx: ?*anyopaque) void {
        self.session.setPolicyGate(allow_fn, ctx);
    }

    pub fn semantics(self: *const CpuDriver) *const semantics_mod.SemanticTree {
        return &self.session.semantics;
    }

    pub fn hitTest(self: *const CpuDriver, x: f32, y: f32) ?*const semantics_mod.ResolvedNode {
        return self.session.semantics.hitTest(x, y);
    }

    pub fn find(self: *const CpuDriver, id: []const u8) ?*const semantics_mod.ResolvedNode {
        return self.session.semantics.find(id);
    }

    pub fn resolveTarget(self: *const CpuDriver, query: []const u8) semantics_mod.TargetResolution {
        return self.session.semantics.resolveTarget(query);
    }

    pub fn stepOne(self: *CpuDriver) void {
        self.session.stepOne(self.backendHooks());
    }

    pub fn renderCurrent(self: *CpuDriver) void {
        self.session.renderCurrent(self.backendHooks());
    }

    pub fn seekFrames(self: *CpuDriver, frames: u64) void {
        self.session.seekFrames(self.backendHooks(), frames);
    }

    pub fn seekTimeMs(self: *CpuDriver, time_ms: f64) void {
        self.session.clock.seekTimeMs(time_ms);
        self.stepOne();
    }

    pub fn settle(self: *CpuDriver, max_frames: u64) u64 {
        return self.session.settle(self.backendHooks(), max_frames);
    }

    pub fn resize(self: *CpuDriver, width: i32, height: i32, dpr: f32) !void {
        const safe_dpr = try session_mod.validateViewport(width, height, dpr);
        self.width = width;
        self.height = height;
        self.dpr = safe_dpr;
        const lw = @as(f32, @floatFromInt(width)) / safe_dpr;
        const lh = @as(f32, @floatFromInt(height)) / safe_dpr;
        self.layout_ctx.setDimensions(lw, lh);
        self.session.pacer.invalidate();
    }

    pub fn handleCommandJson(self: *CpuDriver, line: []const u8, writer: *std.Io.Writer) !void {
        try self.session.handleCommandJson(self.backendHooks(), line, writer);
    }

    /// Runs a single JSON command and returns the owned response line (caller frees).
    pub fn commandAlloc(self: *CpuDriver, allocator: std.mem.Allocator, line: []const u8) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(allocator);
        errdefer out.deinit();
        try self.handleCommandJson(line, &out.writer);
        return try out.toOwnedSlice();
    }

    pub fn click(self: *CpuDriver, target: []const u8) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try cmd.writer.writeAll("{\"op\":\"act\",\"action\":\"click\",\"target\":");
        try std.json.Stringify.encodeJsonString(target, .{}, &cmd.writer);
        try cmd.writer.writeByte('}');
        return try self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn key(self: *CpuDriver, shortcut: []const u8) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try cmd.writer.writeAll("{\"op\":\"act\",\"action\":\"key\",\"key\":");
        try std.json.Stringify.encodeJsonString(shortcut, .{}, &cmd.writer);
        try cmd.writer.writeByte('}');
        return try self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn text(self: *CpuDriver, target: ?[]const u8, value: []const u8) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try cmd.writer.writeAll("{\"op\":\"act\",\"action\":\"text\"");
        if (target) |t| {
            try cmd.writer.writeAll(",\"target\":");
            try std.json.Stringify.encodeJsonString(t, .{}, &cmd.writer);
        }
        try cmd.writer.writeAll(",\"text\":");
        try std.json.Stringify.encodeJsonString(value, .{}, &cmd.writer);
        try cmd.writer.writeByte('}');
        return try self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn adjust(self: *CpuDriver, target: []const u8, delta: f32) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try cmd.writer.writeAll("{\"op\":\"act\",\"action\":\"adjust\",\"target\":");
        try std.json.Stringify.encodeJsonString(target, .{}, &cmd.writer);
        try cmd.writer.print(",\"delta\":{d:.4}}}", .{delta});
        return try self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn snapshotAlloc(self: *CpuDriver, allocator: std.mem.Allocator, include_hidden: bool) ![]u8 {
        var cmd_buf: std.Io.Writer.Allocating = .init(allocator);
        defer cmd_buf.deinit();
        try cmd_buf.writer.print("{{\"op\":\"snapshot\",\"include_hidden\":{}}}", .{include_hidden});
        return try self.commandAlloc(allocator, cmd_buf.written());
    }
};

pub const TestHarness = CpuDriver;

test "CpuDriver drives layout, spring settle, hitTest, and semantic act with zero EGL" {
    const App = struct {
        slider: motion_mod.Spring = motion_mod.Spring.init(0.2),
        clicks: u32 = 0,
        last_key: host_mod.Key = .unknown,

        fn update(raw: *anyopaque, dt: f32, _: f64, _: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.slider.step(dt, false);
            return !self.slider.isSettled();
        }

        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn_id = clay_mod.id("btn.go");
            const sld_id = clay_mod.id("sld.gain");
            clay_mod.openElement(.{
                .id = clay_mod.id("root"),
                .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() }, .padding = clay_mod.paddingAll(16), .childGap = 12, .layoutDirection = clay_mod.c.CLAY_TOP_TO_BOTTOM },
            });
            clay_mod.openElement(.{ .id = btn_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(160), .height = clay_mod.sizingFixed(40) } } });
            sem.annotate(btn_id, .{ .id = "btn.go", .role = .button, .label = "Trigger", .value = l.fmt("{d}", .{self.clicks}), .actions = .{ .click = true } });
            clay_mod.closeElement();

            clay_mod.openElement(.{ .id = sld_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(200), .height = clay_mod.sizingFixed(32) } } });
            sem.annotate(sld_id, .{ .id = "sld.gain", .role = .slider, .label = "Gain", .value = l.fmt("{d:.2}", .{self.slider.value}), .actions = .{ .adjust = true } });
            clay_mod.closeElement();
            clay_mod.closeElement();
        }

        fn onEvent(raw: *anyopaque, ev: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            switch (ev) {
                .pointer_down => self.clicks += 1,
                .key_down => |k| self.last_key = k.key,
                else => {},
            }
        }

        fn onAction(raw: *anyopaque, act: session_mod.SemanticAction) session_mod.ActionResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (std.mem.eql(u8, act.action, "adjust") and std.mem.eql(u8, act.target, "sld.gain")) {
                if (act.delta) |d| self.slider.setTarget(std.math.clamp(self.slider.target + d, 0.0, 1.0), false);
                return .ok;
            }
            return .{ .err = "unhandled" };
        }
    };

    var app = App{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 640, .height = 480 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
        .on_action = App.onAction,
    });
    defer drv.deinit();

    const r_click = try drv.click("Trigger");
    defer std.testing.allocator.free(r_click);
    try std.testing.expect(std.mem.find(u8, r_click, "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.clicks);

    // Hit-test resolved post-layout geometry directly
    const hit = drv.hitTest(40, 30).?;
    try std.testing.expectEqualStrings("btn.go", hit.id);

    // Adjust slider via semantic action and settle spring deterministically
    const r_adj = try drv.adjust("Gain", 0.6);
    defer std.testing.allocator.free(r_adj);
    try std.testing.expect(std.mem.find(u8, r_adj, "\"ok\":true") != null);
    const steps = drv.settle(180);
    try std.testing.expect(steps > 0 and drv.session.settled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), app.slider.value, 0.01);

    const r_key = try drv.key("ctrl+k");
    defer std.testing.allocator.free(r_key);
    try std.testing.expectEqual(host_mod.Key.k, app.last_key);

    // PNG capture cleanly reports capture_unsupported on pure-CPU driver
    const r_png = try drv.commandAlloc(std.testing.allocator, "{\"op\":\"snapshot\",\"png\":\"nope.png\"}");
    defer std.testing.allocator.free(r_png);
    try std.testing.expect(std.mem.find(u8, r_png, "\"error\":\"capture_unsupported\"") != null);
}

test "CpuDriver validates max_elements and supports custom capacity > 2048" {
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            for (0..2500) |i| {
                const elem_id = clay_mod.idIndexed("cell", @intCast(i));
                clay_mod.openElement(.{ .id = elem_id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(4), .height = clay_mod.sizingFixed(4) } } });
                if (i == 2499) sem.annotate(elem_id, .{ .id = "cell.2499", .role = .list_item, .label = "Last Cell" });
                clay_mod.closeElement();
            }
            clay_mod.closeElement();
        }
    };

    var app = App{};
    const cbs: session_mod.AppCallbacks = .{ .ctx = &app, .update = App.update, .layout = App.layout };
    for ([_]i32{ std.math.minInt(i32), -1, 0, clay_mod.MIN_LAYOUT_ELEMENTS - 1, clay_mod.MAX_LAYOUT_ELEMENTS + 1, std.math.maxInt(i32) }) |bad| {
        try std.testing.expectError(
            error.InvalidMaxElements,
            CpuDriver.init(std.testing.allocator, .{ .width = 320, .height = 240, .max_elements = bad }, null, cbs),
        );
    }

    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 320, .height = 240, .max_elements = 8192 }, null, cbs);
    defer drv.deinit();
    drv.stepOne();
    try std.testing.expectEqual(@as(i32, 8192), drv.layout_ctx.maxElements());
    try std.testing.expect(drv.layout_ctx.elementCount() >= 2502);
    const last = drv.find("cell.2499").?;
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), last.bounds.w, 0.5);
}
