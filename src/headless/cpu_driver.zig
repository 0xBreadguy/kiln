//! Pure-CPU `CpuDriver` (`TestHarness`) running `LayoutContext` + optional metrics-only `TextAtlas`
//! + `SemanticTree` + `VirtualClock` + `AgentSession` with zero EGL/GL dependency.
//! Ideal for microsecond-fast deterministic layout, wrapping, spring-settle, and semantic `act`
//! unit tests directly inside `zig build test`.
const std = @import("std");
const clock_mod = @import("kiln-core").headless.clock;
const motion_mod = @import("kiln-core").motion;
const clay_mod = @import("../layout/clay.zig");
const custom_mod = @import("../layout/custom.zig");
const semantics_mod = @import("../layout/semantics.zig");
const viewport_mod = @import("../gfx/viewport.zig");
const shaders_mod = @import("../gfx/shaders.zig");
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

// Matches Renderer.prepareViewports: an axis not clipped by a command inherits
// the enclosing axis, and pushes beyond depth 64 are counted until balanced.
const ScissorStack = struct {
    stack: [64][4]f32 = undefined,
    depth: usize = 0,
    excess: usize = 0,

    fn push(self: *ScissorStack, bb: clay_mod.c.Clay_BoundingBox, clip: clay_mod.c.Clay_ClipRenderData, width: f32, height: f32) void {
        if (self.depth == self.stack.len) {
            self.excess += 1;
            return;
        }
        const clip_x = clip.horizontal or !clip.vertical;
        const clip_y = clip.vertical or !clip.horizontal;
        var r = self.current() orelse [4]f32{
            if (clip_x) bb.x else 0,
            if (clip_y) bb.y else 0,
            if (clip_x) bb.x + bb.width else width,
            if (clip_y) bb.y + bb.height else height,
        };
        if (clip_x) {
            r[0] = @max(r[0], bb.x);
            r[2] = @min(r[2], bb.x + bb.width);
        }
        if (clip_y) {
            r[1] = @max(r[1], bb.y);
            r[3] = @min(r[3], bb.y + bb.height);
        }
        self.stack[self.depth] = r;
        self.depth += 1;
    }

    fn pop(self: *ScissorStack) void {
        if (self.excess > 0) self.excess -= 1 else if (self.depth > 0) self.depth -= 1;
    }

    fn current(self: *const ScissorStack) ?[4]f32 {
        return if (self.depth > 0) self.stack[self.depth - 1] else null;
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
    last_cmds: clay_mod.c.Clay_RenderCommandArray = .{},
    cpu_program_cache: shaders_mod.ProgramCache,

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
            .cpu_program_cache = .{ .allocator = allocator },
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

    /// Public hook table for hosts that attach recorders or observation callbacks.
    pub fn hooks(self: *CpuDriver) session_mod.BackendHooks {
        return self.backendHooks();
    }

    fn renderFrameCb(raw: *anyopaque, cmds: clay_mod.c.Clay_RenderCommandArray, sem: *semantics_mod.SemanticTree) void {
        const self: *CpuDriver = @ptrCast(@alignCast(raw));
        self.last_command_count = cmds.length;
        self.last_cmds = cmds;
        const width = @as(f32, @floatFromInt(self.width)) / self.dpr;
        const height = @as(f32, @floatFromInt(self.height)) / self.dpr;
        var scissors: ScissorStack = .{};
        const c = clay_mod.c;
        for (self.lastCommands()) |*cmd| {
            switch (cmd.commandType) {
                c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START => scissors.push(cmd.boundingBox, cmd.renderData.clip, width, height),
                c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_END => scissors.pop(),
                c.CLAY_RENDER_COMMAND_TYPE_CUSTOM => {
                    const data = cmd.renderData.custom.customData orelse continue;
                    const element: *const custom_mod.CustomElement = @ptrCast(@alignCast(data));
                    if (element.kind == .gpu_viewport) self.describeViewport(sem, cmd, element.payload.gpu_viewport, scissors.current(), width, height);
                },
                else => {},
            }
        }
    }

    fn describeViewport(self: *CpuDriver, sem: *semantics_mod.SemanticTree, cmd: *const clay_mod.c.Clay_RenderCommand, viewport: viewport_mod.GpuViewport, scissor: ?[4]f32, width: f32, height: f32) void {
        const describe = viewport.hooks.describe orelse return;
        const bb = cmd.boundingBox;
        const box: viewport_mod.LogicalRect = .{ .x = bb.x, .y = bb.y, .w = bb.width, .h = bb.height };
        const logical_clip: ?viewport_mod.LogicalRect = if (scissor) |r| .{
            .x = r[0],
            .y = r[1],
            .w = @max(0.0, r[2] - r[0]),
            .h = @max(0.0, r[3] - r[1]),
        } else null;
        const vp: viewport_mod.ViewportContext = .{
            .logical = box,
            .physical = self.toPixelRect(box, width, height),
            .clip = if (logical_clip) |r| self.toPixelRect(r, width, height) else null,
            .fb_width = self.width,
            .fb_height = self.height,
            .dpr = self.dpr,
            .main_fbo = 0,
            .time_secs = self.session.timeSecs(),
            .dt_secs = self.session.clock.dtSecs(),
            .frame_index = self.session.clock.frame_index,
            .gl_generation = 0,
            .headless = true,
            .caps = .{},
            .program_cache = &self.cpu_program_cache,
        };
        const Bounds = semantics_mod.Bounds;
        var clip = Bounds.intersect(.{ .x = box.x, .y = box.y, .w = box.w, .h = box.h }, .{ .x = 0, .y = 0, .w = width, .h = height });
        if (logical_clip) |r| clip = Bounds.intersect(clip, .{ .x = r.x, .y = r.y, .w = r.w, .h = r.h });
        var writer = sem.viewportWriter(cmd.id, clip);
        describe(viewport.hooks.ctx, vp, &writer);
        writer.finish();
    }

    fn toPixelRect(self: *const CpuDriver, rect: viewport_mod.LogicalRect, width: f32, height: f32) viewport_mod.PixelRect {
        const fb_w: f32 = @floatFromInt(self.width);
        const fb_h: f32 = @floatFromInt(self.height);
        const sx = fb_w / width;
        const sy = fb_h / height;
        const x0 = std.math.clamp(@floor(rect.x * sx), 0.0, fb_w);
        const x1 = std.math.clamp(@ceil((rect.x + rect.w) * sx), 0.0, fb_w);
        const top = std.math.clamp(@floor(rect.y * sy), 0.0, fb_h);
        const bottom = std.math.clamp(@ceil((rect.y + rect.h) * sy), 0.0, fb_h);
        return .{
            .x = @intFromFloat(x0),
            .y = @intFromFloat(fb_h - bottom),
            .w = @intFromFloat(@max(0.0, x1 - x0)),
            .h = @intFromFloat(@max(0.0, bottom - top)),
        };
    }

    /// The last layout's render commands, valid until the next layout begins or the driver is freed.
    pub fn lastCommands(self: *const CpuDriver) []const clay_mod.c.Clay_RenderCommand {
        const cmds = self.last_cmds;
        if (cmds.length <= 0 or cmds.internalArray == null) return &.{};
        return cmds.internalArray[0..@intCast(cmds.length)];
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
        self.session.seekTimeMs(self.backendHooks(), time_ms);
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

    fn runActJson(self: *CpuDriver, action: []const u8, target: ?[]const u8, key_str: ?[]const u8, text_str: ?[]const u8, delta: ?f32) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try cmd.writer.print("{{\"op\":\"act\",\"action\":\"{s}\"", .{action});
        inline for (.{ .{ "target", target }, .{ "key", key_str }, .{ "text", text_str } }) |pair| {
            if (pair[1]) |s| {
                try cmd.writer.writeAll(",\"" ++ pair[0] ++ "\":");
                try std.json.Stringify.encodeJsonString(s, .{}, &cmd.writer);
            }
        }
        if (delta) |d| try cmd.writer.print(",\"delta\":{d:.4}", .{d});
        try cmd.writer.writeByte('}');
        return try self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn click(self: *CpuDriver, target: []const u8) ![]u8 {
        return self.runActJson("click", target, null, null, null);
    }

    pub fn key(self: *CpuDriver, shortcut: []const u8) ![]u8 {
        return self.runActJson("key", null, shortcut, null, null);
    }

    pub fn text(self: *CpuDriver, target: ?[]const u8, value: []const u8) ![]u8 {
        return self.runActJson("text", target, null, value, null);
    }

    pub fn adjust(self: *CpuDriver, target: []const u8, delta: f32) ![]u8 {
        return self.runActJson("adjust", target, null, null, delta);
    }

    fn commandValue(self: *CpuDriver, value: anytype) ![]u8 {
        var cmd: std.Io.Writer.Allocating = .init(self.allocator);
        defer cmd.deinit();
        try std.json.Stringify.value(value, .{}, &cmd.writer);
        return self.commandAlloc(self.allocator, cmd.written());
    }

    pub fn drag(self: *CpuDriver, target: []const u8, from_uv: [2]f32, dx: f32, dy: f32, steps: u32) ![]u8 {
        return self.commandValue(.{ .op = "act", .action = "drag", .target = target, .from = from_uv, .dx = dx, .dy = dy, .steps = steps });
    }

    pub fn wheel(self: *CpuDriver, target: []const u8, dx: f32, dy: f32) ![]u8 {
        return self.commandValue(.{ .op = "act", .action = "wheel", .target = target, .dx = dx, .dy = dy });
    }

    pub fn focus(self: *CpuDriver, target: []const u8) ![]u8 {
        return self.runActJson("focus", target, null, null, null);
    }

    pub fn hover(self: *CpuDriver, target: []const u8, move_to: [2]f32) ![]u8 {
        return self.commandValue(.{ .op = "act", .target = target, .move_to = move_to });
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

test "CpuDriver delivers drag, wheel, focus and hover through AgentSession" {
    const App = struct {
        focus_target: bool = false,
        event_count: usize = 0,
        events: [8]host_mod.Event = undefined,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn layout(raw: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const id = clay_mod.id("control");
            clay_mod.openElement(.{
                .id = id,
                .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(100), .height = clay_mod.sizingFixed(80) } },
                .backgroundColor = .{ .r = 255, .g = 255, .b = 255, .a = 255 },
            });
            sem.annotate(id, .{ .id = "control", .label = "Gain \"A\"", .role = .slider, .actions = .{ .drag = true, .focus = true }, .focused = self.focus_target });
            clay_mod.closeElement();
        }

        fn onEvent(raw: *anyopaque, event: host_mod.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.events[self.event_count] = event;
            self.event_count += 1;
        }

        fn onAction(raw: *anyopaque, action: session_mod.SemanticAction) session_mod.ActionResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.focus_target = std.mem.eql(u8, action.action, "focus") and std.mem.eql(u8, action.target, "control");
            return if (self.focus_target) .ok else .{ .err = "unexpected_action" };
        }
    };

    const allocator = std.testing.allocator;
    var app: App = .{};
    var drv = try CpuDriver.init(allocator, .{ .width = 320, .height = 240 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
        .on_action = App.onAction,
    });
    defer drv.deinit();
    try std.testing.expectEqual(@as(usize, 0), drv.lastCommands().len);

    const hovered = try drv.hover("Gain \"A\"", .{ 0.75, 0.25 });
    defer allocator.free(hovered);
    try std.testing.expect(std.mem.find(u8, hovered, "\"ok\":true") != null);
    const move = app.events[0].pointer_move;
    try std.testing.expectEqual([2]f32{ 75, 20 }, .{ move.x, move.y });
    try std.testing.expectEqual(host_mod.InputSource.agent, move.source);

    const dragged = try drv.drag("control", .{ 0.25, 0.5 }, 20, -10, 2);
    defer allocator.free(dragged);
    try std.testing.expect(std.mem.find(u8, dragged, "\"ok\":true") != null);
    try std.testing.expectEqual(@as(usize, 6), app.event_count);
    const press = app.events[2].pointer_down;
    try std.testing.expectEqual([2]f32{ 25, 40 }, .{ press.x, press.y });
    const drag_move = app.events[3].pointer_move;
    try std.testing.expectEqual([4]f32{ 35, 35, 10, -5 }, .{ drag_move.x, drag_move.y, drag_move.dx, drag_move.dy });
    const release = app.events[5].pointer_up;
    try std.testing.expectEqual([2]f32{ 45, 30 }, .{ release.x, release.y });

    const wheeled = try drv.wheel("control", 1.5, -3.25);
    defer allocator.free(wheeled);
    try std.testing.expect(std.mem.find(u8, wheeled, "\"ok\":true") != null);
    const wheel_event = app.events[6].wheel;
    try std.testing.expectEqual([4]f32{ 50, 40, 1.5, -3.25 }, .{ wheel_event.x, wheel_event.y, wheel_event.dx, wheel_event.dy });

    const focused = try drv.focus("control");
    defer allocator.free(focused);
    try std.testing.expect(std.mem.find(u8, focused, "\"ok\":true") != null);
    try std.testing.expect(drv.find("control").?.focused);
    try std.testing.expectEqual(@as(usize, 7), app.event_count);

    const cmds = drv.lastCommands();
    try std.testing.expectEqual(@as(usize, @intCast(drv.last_command_count)), cmds.len);
    try std.testing.expectEqual(@as(usize, 1), cmds.len);
    try std.testing.expectEqual(clay_mod.id("control").id, cmds[0].id);
    try std.testing.expect(cmds[0].commandType == clay_mod.c.CLAY_RENDER_COMMAND_TYPE_RECTANGLE);
}

test "CpuDriver describes clipped viewports in paint order below a floating modal" {
    const App = struct {
        modal: bool = false,
        prepare_count: usize = 0,
        describe_count: usize = 0,
        context: viewport_mod.ViewportContext = undefined,

        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }

        fn prepare(raw: *anyopaque, _: viewport_mod.ViewportContext) viewport_mod.CompositeResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.prepare_count += 1;
            return .skip;
        }

        fn describe(raw: *anyopaque, vp: viewport_mod.ViewportContext, writer: *semantics_mod.SemanticWriter) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.context = vp;
            self.describe_count += 1;
            const b = vp.logical;
            writer.emit(.{ .id = "projected", .role = .viewport_object, .actions = .{ .click = true } }, .{ .x = b.x, .y = b.y, .w = b.w, .h = b.h });
        }

        fn layout(raw: *anyopaque, l: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const cl = clay_mod;
            cl.openElement(.{
                .id = cl.id("root"),
                .layout = .{ .padding = cl.paddingAll(10), .sizing = .{ .width = cl.sizingGrow(), .height = cl.sizingGrow() } },
            });
            cl.openElement(.{
                .id = cl.id("clip_x"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(70), .height = cl.sizingFixed(40) } },
                .clip = .{ .horizontal = true },
            });
            cl.openElement(.{
                .id = cl.id("clip_y"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(120), .height = cl.sizingFixed(60) } },
                .clip = .{ .vertical = true },
            });
            cl.openElement(.{
                .id = cl.id("viewport"),
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(150), .height = cl.sizingFixed(90) } },
                .custom = .{ .customData = l.allocCustom(custom_mod.CustomElement.gpuViewport(.{
                    .id = 1,
                    .hooks = .{ .ctx = raw, .prepare = prepare, .describe = describe },
                })) },
            });
            cl.closeElement();
            cl.closeElement();
            cl.closeElement();

            const overlay = cl.id("overlay");
            cl.openElement(.{
                .id = overlay,
                .layout = .{ .sizing = .{ .width = cl.sizingFixed(20), .height = cl.sizingFixed(20) } },
                .floating = .{ .attachTo = cl.c.CLAY_ATTACH_TO_ROOT, .offset = .{ .x = 15, .y = 15 }, .zIndex = 5 },
            });
            sem.annotate(overlay, .{ .id = "overlay", .role = .dialog, .modal = self.modal, .actions = .{ .click = true } });
            cl.closeElement();
            cl.closeElement();
        }
    };

    var app: App = .{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 640, .height = 480, .dpr = 2 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
    });
    defer drv.deinit();
    drv.stepOne();
    try std.testing.expectEqual(@as(usize, 1), app.describe_count);
    try std.testing.expectEqual(@as(usize, 0), app.prepare_count);
    try std.testing.expectEqual(viewport_mod.LogicalRect{ .x = 10, .y = 10, .w = 150, .h = 90 }, app.context.logical);
    try std.testing.expectEqual(viewport_mod.PixelRect{ .x = 20, .y = 280, .w = 300, .h = 180 }, app.context.physical);
    try std.testing.expectEqual(viewport_mod.PixelRect{ .x = 20, .y = 340, .w = 140, .h = 120 }, app.context.clip.?);
    try std.testing.expectEqual(@as(i32, 640), app.context.fb_width);
    try std.testing.expectEqual(@as(i32, 480), app.context.fb_height);
    try std.testing.expectEqual(@as(f32, 2), app.context.dpr);
    try std.testing.expectEqual(@as(u32, 0), app.context.main_fbo);
    try std.testing.expectEqual(@as(u32, 0), app.context.gl_generation);
    try std.testing.expect(app.context.headless and !app.context.program_cache.enabled);
    try std.testing.expectEqual(@as(u64, 0), app.context.frame_index);
    try std.testing.expectEqual(@as(f64, 0), app.context.time_secs);
    try std.testing.expectEqual(drv.session.clock.dtSecs(), app.context.dt_secs);
    const projected = drv.find("projected").?;
    try std.testing.expect(!projected.occluded);
    try std.testing.expectEqual(semantics_mod.Bounds{ .x = 10, .y = 10, .w = 70, .h = 60 }, projected.visible_bounds);
    try std.testing.expectEqualStrings("overlay", drv.hitTest(20, 20).?.id);
    try std.testing.expectEqualStrings("projected", drv.hitTest(60, 60).?.id);
    try std.testing.expect(drv.hitTest(100, 50) == null);

    app.modal = true;
    drv.renderCurrent();
    try std.testing.expectEqual(@as(usize, 2), app.describe_count);
    try std.testing.expectEqual(@as(usize, 0), app.prepare_count);
    try std.testing.expectEqual(@as(u64, 1), app.context.frame_index);
    try std.testing.expectEqual(drv.session.timeSecs(), app.context.time_secs);
    try std.testing.expect(drv.find("projected").?.occluded);
    try std.testing.expect(drv.hitTest(60, 60) == null);
    try std.testing.expectEqualStrings("overlay", drv.hitTest(20, 20).?.id);
}

test "CPU scissor stack balances over-budget clips and defaults to both axes" {
    var clips: ScissorStack = .{};
    const bb: clay_mod.c.Clay_BoundingBox = .{ .x = 5, .y = 10, .width = 50, .height = 60 };
    for (0..64) |_| clips.push(bb, .{}, 320, 240);
    clips.push(.{ .x = 30, .y = 30, .width = 10, .height = 10 }, .{}, 320, 240);
    try std.testing.expectEqual([4]f32{ 5, 10, 55, 70 }, clips.current().?);
    clips.pop();
    try std.testing.expectEqual(@as(usize, 64), clips.depth);
    for (0..63) |_| clips.pop();
    try std.testing.expectEqual([4]f32{ 5, 10, 55, 70 }, clips.current().?);
    clips.pop();
    try std.testing.expect(clips.current() == null);
}
