//! Single-node tear v4 host. Only the clock source and PNG sink are synthetic.
const std = @import("std");
const kiln = @import("kiln");
const clay = kiln.layout.clay;
const sem = kiln.layout.semantics;
const session = kiln.headless.session;
const CpuDriver = kiln.headless.cpu_driver.CpuDriver;
const json = std.json;
const allocator = std.heap.c_allocator;

const App = struct {
    driver: CpuDriver = undefined,
    clicks: usize = 0,
    gain: f32 = 50,
    dragging: bool = false,
    focused: bool = false,
    title: std.ArrayList(u8) = .empty,
    revealed: bool = false,
    modal: bool = false,
    live_secs: f64 = 0,
    batch_begins: usize = 0,
    batch_ends: usize = 0,
    last_ok: ?bool = null,
    last_failed_step: ?usize = null,
    captured: ?session.ViewportInfo = null,

    fn open(self: *App) !void {
        self.* = .{};
        self.driver = try CpuDriver.init(allocator, .{ .width = 640, .height = 480 }, null, .{
            .ctx = self,
            .layout = layout,
            .update = update,
            .on_event = event,
            .on_action = action,
            .scroll_into_view = reveal,
            .on_batch_begin = begin,
            .on_batch_end = end,
            .now_secs = now,
        });
        self.driver.setPolicyGate(allow, null);
        self.driver.stepOne();
    }

    fn close(self: *App) void {
        self.driver.deinit();
        self.title.deinit(allocator);
    }

    fn app(raw: *anyopaque) *App {
        return @ptrCast(@alignCast(raw));
    }

    fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
        return false;
    }

    fn control(tree: *sem.SemanticTree, annotation: sem.Annotation) void {
        const id = clay.id(annotation.id);
        clay.openElement(.{ .id = id, .layout = .{ .sizing = .{ .width = clay.sizingFixed(200), .height = clay.sizingFixed(32) } } });
        tree.annotate(id, annotation);
        clay.closeElement();
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, tree: *sem.SemanticTree) void {
        const self = app(raw);
        clay.openElement(.{
            .id = clay.id("root"),
            .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() }, .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM },
        });
        defer clay.closeElement();
        control(tree, .{ .id = "save", .role = .button, .value = l.fmt("{d}", .{self.clicks}), .actions = .{ .click = true } });
        control(tree, .{ .id = "gain", .role = .slider, .value = l.fmt("{d:.1}", .{self.gain}), .actions = .{ .adjust = true, .drag = true } });
        control(tree, .{ .id = "title", .role = .input, .value = self.title.items, .focused = self.focused, .actions = .{ .focus = true, .text = true } });
        control(tree, .{ .id = "danger.wipe", .role = .button, .actions = .{ .click = true } });
        control(tree, .{ .id = "api.token", .role = .input, .privacy = .secret, .value = "s3cr3t-value" });

        // Scrolling changes the hidden field's visibility too, exercising diff filtering.
        clay.openElement(.{
            .id = clay.id("rows"),
            .layout = .{ .sizing = .{ .width = clay.sizingFixed(200), .height = clay.sizingFixed(32) }, .layoutDirection = clay.c.CLAY_TOP_TO_BOTTOM },
            .clip = .{ .vertical = true, .childOffset = .{ .y = if (self.revealed) -32 else 0 } },
        });
        control(tree, .{ .id = "internal.flag", .role = .input, .privacy = .hidden, .value = "hidden-secret" });
        control(tree, .{ .id = "row.hidden_below", .role = .list_item, .actions = .{ .click = true } });
        clay.closeElement();

        if (self.modal) {
            const id = clay.id("confirm.dialog");
            clay.openElement(.{
                .id = id,
                .layout = .{ .sizing = .{ .width = clay.sizingFixed(240), .height = clay.sizingFixed(220) } },
                .floating = .{ .zIndex = 10, .attachTo = clay.c.CLAY_ATTACH_TO_ROOT },
            });
            tree.annotate(id, .{ .id = "confirm.dialog", .role = .dialog, .modal = true });
            clay.closeElement();
        }
    }

    fn event(raw: *anyopaque, ev: kiln.host.types.Event) void {
        const self = app(raw);
        switch (ev) {
            .pointer_down => |p| {
                const node = self.driver.hitTest(p.x, p.y) orelse return;
                if (std.mem.eql(u8, node.id, "save")) self.clicks += 1;
                self.dragging = std.mem.eql(u8, node.id, "gain");
            },
            .pointer_move => |p| if (self.dragging) {
                const box = self.driver.find("gain").?.bounds;
                self.gain = std.math.clamp(100 * (p.x - box.x) / box.w, 0, 100);
            },
            .pointer_up => self.dragging = false,
            else => {},
        }
    }

    fn action(raw: *anyopaque, input: session.SemanticAction) session.ActionResult {
        const self = app(raw);
        if (std.mem.eql(u8, input.target, "gain") and std.mem.eql(u8, input.action, "adjust")) {
            self.gain = std.math.clamp(self.gain + (input.delta orelse return .{ .err = "missing_delta" }), 0, 100);
        } else if (std.mem.eql(u8, input.target, "title")) {
            if (std.mem.eql(u8, input.action, "text")) {
                self.title.appendSlice(allocator, input.value orelse return .{ .err = "missing_text" }) catch return .{ .err = "oom" };
            } else if (!std.mem.eql(u8, input.action, "focus")) return .{ .err = "unhandled" };
            self.focused = true;
        } else return .{ .err = "unhandled" };
        return .ok;
    }

    fn reveal(raw: *anyopaque, node: *const sem.ResolvedNode) bool {
        if (!std.mem.eql(u8, node.id, "row.hidden_below")) return false;
        app(raw).revealed = true;
        return true;
    }

    fn allow(_: ?*anyopaque, input: session.PolicyAction) bool {
        return !std.mem.eql(u8, input.target_id, "danger.wipe");
    }

    fn begin(raw: *anyopaque, _: session.BatchBegin) void {
        app(raw).batch_begins += 1;
    }

    fn end(raw: *anyopaque, batch: session.BatchEnd) void {
        const self = app(raw);
        self.batch_ends += 1;
        self.last_ok = batch.ok;
        self.last_failed_step = batch.failed_step;
    }

    fn now(raw: *anyopaque) f64 {
        return app(raw).live_secs;
    }

    fn viewport(raw: *anyopaque) session.ViewportInfo {
        const d = &app(raw).driver;
        return .{ .width = d.width, .height = d.height, .dpr = d.dpr };
    }

    fn resize(raw: *anyopaque, w: i32, h: i32, dpr: f32) !void {
        try app(raw).driver.resize(w, h, dpr);
    }

    fn render(_: *anyopaque, _: clay.c.Clay_RenderCommandArray, _: *sem.SemanticTree) void {}

    fn capture(raw: *anyopaque, _: []const u8, _: *const sem.SemanticTree) !void {
        app(raw).captured = viewport(raw);
    }

    fn act(self: *App, arena: std.mem.Allocator, command: json.Value) ![]const u8 {
        if (command != .object) return error.InvalidCommand;
        const name = command.object.get("op") orelse return error.InvalidCommand;
        if (name != .string) return error.InvalidCommand;
        const op = name.string;
        if (std.mem.eql(u8, op, "sync_clock")) {
            self.live_secs += 0.25;
            self.driver.session.syncClock(self.live_secs);
            return json.Stringify.valueAlloc(arena, .{ .ok = true, .live_secs = self.live_secs }, .{});
        }
        if (std.mem.eql(u8, op, "toggle_modal")) {
            self.modal = !self.modal;
            self.driver.renderCurrent();
            return "{\"ok\":true}";
        }
        const line = try json.Stringify.valueAlloc(arena, command, .{});
        if (!std.mem.eql(u8, op, "export_frame")) return self.driver.commandAlloc(arena, line);

        // CpuDriver's normal backend has no capture hook. Run the same session with a CPU sink.
        self.captured = null;
        var out: std.Io.Writer.Allocating = .init(arena);
        try self.driver.session.handleCommandJson(.{
            .ctx = self,
            .viewport_info = viewport,
            .resize = resize,
            .render_frame = render,
            .capture_png = capture,
        }, line, &out.writer);
        var reply = try json.parseFromSliceLeaky(json.Value, arena, out.written(), .{});
        // Wall-clock telemetry varies between replays.
        if (reply.object.get("render_ms")) |ms| {
            if (ms == .float or ms == .integer) _ = reply.object.orderedRemove("render_ms");
        }
        return json.Stringify.valueAlloc(arena, reply, .{});
    }

    fn observe(self: *App, arena: std.mem.Allocator) ![]const u8 {
        const d = &self.driver;
        return json.Stringify.valueAlloc(arena, .{
            .frame = d.session.clock.frame_index,
            .time_secs = d.session.timeSecs(),
            .viewport = .{ .w = d.width, .h = d.height, .dpr = d.dpr },
            .captured = self.captured,
            .modal = self.modal,
            .clicks = self.clicks,
            .gain = self.gain,
            .title = self.title.items,
            .row_visible = d.find("row.hidden_below").?.visible,
            .batch_begins = self.batch_begins,
            .batch_ends = self.batch_ends,
            .last_ok = self.last_ok,
            .last_failed_step = self.last_failed_step,
            .present_ordinal = d.session.present_ordinal,
            .session_cursor = d.session.clock.frame_index,
        }, .{});
    }
};

const Host = struct {
    instance: ?App = null,

    const Request = struct {
        v: u8,
        id: u64,
        op: enum { describe, open, act, settle, observe, close },
        action: json.Value = .null,
    };

    fn close(self: *Host) void {
        if (self.instance) |*a| a.close();
        self.instance = null;
    }

    fn dispatch(self: *Host, arena: std.mem.Allocator, req: Request) !?[]const u8 {
        if (req.v != 4) return error.UnsupportedVersion;
        switch (req.op) {
            .describe => return "{\"tests\":[]}",
            .open => {
                self.close();
                self.instance = .{};
                errdefer self.instance = null;
                try self.instance.?.open();
            },
            .act => if (self.instance) |*a| return try a.act(arena, req.action) else return error.NotOpen,
            // tear v4 calls the read-only observe hook with a "settle" request.
            .settle, .observe => if (self.instance) |*a| return try a.observe(arena) else return error.NotOpen,
            .close => self.close(),
        }
        return null;
    }

    fn handle(self: *Host, line: []const u8, writer: *std.Io.Writer) !void {
        var scratch = std.heap.ArenaAllocator.init(allocator);
        defer scratch.deinit();
        const arena = scratch.allocator();
        const req = try json.parseFromSliceLeaky(Request, arena, line, .{ .ignore_unknown_fields = true });
        const result = self.dispatch(arena, req);
        try writer.print("{{\"v\":4,\"id\":{d}", .{req.id});
        if (result) |value| {
            try writer.writeAll(",\"ok\":true");
            if (value) |r| try writer.print(",\"result\":{s}", .{std.mem.trim(u8, r, "\r\n")});
        } else |err| {
            const kind = if (err == error.NotOpen) "not-open" else "defect";
            try writer.print(",\"ok\":false,\"error\":{{\"kind\":\"{s}\",\"message\":\"{s}\"}}", .{ kind, @errorName(err) });
        }
        try writer.writeAll(",\"timers\":");
        try writer.writeAll(if (self.instance != null) "{\"kiln\":null}" else "{}");
        try writer.writeAll(
            \\,"idle":true,"nextTimerNs":null,"out":[],"events":[],"done":[],"nodes":[],"decisions":{"platform":{"decisions":[],"forced":0},"runtime":{"decisions":[],"forced":0}}}
            \\
        );
    }
};

pub fn main() !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var in_buf: [4096]u8 = undefined;
    var out_buf: [4096]u8 = undefined;
    var input = std.Io.File.stdin().readerStreaming(io, &in_buf);
    var output = std.Io.File.stdout().writerStreaming(io, &out_buf);
    var host = Host{};
    defer host.close();
    try kiln.headless.driver.processNdjsonStream(allocator, &input.interface, &output.interface, &host, Host.handle);
}
