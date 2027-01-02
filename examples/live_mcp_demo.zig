//! Live SDL3 + kiln-agent starter: interactive window with a per-user Unix socket,
//! plus `--mcp` stdio mode that attaches to the already-running window.
const std = @import("std");
const kiln = @import("kiln");
const agent = @import("kiln-agent");
const clay = kiln.layout.clay;
const semantics = kiln.layout.semantics;

const DEMO_ATLAS = @embedFile("demo_atlas");

const DemoApp = struct {
    clicks: u32 = 0,

    fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
        return false;
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const btn = clay.id("demo.inc");
        clay.openElement(.{
            .id = clay.id("root"),
            .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() }, .padding = clay.paddingAll(24) },
            .backgroundColor = clay.rgba(16, 17, 20, 255),
        });
        clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(160), .height = clay.sizingFixed(40) } } });
        clay.text("Increment", .{ .fontId = 0, .fontSize = 16, .textColor = clay.rgba(255, 255, 255, 255) });
        sem.annotate(btn, .{
            .id = "demo.inc",
            .role = .button,
            .label = "Increment",
            .value = l.fmt("{d}", .{self.clicks}),
            .actions = .{ .click = true },
        });
        clay.closeElement();
        clay.closeElement();
    }

    fn onEvent(raw: *anyopaque, ev: kiln.host.types.Event) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        if (ev == .pointer_down) self.clicks += 1;
    }
};

fn captureDirPathAlloc(allocator: std.mem.Allocator) ![]u8 {
    if (std.c.getenv("XDG_RUNTIME_DIR")) |raw| {
        const base = std.mem.span(raw);
        if (base.len > 0 and base[0] == '/') return std.fmt.allocPrint(allocator, "{s}/kiln-live-mcp-captures", .{base});
    }
    return std.fmt.allocPrint(allocator, "/tmp/kiln-live-mcp-captures-{d}", .{std.c.getuid()});
}

fn runMcp(allocator: std.mem.Allocator) !void {
    const path = try agent.socket.discoverSocket(allocator, "live-mcp", null);
    defer allocator.free(path);
    const capture_dir = try captureDirPathAlloc(allocator);
    defer allocator.free(capture_dir);
    var server = agent.mcp.McpServer.init(allocator, .{
        .transport = .{ .unix_socket = .{ .socket_path = path } },
        .capture_dir = capture_dir,
        .capabilities = .{ .explain = false, .verify_paint = true },
        .instructions = "Attach to the live Kiln window with kiln_snapshot, kiln_query, kiln_act, kiln_wait, kiln_assert, and kiln_verify_paint.",
    });
    try server.runStdio();
}

fn runWindow(allocator: std.mem.Allocator, io: std.Io) !void {
    var win = try kiln.host.sdl3.DesktopWindow.init(.{ .title = "Kiln Live MCP", .width = 640, .height = 360 });
    defer win.deinit();
    const renderer = try kiln.gfx.renderer.Renderer.init(allocator, .{
        .fb_width = win.fb_w,
        .fb_height = win.fb_h,
        .logical_width = win.logical_w,
        .logical_height = win.logical_h,
    }, DEMO_ATLAS);
    defer renderer.deinit();
    const layout = try clay.LayoutContext.init(allocator, .{ .width = win.logical_w, .height = win.logical_h }, kiln.text.atlas.TextAtlas.measureCallback, renderer.text_atlas);
    defer layout.deinit();

    var app = DemoApp{};
    var session = kiln.headless.session.AgentSession.init(allocator, layout, kiln.headless.clock.VirtualClock.init(60, 1, 0), .{
        .ctx = &app,
        .update = DemoApp.update,
        .layout = DemoApp.layout,
        .on_event = DemoApp.onEvent,
    });
    defer session.deinit();

    var host = try agent.live_host.LiveHost.init(allocator, .{
        .server = .{ .app_name = "live-mcp" },
        .wake = kiln.host.sdl3.pushWakeEvent,
    });
    defer host.deinit();

    var capture = agent.live_host.LiveCaptureFbo(kiln.gfx.gl.c){};
    defer capture.deinit();

    const Backend = struct {
        renderer: *kiln.gfx.renderer.Renderer,
        layout: *clay.LayoutContext,
        capture: *agent.live_host.LiveCaptureFbo(kiln.gfx.gl.c),
        win: *kiln.host.sdl3.DesktopWindow,
        allocator: std.mem.Allocator,
        output_dir: std.Io.Dir,
        fb_w: i32,
        fb_h: i32,
        dpr: f32,

        fn applySize(self: *@This(), width: i32, height: i32, dpr: f32) !void {
            const logical_w = @as(f32, @floatFromInt(width)) / dpr;
            const logical_h = @as(f32, @floatFromInt(height)) / dpr;
            try self.capture.ensureSize(width, height);
            self.fb_w = width;
            self.fb_h = height;
            self.dpr = dpr;
            self.layout.setDimensions(logical_w, logical_h);
            self.renderer.resize(width, height, logical_w, logical_h);
        }
        fn render(raw: *anyopaque, cmds: clay.c.Clay_RenderCommandArray, sem: *semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.capture.ensureSize(self.fb_w, self.fb_h) catch return;
            self.renderer.setMainFbo(self.capture.fbo);
            self.capture.bind();
            self.renderer.render(cmds, .{
                .logical_w = @as(f32, @floatFromInt(self.fb_w)) / self.dpr,
                .logical_h = @as(f32, @floatFromInt(self.fb_h)) / self.dpr,
                .fb_w = self.fb_w,
                .fb_h = self.fb_h,
                .dpr = self.dpr,
                .semantics = sem,
            });
            if (self.renderer.frameTruncated()) sem.truncated = true;
            self.capture.blitToDefault(self.win.fb_w, self.win.fb_h);
        }
        fn vp(raw: *anyopaque) kiln.headless.session.ViewportInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .width = self.fb_w, .height = self.fb_h, .dpr = self.dpr };
        }
        fn resize(raw: *anyopaque, width: i32, height: i32, dpr: f32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try self.applySize(width, height, dpr);
        }
        fn capturePng(raw: *anyopaque, rel_path: []const u8, sem: *const semantics.SemanticTree) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try self.capture.captureMaskedPngWithRenderer(self.allocator, self.renderer, rel_path, self.output_dir, sem, self.dpr, .{ 0, 0, 0, 1 });
        }
        fn verifyPaint(raw: *anyopaque, sem: *const semantics.SemanticTree, params: kiln.headless.session.VerifyPaintParams, writer: *std.Io.Writer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            try self.capture.verifyPaintWithOptions(self.allocator, self.renderer, sem, self.dpr, .{ 0, 0, 0, 1 }, params, writer);
        }
        fn hooks(self: *@This()) kiln.headless.session.BackendHooks {
            return .{
                .ctx = self,
                .render_frame = render,
                .viewport_info = vp,
                .resize = resize,
                .capture_png = capturePng,
                .verify_paint_with_options = verifyPaint,
            };
        }
    };

    const capture_dir_path = try captureDirPathAlloc(allocator);
    defer allocator.free(capture_dir_path);
    std.Io.Dir.cwd().createDir(io, capture_dir_path, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
    var output_dir = try std.Io.Dir.cwd().openDir(io, capture_dir_path, .{ .follow_symlinks = false });
    defer output_dir.close(io);
    var backend = Backend{
        .renderer = renderer,
        .layout = layout,
        .capture = &capture,
        .win = &win,
        .allocator = allocator,
        .output_dir = output_dir,
        .fb_w = win.fb_w,
        .fb_h = win.fb_h,
        .dpr = win.dpr,
    };
    var running = true;
    var last_ts = std.Io.Clock.awake.now(io);
    var elapsed: f64 = 0;
    while (running) {
        host.armWake();
        if (win.nextEvent(16)) |first| {
            var ev: ?kiln.host.types.Event = first;
            while (ev) |cur| : (ev = win.pollEvent()) {
                switch (cur) {
                    .quit => running = false,
                    .resize => |r| if (backend.applySize(r.fb_w, r.fb_h, r.dpr)) |_| {
                        session.observed = false;
                    } else |_| {},
                    else => session.injectEvent(.{ .renderer = renderer }, cur),
                }
            }
        }
        const now = std.Io.Clock.awake.now(io);
        elapsed += @as(f64, @floatFromInt(@max(0, last_ts.durationTo(now).toNanoseconds()))) / 1_000_000_000.0;
        last_ts = now;
        agent.live_host.LiveHost.syncClock(&session, elapsed);
        _ = host.pollDrain(&session, backend.hooks());
        session.stepOne(backend.hooks());
        _ = agent.live_host.LiveHost.effectiveTimeSecs(&session, elapsed);
        win.swapBuffers();
    }
}

pub fn main(init: std.process.Init.Minimal) !void {
    const args = try init.args.toSlice(std.heap.page_allocator);
    defer std.heap.page_allocator.free(args);
    const allocator = std.heap.c_allocator;
    if (args.len > 1 and std.mem.eql(u8, args[1], "--mcp")) return runMcp(allocator);
    const io = std.Io.Threaded.global_single_threaded.io();
    try runWindow(allocator, io);
}
