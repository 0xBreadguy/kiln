//! Drop-in live desktop host kit: Unix-socket server, wake-before-sleep, drain pending
//! writes, monotonic clock sync, optional offscreen capture FBO, and macOS App Nap opt-out.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const socket_mod = @import("socket.zig");

pub const DEFAULT_LIVE_TICK_BUDGET: u32 = 120;
pub const DEFAULT_POLL_DRAIN_ROUNDS: usize = 16;

pub const LiveHost = struct {
    server: socket_mod.LiveSocketServer,
    waker: socket_mod.Waker,
    nap: AppNapGuard,

    pub const Config = struct {
        server: socket_mod.ServerConfig = .{},
        wake: *const fn () void,
        disable_app_nap: bool = true,
        /// Options passed to `AppNapGuard.beginWithOptions` when `disable_app_nap` is true.
        app_nap_options: AppNapGuard.Options = .{},
    };

    pub fn init(allocator: std.mem.Allocator, cfg: Config) !LiveHost {
        var server_cfg = cfg.server;
        if (server_cfg.max_ticks_per_command == 0) server_cfg.max_ticks_per_command = DEFAULT_LIVE_TICK_BUDGET;
        var server = try socket_mod.LiveSocketServer.init(allocator, server_cfg);
        errdefer server.deinit();
        var waker: socket_mod.Waker = undefined;
        try waker.start(cfg.wake);
        errdefer waker.deinit();
        return .{
            .server = server,
            .waker = waker,
            .nap = if (cfg.disable_app_nap) AppNapGuard.beginWithOptions(cfg.app_nap_options) else .{},
        };
    }

    pub fn deinit(self: *LiveHost) void {
        self.nap.deinit();
        self.waker.deinit();
        self.server.deinit();
    }

    pub fn armWake(self: *LiveHost) void {
        self.waker.arm(&self.server);
    }

    pub fn pollDrain(self: *LiveHost, session: *kiln.headless.session.AgentSession, backend: kiln.headless.session.BackendHooks) usize {
        return self.server.pollDrain(session, backend, DEFAULT_POLL_DRAIN_ROUNDS);
    }

    /// Applies the host's configured `max_ticks_per_command` budget to `session`.
    /// Call before `pollDrainWithHandler` when a custom domain router delegates to `AgentSession`.
    pub fn applyTickBudget(self: *const LiveHost, session: *kiln.headless.session.AgentSession) void {
        self.server.applyTickBudget(session);
    }

    /// Non-blocking pump for custom domain NDJSON routers, draining outbound responses over up to
    /// `DEFAULT_POLL_DRAIN_ROUNDS` rounds just like `pollDrain`.
    pub fn pollDrainWithHandler(
        self: *LiveHost,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
    ) usize {
        return self.server.pollDrainWithHandler(ctx, handle, DEFAULT_POLL_DRAIN_ROUNDS);
    }

    pub fn syncClock(session: *kiln.headless.session.AgentSession, elapsed_secs: f64) void {
        session.syncClock(elapsed_secs);
    }

    pub fn effectiveTimeSecs(session: *const kiln.headless.session.AgentSession, elapsed_secs: f64) f64 {
        return @max(elapsed_secs, session.timeSecs());
    }
};

/// Applies group-aware privacy masking (`.secret` hatch, `.hidden` clear-color fill) to a top-down
/// RGBA8 capture buffer in memory. Falls back to layout-space `maskPrivatePixels` when `renderer` is
/// `null` or `sem.truncated` is true, and fails closed across the entire framebuffer if mask
/// collection returns an error.
pub fn maskCapturePixels(allocator: std.mem.Allocator, renderer: ?*const kiln.gfx.renderer.Renderer, rgba: []u8, width: i32, height: i32, dpr: f32, sem: *const kiln.layout.semantics.SemanticTree, clear_color: [4]f32) void {
    if (sem.truncated or renderer == null) {
        kiln.headless.session.maskPrivatePixels(rgba, width, height, dpr, sem, clear_color);
        return;
    }
    const r = renderer.?;
    const sx = if (r.logical_w > 0.0) @as(f32, @floatFromInt(width)) / r.logical_w else dpr;
    const sy = if (r.logical_h > 0.0) @as(f32, @floatFromInt(height)) / r.logical_h else dpr;
    const masks = r.collectPrivateMaskRects(allocator, sem) catch {
        kiln.headless.session.maskBoundsPixelsXY(rgba, width, height, 1.0, 1.0, .{
            .x = 0,
            .y = 0,
            .w = @floatFromInt(width),
            .h = @floatFromInt(height),
        }, .secret, clear_color);
        return;
    };
    defer allocator.free(masks);
    for (masks) |m| kiln.headless.session.maskBoundsPixelsXY(rgba, width, height, sx, sy, m.bounds, m.privacy, clear_color);
}

fn createCaptureColorTex(comptime gl_api: type, fb_w: i32, fb_h: i32) gl_api.GLuint {
    if (@hasDecl(gl_api, "glPixelStorei")) {
        gl_api.glBindBuffer(gl_api.GL_PIXEL_UNPACK_BUFFER, 0);
        gl_api.glPixelStorei(gl_api.GL_UNPACK_ALIGNMENT, 4);
        gl_api.glPixelStorei(gl_api.GL_UNPACK_ROW_LENGTH, 0);
        gl_api.glPixelStorei(gl_api.GL_UNPACK_SKIP_PIXELS, 0);
        gl_api.glPixelStorei(gl_api.GL_UNPACK_SKIP_ROWS, 0);
    }
    var tex: gl_api.GLuint = 0;
    gl_api.glGenTextures(1, &tex);
    gl_api.glBindTexture(gl_api.GL_TEXTURE_2D, tex);
    gl_api.glTexParameteri(gl_api.GL_TEXTURE_2D, gl_api.GL_TEXTURE_MIN_FILTER, gl_api.GL_NEAREST);
    gl_api.glTexParameteri(gl_api.GL_TEXTURE_2D, gl_api.GL_TEXTURE_MAG_FILTER, gl_api.GL_NEAREST);
    gl_api.glTexParameteri(gl_api.GL_TEXTURE_2D, gl_api.GL_TEXTURE_WRAP_S, gl_api.GL_CLAMP_TO_EDGE);
    gl_api.glTexParameteri(gl_api.GL_TEXTURE_2D, gl_api.GL_TEXTURE_WRAP_T, gl_api.GL_CLAMP_TO_EDGE);
    gl_api.glTexImage2D(gl_api.GL_TEXTURE_2D, 0, gl_api.GL_RGBA8, fb_w, fb_h, 0, gl_api.GL_RGBA, gl_api.GL_UNSIGNED_BYTE, null);
    return tex;
}

fn captureFboToPng(
    allocator: std.mem.Allocator,
    fbo: anytype,
    width: i32,
    height: i32,
    renderer: ?*const kiln.gfx.renderer.Renderer,
    rel_path: []const u8,
    output_dir: std.Io.Dir,
    sem: *const kiln.layout.semantics.SemanticTree,
    dpr: f32,
    clear_color: [4]f32,
) !void {
    try kiln.headless.png.validateSafeRelativePath(rel_path);
    const rgba = try kiln.headless.png.readFramebufferRgba(allocator, fbo, width, height);
    defer allocator.free(rgba);
    maskCapturePixels(allocator, renderer, rgba, width, height, dpr, sem, clear_color);
    const png_bytes = try kiln.headless.png.encodePng(allocator, width, height, rgba);
    defer allocator.free(png_bytes);
    try kiln.headless.png.writeBytesAtomicInDir(output_dir, rel_path, png_bytes);
}

fn verifyCaptureFbo(
    allocator: std.mem.Allocator,
    fbo: anytype,
    width: i32,
    height: i32,
    renderer: *kiln.gfx.renderer.Renderer,
    sem: *const kiln.layout.semantics.SemanticTree,
    dpr: f32,
    clear_color: [4]f32,
    params: kiln.headless.session.VerifyPaintParams,
    writer: *std.Io.Writer,
) !void {
    if (fbo == 0 or width <= 0 or height <= 0) return error.InvalidDimensions;
    const rgba = try kiln.headless.png.readFramebufferRgba(allocator, fbo, width, height);
    defer allocator.free(rgba);
    maskCapturePixels(allocator, renderer, rgba, width, height, dpr, sem, clear_color);
    var rep = try renderer.verifyPaintContracts(allocator, sem, .{
        .min_contrast = params.min_contrast orelse 3.0,
        .min_body_contrast = params.min_body_contrast,
        .max_clipped = params.max_clipped orelse 0.1,
        .framebuffer = .{
            .rgba = rgba,
            .width = width,
            .height = height,
            .clear_color = clear_color,
        },
    });
    defer rep.deinit(allocator);
    try rep.writeJson(writer);
}

/// Offscreen RGBA8 capture target. Instantiate only in a GL binary; CPU tests never call these methods.
pub fn LiveCaptureFbo(comptime gl_api: type) type {
    return struct {
        const Self = @This();
        fbo: gl_api.GLuint = 0,
        color: gl_api.GLuint = 0,
        width: i32 = 0,
        height: i32 = 0,

        pub fn deinit(self: *Self) void {
            if (self.color != 0) gl_api.glDeleteTextures(1, &self.color);
            if (self.fbo != 0) gl_api.glDeleteFramebuffers(1, &self.fbo);
            self.* = .{};
        }

        pub fn ensureSize(self: *Self, fb_w: i32, fb_h: i32) !void {
            if (fb_w <= 0 or fb_h <= 0) return error.InvalidDimensions;
            if (self.fbo != 0 and self.width == fb_w and self.height == fb_h) return;
            var new_color = createCaptureColorTex(gl_api, fb_w, fb_h);
            var new_fbo: gl_api.GLuint = 0;
            gl_api.glGenFramebuffers(1, &new_fbo);
            gl_api.glBindFramebuffer(gl_api.GL_FRAMEBUFFER, new_fbo);
            gl_api.glFramebufferTexture2D(gl_api.GL_FRAMEBUFFER, gl_api.GL_COLOR_ATTACHMENT0, gl_api.GL_TEXTURE_2D, new_color, 0);
            if (gl_api.glCheckFramebufferStatus(gl_api.GL_FRAMEBUFFER) != gl_api.GL_FRAMEBUFFER_COMPLETE) {
                gl_api.glBindFramebuffer(gl_api.GL_FRAMEBUFFER, self.fbo);
                gl_api.glDeleteFramebuffers(1, &new_fbo);
                gl_api.glDeleteTextures(1, &new_color);
                return error.IncompleteFramebuffer;
            }
            self.deinit();
            self.fbo = new_fbo;
            self.color = new_color;
            self.width = fb_w;
            self.height = fb_h;
        }

        pub fn bind(self: *const Self) void {
            gl_api.glBindFramebuffer(gl_api.GL_FRAMEBUFFER, self.fbo);
            gl_api.glViewport(0, 0, self.width, self.height);
        }

        pub fn blitToDefault(self: *const Self, dst_w: i32, dst_h: i32) void {
            if (self.fbo == 0 or self.width <= 0 or self.height <= 0 or dst_w <= 0 or dst_h <= 0) return;
            gl_api.glBindFramebuffer(gl_api.GL_READ_FRAMEBUFFER, self.fbo);
            gl_api.glBindFramebuffer(gl_api.GL_DRAW_FRAMEBUFFER, 0);
            gl_api.glBlitFramebuffer(0, 0, self.width, self.height, 0, 0, dst_w, dst_h, gl_api.GL_COLOR_BUFFER_BIT, gl_api.GL_NEAREST);
            gl_api.glBindFramebuffer(gl_api.GL_FRAMEBUFFER, 0);
        }

        /// Layout-space convenience wrapper around `captureMaskedPngWithRenderer`. Callers that
        /// animate private content via `Renderer.patchGroupTransform` must use
        /// `captureMaskedPngWithRenderer` so moved private pixels are redacted.
        pub fn captureMaskedPng(self: *const Self, allocator: std.mem.Allocator, rel_path: []const u8, output_dir: std.Io.Dir, sem: *const kiln.layout.semantics.SemanticTree, dpr: f32, clear_color: [4]f32) !void {
            try self.captureMaskedPngWithRenderer(allocator, null, rel_path, output_dir, sem, dpr, clear_color);
        }

        pub fn captureMaskedPngWithRenderer(self: *const Self, allocator: std.mem.Allocator, renderer: ?*const kiln.gfx.renderer.Renderer, rel_path: []const u8, output_dir: std.Io.Dir, sem: *const kiln.layout.semantics.SemanticTree, dpr: f32, clear_color: [4]f32) !void {
            try captureFboToPng(allocator, self.fbo, self.width, self.height, renderer, rel_path, output_dir, sem, dpr, clear_color);
        }

        /// Reads this FBO into top-down RGBA8, applies group-aware privacy masking (`maskCapturePixels`),
        /// evaluates `renderer.verifyPaintContracts()` with `params` overrides, and writes the JSON
        /// report to `writer` — matching `HeadlessDriver.verifyPaintWithOptionsCb`.
        pub fn verifyPaintWithOptions(self: *const Self, allocator: std.mem.Allocator, renderer: *kiln.gfx.renderer.Renderer, sem: *const kiln.layout.semantics.SemanticTree, dpr: f32, clear_color: [4]f32, params: kiln.headless.session.VerifyPaintParams, writer: *std.Io.Writer) !void {
            try verifyCaptureFbo(allocator, self.fbo, self.width, self.height, renderer, sem, dpr, clear_color, params, writer);
        }
    };
}

/// Opt-in macOS App Nap disable. No-op on every other OS.
pub const AppNapGuard = struct {
    activity: ?*anyopaque = null,
    lib: ?*anyopaque = null,

    pub const Options = struct {
        /// Non-empty human-readable reason shown in macOS Activity Monitor / `pmset`.
        /// Passing an empty string returns an inactive guard without calling `NSProcessInfo`.
        reason: [*:0]const u8 = "Kiln live host",
        /// Opt into `NSActivityLatencyCritical` (`0xFF00000000`). Defaults to `false` to avoid
        /// unnecessary power draw while still preventing App Nap throttling.
        latency_critical: bool = false,
    };

    pub fn begin() AppNapGuard {
        return beginWithOptions(.{});
    }

    pub fn beginWithOptions(opts: Options) AppNapGuard {
        if (builtin.os.tag != .macos) return .{};
        return beginMacos(opts);
    }

    /// True when a macOS `NSProcessInfo` activity token is currently held.
    pub fn isActive(self: *const AppNapGuard) bool {
        return self.activity != null;
    }

    pub fn deinit(self: *AppNapGuard) void {
        if (builtin.os.tag != .macos) return;
        endMacos(self);
    }
};

const NSActivitySuddenTerminationDisabled: u64 = 1 << 14;
const NSActivityAutomaticTerminationDisabled: u64 = 1 << 15;
const NSActivityUserInitiatedAllowingIdleSystemSleep: u64 = 0x00EFFFFF;
const NSActivityLatencyCritical: u64 = 0xFF00000000;

fn activityOptionsMask(opts: AppNapGuard.Options) u64 {
    // Clear bits 14 & 15 so holding a live-host guard never vetoes macOS logout/shutdown.
    const base = NSActivityUserInitiatedAllowingIdleSystemSleep &
        ~(NSActivitySuddenTerminationDisabled | NSActivityAutomaticTerminationDisabled);
    return if (opts.latency_critical) base | NSActivityLatencyCritical else base;
}

const MacosDl = struct {
    extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
    extern "c" fn dlsym(handle: ?*anyopaque, name: [*:0]const u8) ?*anyopaque;
    extern "c" fn dlclose(handle: ?*anyopaque) c_int;
};

const MacosObjc = struct {
    get_class: *const fn ([*:0]const u8) callconv(.c) ?*anyopaque,
    sel_reg: *const fn ([*:0]const u8) callconv(.c) ?*anyopaque,
    msg_raw: *anyopaque,
    pool_push: ?*const fn () callconv(.c) ?*anyopaque,
    pool_pop: ?*const fn (?*anyopaque) callconv(.c) void,

    fn load(lib: *anyopaque) ?MacosObjc {
        return .{
            .get_class = @ptrCast(@alignCast(MacosDl.dlsym(lib, "objc_getClass") orelse return null)),
            .sel_reg = @ptrCast(@alignCast(MacosDl.dlsym(lib, "sel_registerName") orelse return null)),
            .msg_raw = MacosDl.dlsym(lib, "objc_msgSend") orelse return null,
            .pool_push = if (MacosDl.dlsym(lib, "objc_autoreleasePoolPush")) |p| @ptrCast(@alignCast(p)) else null,
            .pool_pop = if (MacosDl.dlsym(lib, "objc_autoreleasePoolPop")) |p| @ptrCast(@alignCast(p)) else null,
        };
    }

    fn pushPool(self: MacosObjc) ?*anyopaque {
        return if (self.pool_push) |push| push() else null;
    }

    fn popPool(self: MacosObjc, pool: ?*anyopaque) void {
        if (pool) |p| if (self.pool_pop) |pop| pop(p);
    }

    fn msg0(self: MacosObjc, target: ?*anyopaque, sel: ?*anyopaque) ?*anyopaque {
        const f: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque = @ptrCast(@alignCast(self.msg_raw));
        return f(target, sel);
    }

    fn msgStr(self: MacosObjc, target: ?*anyopaque, sel: ?*anyopaque, s: [*:0]const u8) ?*anyopaque {
        const f: *const fn (?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque = @ptrCast(@alignCast(self.msg_raw));
        return f(target, sel, s);
    }

    fn msgAct(self: MacosObjc, target: ?*anyopaque, sel: ?*anyopaque, opts: u64, reason: ?*anyopaque) ?*anyopaque {
        const f: *const fn (?*anyopaque, ?*anyopaque, u64, ?*anyopaque) callconv(.c) ?*anyopaque = @ptrCast(@alignCast(self.msg_raw));
        return f(target, sel, opts, reason);
    }

    fn msgVoid1(self: MacosObjc, target: ?*anyopaque, sel: ?*anyopaque, arg: ?*anyopaque) void {
        const f: *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) void = @ptrCast(@alignCast(self.msg_raw));
        f(target, sel, arg);
    }

    fn msgVoid0(self: MacosObjc, target: ?*anyopaque, sel: ?*anyopaque) void {
        const f: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) void = @ptrCast(@alignCast(self.msg_raw));
        f(target, sel);
    }
};

fn beginMacos(opts: AppNapGuard.Options) AppNapGuard {
    if (opts.reason[0] == 0) return .{};
    const lib = MacosDl.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", 1) orelse return .{};
    var keep_lib = false;
    defer if (!keep_lib) {
        _ = MacosDl.dlclose(lib);
    };
    const objc = MacosObjc.load(lib) orelse return .{};
    const pool = objc.pushPool();
    defer objc.popPool(pool);
    const cls = objc.get_class("NSProcessInfo") orelse return .{};
    const info = objc.msg0(cls, objc.sel_reg("processInfo")) orelse return .{};
    const nsstring_cls = objc.get_class("NSString") orelse return .{};
    const reason = objc.msgStr(nsstring_cls, objc.sel_reg("stringWithUTF8String:"), opts.reason) orelse return .{};
    const activity = objc.msgAct(info, objc.sel_reg("beginActivityWithOptions:reason:"), activityOptionsMask(opts), reason) orelse return .{};
    _ = objc.msg0(activity, objc.sel_reg("retain"));
    keep_lib = true;
    return .{ .activity = activity, .lib = lib };
}

fn endMacos(self: *AppNapGuard) void {
    const lib = self.lib orelse return;
    const activity = self.activity;
    self.* = .{};
    defer _ = MacosDl.dlclose(lib);
    const act = activity orelse return;
    const objc = MacosObjc.load(lib) orelse return;
    const pool = objc.pushPool();
    defer objc.popPool(pool);
    if (objc.get_class("NSProcessInfo")) |cls| {
        if (objc.msg0(cls, objc.sel_reg("processInfo"))) |info| objc.msgVoid1(info, objc.sel_reg("endActivity:"), act);
    }
    objc.msgVoid0(act, objc.sel_reg("release"));
}

test "AppNapGuard options mask out logout-blocking bits and guard stays balanced" {
    const def_mask = activityOptionsMask(.{});
    try std.testing.expectEqual(@as(u64, 0), def_mask & NSActivitySuddenTerminationDisabled);
    try std.testing.expectEqual(@as(u64, 0), def_mask & NSActivityAutomaticTerminationDisabled);
    try std.testing.expectEqual(@as(u64, 0), def_mask & NSActivityLatencyCritical);
    try std.testing.expect((activityOptionsMask(.{ .latency_critical = true }) & NSActivityLatencyCritical) == NSActivityLatencyCritical);

    var guard = AppNapGuard.beginWithOptions(.{ .reason = "Kiln unit test" });
    defer guard.deinit();
    if (builtin.os.tag == .macos) {
        try std.testing.expect(guard.isActive());
    } else {
        try std.testing.expect(!guard.isActive());
    }
    var empty_guard = AppNapGuard.beginWithOptions(.{ .reason = "" });
    defer empty_guard.deinit();
    try std.testing.expect(!empty_guard.isActive());
    try std.testing.expectEqual(DEFAULT_LIVE_TICK_BUDGET, @as(u32, 120));
}

test "LiveHost pollDrainWithHandler and applyTickBudget serve custom domain routers" {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) return;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_abs = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_abs);

    const Hooks = struct {
        fn wake() void {}
        fn handle(seen: *u32, line: []const u8, w: *std.Io.Writer) anyerror!void {
            seen.* += 1;
            try w.print("{{\"ok\":true,\"echo_len\":{d}}}\n", .{line.len});
        }
    };
    var host = try LiveHost.init(std.testing.allocator, .{
        .server = .{ .app_name = "custom-router", .dir_override = dir_abs, .max_ticks_per_command = 42 },
        .wake = Hooks.wake,
        .disable_app_nap = false,
    });
    defer host.deinit();

    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const NullApp = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay.LayoutContext, _: *semantics.SemanticTree) void {}
        fn measure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.c.Clay_Dimensions {
            return .{ .width = 8, .height = @floatFromInt(sz) };
        }
    };
    const lctx = try clay.LayoutContext.init(std.testing.allocator, .{ .width = 64, .height = 64 }, NullApp.measure, null);
    defer lctx.deinit();
    var dummy: u8 = 0;
    var sess = kiln.headless.session.AgentSession.init(std.testing.allocator, lctx, kiln.headless.clock.VirtualClock.init(60, 1, 1), .{
        .ctx = &dummy,
        .update = NullApp.update,
        .layout = NullApp.layout,
    });
    defer sess.deinit();
    host.applyTickBudget(&sess);
    try std.testing.expectEqual(@as(u32, 42), sess.max_ticks_per_command);

    const Client = struct {
        path: []const u8,
        reply: ?[]u8 = null,
        fn run(self: *@This()) void {
            self.reply = socket_mod.sendLine(std.testing.allocator, self.path, "{\"op\":\"ping\"}", 2000) catch null;
        }
    };
    var client = Client{ .path = host.server.path() };
    const th = try std.Thread.spawn(.{}, Client.run, .{&client});
    var seen: u32 = 0;
    var rounds: usize = 0;
    while (seen == 0 and rounds < 400) : (rounds += 1) {
        _ = host.server.waitForWork(5);
        _ = host.pollDrainWithHandler(&seen, Hooks.handle);
    }
    th.join();
    defer if (client.reply) |r| std.testing.allocator.free(r);
    try std.testing.expectEqual(@as(u32, 1), seen);
    try std.testing.expectEqualStrings("{\"ok\":true,\"echo_len\":13}", client.reply.?);
}

test "LiveCaptureFbo type instantiates without pulling GL into this CPU test binary" {
    const FakeGl = struct {
        pub const GLuint = u32;
    };
    const Fbo = LiveCaptureFbo(FakeGl);
    const fbo = Fbo{};
    try std.testing.expectEqual(@as(u32, 0), fbo.fbo);
    try std.testing.expect(@hasDecl(Fbo, "verifyPaintWithOptions"));

    // maskCapturePixels is exported and masks layout-space private regions without GL.
    var sem = kiln.layout.semantics.SemanticTree.init(std.testing.allocator);
    defer sem.deinit();
    var w = kiln.layout.semantics.SemanticWriter{ .tree = &sem, .clip_bounds = .{ .x = 0, .y = 0, .w = 8, .h = 8 } };
    w.emit(.{ .id = "hid", .role = .text, .privacy = .hidden }, .{ .x = 0, .y = 0, .w = 4, .h = 4 });
    var rgba: [8 * 8 * 4]u8 = @splat(0xEE);
    maskCapturePixels(std.testing.allocator, null, &rgba, 8, 8, 1.0, &sem, .{ 0.0, 0.0, 0.0, 1.0 });
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 255 }, rgba[0..4].*);
    try std.testing.expectEqual([4]u8{ 0xEE, 0xEE, 0xEE, 0xEE }, rgba[4 * 4 ..][0..4].*);
}
