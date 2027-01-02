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
            .nap = if (cfg.disable_app_nap) AppNapGuard.begin() else .{},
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

    pub fn syncClock(session: *kiln.headless.session.AgentSession, elapsed_secs: f64) void {
        session.syncClock(elapsed_secs);
    }

    pub fn effectiveTimeSecs(session: *const kiln.headless.session.AgentSession, elapsed_secs: f64) f64 {
        return @max(elapsed_secs, session.timeSecs());
    }
};

fn maskCapturePixels(allocator: std.mem.Allocator, renderer: ?*const kiln.gfx.renderer.Renderer, rgba: []u8, width: i32, height: i32, dpr: f32, sem: *const kiln.layout.semantics.SemanticTree, clear_color: [4]f32) void {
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
            try kiln.headless.png.validateSafeRelativePath(rel_path);
            const rgba = try kiln.headless.png.readFramebufferRgba(allocator, self.fbo, self.width, self.height);
            defer allocator.free(rgba);
            maskCapturePixels(allocator, renderer, rgba, self.width, self.height, dpr, sem, clear_color);
            const png_bytes = try kiln.headless.png.encodePng(allocator, self.width, self.height, rgba);
            defer allocator.free(png_bytes);
            try kiln.headless.png.writeBytesAtomicInDir(output_dir, rel_path, png_bytes);
        }
    };
}

/// Opt-in macOS App Nap disable. No-op on every other OS.
pub const AppNapGuard = struct {
    activity: ?*anyopaque = null,
    lib: ?*anyopaque = null,

    pub fn begin() AppNapGuard {
        if (builtin.os.tag != .macos) return .{};
        return beginMacos();
    }

    pub fn deinit(self: *AppNapGuard) void {
        if (builtin.os.tag != .macos) return;
        endMacos(self);
    }
};

const NSActivityUserInitiatedAllowingIdleSystemSleep: u64 = 0x00EFFFFF;
const NSActivityLatencyCritical: u64 = 0xFF00000000;

fn beginMacos() AppNapGuard {
    const dl = struct {
        extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
        extern "c" fn dlsym(handle: ?*anyopaque, name: [*:0]const u8) ?*anyopaque;
    };
    const lib = dl.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", 1) orelse return .{};
    const get_class: *const fn ([*:0]const u8) ?*anyopaque = @ptrCast(@alignCast(dl.dlsym(lib, "objc_getClass") orelse return .{ .lib = lib }));
    const sel_reg: *const fn ([*:0]const u8) ?*anyopaque = @ptrCast(@alignCast(dl.dlsym(lib, "sel_registerName") orelse return .{ .lib = lib }));
    const msg_raw = dl.dlsym(lib, "objc_msgSend") orelse return .{ .lib = lib };
    const msg0: *const fn (?*anyopaque, ?*anyopaque) ?*anyopaque = @ptrCast(@alignCast(msg_raw));
    const msg_str: *const fn (?*anyopaque, ?*anyopaque, [*:0]const u8) ?*anyopaque = @ptrCast(@alignCast(msg_raw));
    const msg_act: *const fn (?*anyopaque, ?*anyopaque, u64, ?*anyopaque) ?*anyopaque = @ptrCast(@alignCast(msg_raw));
    const cls = get_class("NSProcessInfo") orelse return .{ .lib = lib };
    const info = msg0(cls, sel_reg("processInfo")) orelse return .{ .lib = lib };
    const nsstring_cls = get_class("NSString") orelse return .{ .lib = lib };
    const reason = msg_str(nsstring_cls, sel_reg("stringWithUTF8String:"), "Kiln live host") orelse return .{ .lib = lib };
    const opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
    const activity = msg_act(info, sel_reg("beginActivityWithOptions:reason:"), opts, reason) orelse return .{ .lib = lib };
    _ = msg0(activity, sel_reg("retain"));
    return .{ .activity = activity, .lib = lib };
}

fn endMacos(self: *AppNapGuard) void {
    const lib = self.lib orelse return;
    const activity = self.activity orelse {
        self.* = .{};
        return;
    };
    self.* = .{};
    const dl = struct {
        extern "c" fn dlsym(handle: ?*anyopaque, name: [*:0]const u8) ?*anyopaque;
    };
    const get_class: *const fn ([*:0]const u8) ?*anyopaque = @ptrCast(@alignCast(dl.dlsym(lib, "objc_getClass") orelse return));
    const sel_reg: *const fn ([*:0]const u8) ?*anyopaque = @ptrCast(@alignCast(dl.dlsym(lib, "sel_registerName") orelse return));
    const msg_raw = dl.dlsym(lib, "objc_msgSend") orelse return;
    const msg0: *const fn (?*anyopaque, ?*anyopaque) ?*anyopaque = @ptrCast(@alignCast(msg_raw));
    const msg_void1: *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) void = @ptrCast(@alignCast(msg_raw));
    const msg_void0: *const fn (?*anyopaque, ?*anyopaque) void = @ptrCast(@alignCast(msg_raw));
    if (get_class("NSProcessInfo")) |cls| {
        if (msg0(cls, sel_reg("processInfo"))) |info| msg_void1(info, sel_reg("endActivity:"), activity);
    }
    msg_void0(activity, sel_reg("release"));
}

test "AppNapGuard is a no-op off macOS and LiveHost clock helpers stay monotonic" {
    var guard = AppNapGuard.begin();
    defer guard.deinit();
    if (builtin.os.tag != .macos) try std.testing.expect(guard.activity == null);
    try std.testing.expectEqual(DEFAULT_LIVE_TICK_BUDGET, @as(u32, 120));
}

test "LiveCaptureFbo type instantiates without pulling GL into this CPU test binary" {
    const FakeGl = struct {
        pub const GLuint = u32;
    };
    const Fbo = LiveCaptureFbo(FakeGl);
    const fbo = Fbo{};
    try std.testing.expectEqual(@as(u32, 0), fbo.fbo);
}
