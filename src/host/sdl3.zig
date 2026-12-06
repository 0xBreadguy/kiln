//! Thin SDL3 desktop window host (Option 2A):
//! - Linux: native Wayland + X11 fallback with OpenGL ES 3.2 (falling back to 3.0) via Mesa EGL.
//! - macOS: native Cocoa + Retina HiDPI with OpenGL 4.1 Core (paired with Kiln's GLSL 410 shim + GL_R8 atlas fallback).
//! - Built-in 4 Hz idle pacing via `SDL_WaitEventTimeout`.
const std = @import("std");
const builtin = @import("builtin");
const host = @import("host.zig");

pub const sdl = @cImport({
    @cInclude("SDL3/SDL.h");
});

pub const DesktopWindow = struct {
    window: *sdl.SDL_Window,
    gl_ctx: sdl.SDL_GLContext,
    logical_w: f32,
    logical_h: f32,
    fb_w: i32,
    fb_h: i32,
    dpr: f32,
    last_mouse_x: f32 = 0,
    last_mouse_y: f32 = 0,

    pub fn init(cfg: host.WindowConfig) !DesktopWindow {
        if (!sdl.SDL_Init(sdl.SDL_INIT_VIDEO)) {
            std.log.err("SDL_Init failed: {s}", .{sdl.SDL_GetError()});
            return error.SdlInitFailed;
        }
        errdefer sdl.SDL_Quit();

        _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_RED_SIZE, 8);
        _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_GREEN_SIZE, 8);
        _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_BLUE_SIZE, 8);
        _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_ALPHA_SIZE, 8);
        _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_DOUBLEBUFFER, 1);

        if (comptime builtin.os.tag == .macos) {
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_PROFILE_MASK, sdl.SDL_GL_CONTEXT_PROFILE_CORE);
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_MAJOR_VERSION, 4);
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_MINOR_VERSION, 1);
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_FLAGS, sdl.SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
        } else {
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_PROFILE_MASK, sdl.SDL_GL_CONTEXT_PROFILE_ES);
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_MAJOR_VERSION, 3);
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_MINOR_VERSION, 2);
        }

        var flags: sdl.SDL_WindowFlags = sdl.SDL_WINDOW_OPENGL;
        if (cfg.resizable) flags |= sdl.SDL_WINDOW_RESIZABLE;
        if (cfg.high_dpi) flags |= sdl.SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (cfg.transparent_framebuffer) flags |= sdl.SDL_WINDOW_TRANSPARENT;

        const window = sdl.SDL_CreateWindow(cfg.title.ptr, cfg.width, cfg.height, flags) orelse {
            std.log.err("SDL_CreateWindow failed: {s}", .{sdl.SDL_GetError()});
            return error.SdlWindowFailed;
        };
        errdefer sdl.SDL_DestroyWindow(window);

        var gl_ctx = sdl.SDL_GL_CreateContext(window);
        if (gl_ctx == null and comptime builtin.os.tag != .macos) {
            // Fall back to GLES 3.0 if 3.2 isn't offered by the driver.
            _ = sdl.SDL_GL_SetAttribute(sdl.SDL_GL_CONTEXT_MINOR_VERSION, 0);
            gl_ctx = sdl.SDL_GL_CreateContext(window);
        }
        if (gl_ctx == null) {
            std.log.err("SDL_GL_CreateContext failed: {s}", .{sdl.SDL_GetError()});
            return error.SdlGlContextFailed;
        }
        errdefer _ = sdl.SDL_GL_DestroyContext(gl_ctx);

        _ = sdl.SDL_GL_MakeCurrent(window, gl_ctx);
        _ = sdl.SDL_GL_SetSwapInterval(if (cfg.vsync) 1 else 0);

        var self = DesktopWindow{
            .window = window,
            .gl_ctx = gl_ctx,
            .logical_w = @floatFromInt(cfg.width),
            .logical_h = @floatFromInt(cfg.height),
            .fb_w = cfg.width,
            .fb_h = cfg.height,
            .dpr = 1.0,
        };
        self.refreshSizes();
        return self;
    }

    pub fn deinit(self: *DesktopWindow) void {
        _ = sdl.SDL_GL_DestroyContext(self.gl_ctx);
        sdl.SDL_DestroyWindow(self.window);
        sdl.SDL_Quit();
    }

    pub fn swapBuffers(self: *DesktopWindow) void {
        _ = sdl.SDL_GL_SwapWindow(self.window);
    }

    pub fn refreshSizes(self: *DesktopWindow) void {
        var lw: c_int = 1;
        var lh: c_int = 1;
        var pw: c_int = 1;
        var ph: c_int = 1;
        _ = sdl.SDL_GetWindowSize(self.window, &lw, &lh);
        _ = sdl.SDL_GetWindowSizeInPixels(self.window, &pw, &ph);
        self.logical_w = @floatFromInt(@max(lw, 1));
        self.logical_h = @floatFromInt(@max(lh, 1));
        self.fb_w = @max(pw, 1);
        self.fb_h = @max(ph, 1);
        self.dpr = @as(f32, @floatFromInt(self.fb_w)) / self.logical_w;
    }

    /// Waits up to `timeout_ms` (`0` = non-blocking poll, `< 0` = block until event, `250` = 4 Hz idle).
    pub fn nextEvent(self: *DesktopWindow, timeout_ms: i32) ?host.Event {
        var raw: sdl.SDL_Event = undefined;
        const got = if (timeout_ms == 0)
            sdl.SDL_PollEvent(&raw)
        else if (timeout_ms < 0)
            sdl.SDL_WaitEvent(&raw)
        else
            sdl.SDL_WaitEventTimeout(&raw, timeout_ms);
        if (!got) return null;
        return self.translate(&raw);
    }

    pub fn pollEvent(self: *DesktopWindow) ?host.Event {
        return self.nextEvent(0);
    }

    fn translate(self: *DesktopWindow, ev: *const sdl.SDL_Event) ?host.Event {
        return switch (ev.type) {
            sdl.SDL_EVENT_QUIT, sdl.SDL_EVENT_WINDOW_CLOSE_REQUESTED => .quit,
            sdl.SDL_EVENT_WINDOW_RESIZED, sdl.SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED => blk: {
                self.refreshSizes();
                break :blk .{ .resize = .{
                    .logical_w = self.logical_w,
                    .logical_h = self.logical_h,
                    .fb_w = self.fb_w,
                    .fb_h = self.fb_h,
                    .dpr = self.dpr,
                } };
            },
            sdl.SDL_EVENT_MOUSE_MOTION => blk: {
                self.last_mouse_x = ev.motion.x;
                self.last_mouse_y = ev.motion.y;
                break :blk .{ .pointer_move = .{
                    .x = ev.motion.x,
                    .y = ev.motion.y,
                    .dx = ev.motion.xrel,
                    .dy = ev.motion.yrel,
                } };
            },
            sdl.SDL_EVENT_MOUSE_BUTTON_DOWN => .{ .pointer_down = .{
                .x = ev.button.x,
                .y = ev.button.y,
                .button = mapButton(ev.button.button),
                .mods = mapMods(sdl.SDL_GetModState()),
            } },
            sdl.SDL_EVENT_MOUSE_BUTTON_UP => .{ .pointer_up = .{
                .x = ev.button.x,
                .y = ev.button.y,
                .button = mapButton(ev.button.button),
                .mods = mapMods(sdl.SDL_GetModState()),
            } },
            sdl.SDL_EVENT_MOUSE_WHEEL => .{ .wheel = .{
                .x = self.last_mouse_x,
                .y = self.last_mouse_y,
                .dx = ev.wheel.x,
                .dy = ev.wheel.y,
                .mods = mapMods(sdl.SDL_GetModState()),
            } },
            sdl.SDL_EVENT_KEY_DOWN => .{ .key_down = .{
                .key = mapKey(ev.key.key),
                .repeat = ev.key.repeat,
                .mods = mapMods(ev.key.mod),
            } },
            sdl.SDL_EVENT_KEY_UP => .{ .key_up = .{
                .key = mapKey(ev.key.key),
                .mods = mapMods(ev.key.mod),
            } },
            else => null,
        };
    }
};

fn mapButton(b: u8) host.MouseButton {
    return switch (b) {
        sdl.SDL_BUTTON_LEFT => .left,
        sdl.SDL_BUTTON_MIDDLE => .middle,
        sdl.SDL_BUTTON_RIGHT => .right,
        else => .left,
    };
}

fn mapMods(m: sdl.SDL_Keymod) host.Modifiers {
    return .{
        .shift = (m & sdl.SDL_KMOD_SHIFT) != 0,
        .ctrl = (m & sdl.SDL_KMOD_CTRL) != 0,
        .alt = (m & sdl.SDL_KMOD_ALT) != 0,
        .super = (m & sdl.SDL_KMOD_GUI) != 0,
    };
}

fn mapKey(k: sdl.SDL_Keycode) host.Key {
    return switch (k) {
        sdl.SDLK_ESCAPE => .escape,
        sdl.SDLK_RETURN, sdl.SDLK_KP_ENTER => .enter,
        sdl.SDLK_SPACE => .space,
        sdl.SDLK_TAB => .tab,
        sdl.SDLK_BACKSPACE => .backspace,
        sdl.SDLK_DELETE => .delete,
        sdl.SDLK_LEFT => .left,
        sdl.SDLK_RIGHT => .right,
        sdl.SDLK_UP => .up,
        sdl.SDLK_DOWN => .down,
        sdl.SDLK_HOME => .home,
        sdl.SDLK_END => .end,
        sdl.SDLK_PAGEUP => .page_up,
        sdl.SDLK_PAGEDOWN => .page_down,
        'a'...'z' => @enumFromInt(@intFromEnum(host.Key.a) + @as(u16, @intCast(k - 'a'))),
        '0'...'9' => @enumFromInt(@intFromEnum(host.Key.num0) + @as(u16, @intCast(k - '0'))),
        else => .unknown,
    };
}
