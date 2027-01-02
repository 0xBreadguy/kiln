//! Thin SDL3 desktop window host:
//! - Linux: native Wayland + X11 fallback with OpenGL ES 3.2 (falling back to 3.0) via Mesa EGL.
//! - macOS: native Cocoa + Retina HiDPI with OpenGL 4.1 Core (paired with Kiln's GLSL 410 shim + GL_R8 atlas fallback).
//! - Built-in 4 Hz idle pacing via `SDL_WaitEventTimeout`.
const std = @import("std");
const builtin = @import("builtin");
const host = @import("host.zig");

pub const sdl = struct {
    pub const SDL_Window = opaque {};
    pub const SDL_Cursor = opaque {};
    pub const SDL_GLContextState = opaque {};
    pub const SDL_GLContext = ?*SDL_GLContextState;
    pub const SDL_SystemCursor = c_int;
    pub const SDL_InitFlags = u32;
    pub const SDL_WindowFlags = u64;
    pub const SDL_WindowID = u32;
    pub const SDL_KeyboardID = u32;
    pub const SDL_MouseID = u32;
    pub const SDL_MouseButtonFlags = u32;
    pub const SDL_Scancode = u32;
    pub const SDL_Keycode = u32;
    pub const SDL_Keymod = u16;
    pub const SDL_GLAttr = u32;
    pub const SDL_GLProfile = u32;
    pub const SDL_EventType = u32;
    pub const SDL_MouseWheelDirection = u32;
    pub const SDL_AudioDeviceID = u32;
    pub const SDL_AudioFormat = u32;
    pub const SDL_AudioStream = opaque {};
    pub const SDL_AudioSpec = extern struct {
        format: SDL_AudioFormat,
        channels: c_int,
        freq: c_int,
    };
    pub const SDL_AudioStreamCallback = ?*const fn (userdata: ?*anyopaque, stream: ?*SDL_AudioStream, additional_amount: c_int, total_amount: c_int) callconv(.c) void;

    pub const SDL_INIT_AUDIO: SDL_InitFlags = 0x00000010;
    pub const SDL_INIT_VIDEO: SDL_InitFlags = 0x00000020;

    pub const SDL_AUDIO_UNKNOWN: SDL_AudioFormat = 0x0000;
    pub const SDL_AUDIO_U8: SDL_AudioFormat = 0x0008;
    pub const SDL_AUDIO_S8: SDL_AudioFormat = 0x8008;
    pub const SDL_AUDIO_S16LE: SDL_AudioFormat = 0x8010;
    pub const SDL_AUDIO_S16BE: SDL_AudioFormat = 0x9010;
    pub const SDL_AUDIO_S32LE: SDL_AudioFormat = 0x8020;
    pub const SDL_AUDIO_S32BE: SDL_AudioFormat = 0x9020;
    pub const SDL_AUDIO_F32LE: SDL_AudioFormat = 0x8120;
    pub const SDL_AUDIO_F32BE: SDL_AudioFormat = 0x9120;
    pub const SDL_AUDIO_S16: SDL_AudioFormat = if (builtin.target.cpu.arch.endian() == .little) SDL_AUDIO_S16LE else SDL_AUDIO_S16BE;
    pub const SDL_AUDIO_S32: SDL_AudioFormat = if (builtin.target.cpu.arch.endian() == .little) SDL_AUDIO_S32LE else SDL_AUDIO_S32BE;
    pub const SDL_AUDIO_F32: SDL_AudioFormat = if (builtin.target.cpu.arch.endian() == .little) SDL_AUDIO_F32LE else SDL_AUDIO_F32BE;
    pub const SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK: SDL_AudioDeviceID = 0xFFFFFFFF;
    pub const SDL_AUDIO_DEVICE_DEFAULT_RECORDING: SDL_AudioDeviceID = 0xFFFFFFFE;
    pub const SDL_GL_RED_SIZE: SDL_GLAttr = 0;
    pub const SDL_GL_GREEN_SIZE: SDL_GLAttr = 1;
    pub const SDL_GL_BLUE_SIZE: SDL_GLAttr = 2;
    pub const SDL_GL_ALPHA_SIZE: SDL_GLAttr = 3;
    pub const SDL_GL_BUFFER_SIZE: SDL_GLAttr = 4;
    pub const SDL_GL_DOUBLEBUFFER: SDL_GLAttr = 5;
    pub const SDL_GL_DEPTH_SIZE: SDL_GLAttr = 6;
    pub const SDL_GL_STENCIL_SIZE: SDL_GLAttr = 7;
    pub const SDL_GL_CONTEXT_MAJOR_VERSION: SDL_GLAttr = 17;
    pub const SDL_GL_CONTEXT_MINOR_VERSION: SDL_GLAttr = 18;
    pub const SDL_GL_CONTEXT_FLAGS: SDL_GLAttr = 19;
    pub const SDL_GL_CONTEXT_PROFILE_MASK: SDL_GLAttr = 20;
    pub const SDL_GL_CONTEXT_PROFILE_CORE: c_int = 0x0001;
    pub const SDL_GL_CONTEXT_PROFILE_COMPATIBILITY: c_int = 0x0002;
    pub const SDL_GL_CONTEXT_PROFILE_ES: c_int = 0x0004;
    pub const SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG: c_int = 0x0002;
    pub const SDL_WINDOW_FULLSCREEN: SDL_WindowFlags = 0x0000000000000001;
    pub const SDL_WINDOW_OPENGL: SDL_WindowFlags = 0x0000000000000002;
    pub const SDL_WINDOW_OCCLUDED: SDL_WindowFlags = 0x4;
    pub const SDL_WINDOW_MINIMIZED: SDL_WindowFlags = 0x40;
    pub const SDL_WINDOW_HIDDEN: SDL_WindowFlags = 0x0000000000000008;
    pub const SDL_WINDOW_BORDERLESS: SDL_WindowFlags = 0x0000000000000010;
    pub const SDL_WINDOW_RESIZABLE: SDL_WindowFlags = 0x0000000000000020;
    pub const SDL_WINDOW_HIGH_PIXEL_DENSITY: SDL_WindowFlags = 0x0000000000002000;
    pub const SDL_WINDOW_TRANSPARENT: SDL_WindowFlags = 0x0000000040000000;
    pub const SDL_EVENT_QUIT: SDL_EventType = 0x100;
    pub const SDL_EVENT_WINDOW_RESIZED: SDL_EventType = 0x206;
    pub const SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: SDL_EventType = 0x207;
    pub const SDL_EVENT_WINDOW_FOCUS_GAINED: SDL_EventType = 0x20e;
    pub const SDL_EVENT_WINDOW_FOCUS_LOST: SDL_EventType = 0x20f;
    pub const SDL_EVENT_WINDOW_CLOSE_REQUESTED: SDL_EventType = 0x210;
    pub const SDL_EVENT_KEY_DOWN: SDL_EventType = 0x300;
    pub const SDL_EVENT_KEY_UP: SDL_EventType = 0x301;
    pub const SDL_EVENT_TEXT_EDITING: SDL_EventType = 0x302;
    pub const SDL_EVENT_TEXT_INPUT: SDL_EventType = 0x303;
    pub const SDL_EVENT_MOUSE_MOTION: SDL_EventType = 0x400;
    pub const SDL_EVENT_MOUSE_BUTTON_DOWN: SDL_EventType = 0x401;
    pub const SDL_EVENT_MOUSE_BUTTON_UP: SDL_EventType = 0x402;
    pub const SDL_EVENT_MOUSE_WHEEL: SDL_EventType = 0x403;
    pub const SDL_EVENT_DROP_FILE: SDL_EventType = 0x1000;
    pub const SDL_SYSTEM_CURSOR_DEFAULT: SDL_SystemCursor = 0;
    pub const SDL_SYSTEM_CURSOR_TEXT: SDL_SystemCursor = 1;
    pub const SDL_SYSTEM_CURSOR_CROSSHAIR: SDL_SystemCursor = 3;
    pub const SDL_SYSTEM_CURSOR_EW_RESIZE: SDL_SystemCursor = 7;
    pub const SDL_SYSTEM_CURSOR_NS_RESIZE: SDL_SystemCursor = 8;
    pub const SDL_SYSTEM_CURSOR_MOVE: SDL_SystemCursor = 9;
    pub const SDL_SYSTEM_CURSOR_NOT_ALLOWED: SDL_SystemCursor = 10;
    pub const SDL_SYSTEM_CURSOR_POINTER: SDL_SystemCursor = 11;
    pub const SDL_BUTTON_LEFT: u8 = 1;
    pub const SDL_BUTTON_MIDDLE: u8 = 2;
    pub const SDL_BUTTON_RIGHT: u8 = 3;
    pub const SDL_BUTTON_X1: u8 = 4;
    pub const SDL_BUTTON_X2: u8 = 5;
    pub const SDL_KMOD_NONE: SDL_Keymod = 0x0000;
    pub const SDL_KMOD_LSHIFT: SDL_Keymod = 0x0001;
    pub const SDL_KMOD_RSHIFT: SDL_Keymod = 0x0002;
    pub const SDL_KMOD_LCTRL: SDL_Keymod = 0x0040;
    pub const SDL_KMOD_RCTRL: SDL_Keymod = 0x0080;
    pub const SDL_KMOD_LALT: SDL_Keymod = 0x0100;
    pub const SDL_KMOD_RALT: SDL_Keymod = 0x0200;
    pub const SDL_KMOD_LGUI: SDL_Keymod = 0x0400;
    pub const SDL_KMOD_RGUI: SDL_Keymod = 0x0800;
    pub const SDL_KMOD_SHIFT: SDL_Keymod = SDL_KMOD_LSHIFT | SDL_KMOD_RSHIFT;
    pub const SDL_KMOD_CTRL: SDL_Keymod = SDL_KMOD_LCTRL | SDL_KMOD_RCTRL;
    pub const SDL_KMOD_ALT: SDL_Keymod = SDL_KMOD_LALT | SDL_KMOD_RALT;
    pub const SDL_KMOD_GUI: SDL_Keymod = SDL_KMOD_LGUI | SDL_KMOD_RGUI;
    pub const SDLK_RETURN: SDL_Keycode = 0x0000000d;
    pub const SDLK_ESCAPE: SDL_Keycode = 0x0000001b;
    pub const SDLK_BACKSPACE: SDL_Keycode = 0x00000008;
    pub const SDLK_TAB: SDL_Keycode = 0x00000009;
    pub const SDLK_SPACE: SDL_Keycode = 0x00000020;
    pub const SDLK_DELETE: SDL_Keycode = 0x0000007f;
    pub const SDLK_F1: SDL_Keycode = 0x4000003a;
    pub const SDLK_F12: SDL_Keycode = 0x40000045;
    pub const SDLK_HOME: SDL_Keycode = 0x4000004a;
    pub const SDLK_PAGEUP: SDL_Keycode = 0x4000004b;
    pub const SDLK_END: SDL_Keycode = 0x4000004d;
    pub const SDLK_PAGEDOWN: SDL_Keycode = 0x4000004e;
    pub const SDLK_RIGHT: SDL_Keycode = 0x4000004f;
    pub const SDLK_LEFT: SDL_Keycode = 0x40000050;
    pub const SDLK_DOWN: SDL_Keycode = 0x40000051;
    pub const SDLK_UP: SDL_Keycode = 0x40000052;
    pub const SDLK_KP_ENTER: SDL_Keycode = 0x40000058;
    pub const SDLK_MEDIA_PLAY: SDL_Keycode = 0x40000106;
    pub const SDLK_MEDIA_PAUSE: SDL_Keycode = 0x40000107;
    pub const SDLK_MEDIA_FAST_FORWARD: SDL_Keycode = 0x40000109;
    pub const SDLK_MEDIA_REWIND: SDL_Keycode = 0x4000010a;
    pub const SDLK_MEDIA_NEXT_TRACK: SDL_Keycode = 0x4000010b;
    pub const SDLK_MEDIA_PREVIOUS_TRACK: SDL_Keycode = 0x4000010c;
    pub const SDLK_MEDIA_STOP: SDL_Keycode = 0x4000010d;
    pub const SDLK_MEDIA_PLAY_PAUSE: SDL_Keycode = 0x4000010f;
    pub const SDLK_AC_BACK: SDL_Keycode = 0x4000011a;
    pub const SDL_CommonEvent = extern struct { type: u32, reserved: u32, timestamp: u64 };
    pub const SDL_WindowEvent = extern struct { type: SDL_EventType, reserved: u32, timestamp: u64, windowID: SDL_WindowID, data1: i32, data2: i32 };
    pub const SDL_KeyboardEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        which: SDL_KeyboardID,
        scancode: SDL_Scancode,
        key: SDL_Keycode,
        mod: SDL_Keymod,
        raw: u16,
        down: bool,
        repeat: bool,
    };
    pub const SDL_MouseMotionEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        which: SDL_MouseID,
        state: SDL_MouseButtonFlags,
        x: f32,
        y: f32,
        xrel: f32,
        yrel: f32,
    };
    pub const SDL_MouseButtonEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        which: SDL_MouseID,
        button: u8,
        down: bool,
        clicks: u8,
        padding: u8,
        x: f32,
        y: f32,
    };
    pub const SDL_MouseWheelEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        which: SDL_MouseID,
        x: f32,
        y: f32,
        direction: SDL_MouseWheelDirection,
        mouse_x: f32,
        mouse_y: f32,
        integer_x: i32,
        integer_y: i32,
    };
    pub const SDL_TextEditingEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        text: ?[*:0]const u8,
        start: i32,
        length: i32,
    };
    pub const SDL_TextInputEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        text: ?[*:0]const u8,
    };
    pub const SDL_Rect = extern struct {
        x: c_int,
        y: c_int,
        w: c_int,
        h: c_int,
    };
    pub const SDL_DropEvent = extern struct {
        type: SDL_EventType,
        reserved: u32,
        timestamp: u64,
        windowID: SDL_WindowID,
        x: f32,
        y: f32,
        source: ?[*:0]const u8,
        data: ?[*:0]const u8,
    };
    pub const SDL_QuitEvent = extern struct { type: SDL_EventType, reserved: u32, timestamp: u64 };
    pub const SDL_Event = extern union {
        type: u32,
        common: SDL_CommonEvent,
        window: SDL_WindowEvent,
        key: SDL_KeyboardEvent,
        edit: SDL_TextEditingEvent,
        text: SDL_TextInputEvent,
        motion: SDL_MouseMotionEvent,
        button: SDL_MouseButtonEvent,
        wheel: SDL_MouseWheelEvent,
        drop: SDL_DropEvent,
        quit: SDL_QuitEvent,
        padding: [128]u8,
    };
    pub extern "c" fn SDL_Init(flags: SDL_InitFlags) bool;
    pub extern "c" fn SDL_InitSubSystem(flags: SDL_InitFlags) bool;
    pub extern "c" fn SDL_QuitSubSystem(flags: SDL_InitFlags) void;
    pub extern "c" fn SDL_Quit() void;
    pub extern "c" fn SDL_OpenAudioDeviceStream(devid: SDL_AudioDeviceID, spec: ?*const SDL_AudioSpec, callback: SDL_AudioStreamCallback, userdata: ?*anyopaque) ?*SDL_AudioStream;
    pub extern "c" fn SDL_PauseAudioStreamDevice(stream: ?*SDL_AudioStream) bool;
    pub extern "c" fn SDL_ResumeAudioStreamDevice(stream: ?*SDL_AudioStream) bool;
    pub extern "c" fn SDL_DestroyAudioStream(stream: ?*SDL_AudioStream) void;
    pub extern "c" fn SDL_ClearAudioStream(stream: ?*SDL_AudioStream) bool;
    pub extern "c" fn SDL_GetAudioStreamQueued(stream: ?*SDL_AudioStream) c_int;
    pub extern "c" fn SDL_PutAudioStreamData(stream: ?*SDL_AudioStream, buf: ?*const anyopaque, len: c_int) bool;
    /// Sets stream gain (`0.0` = silence, `1.0` = unity; must be finite and `>= 0`).
    pub extern "c" fn SDL_SetAudioStreamGain(stream: ?*SDL_AudioStream, gain: f32) bool;
    pub extern "c" fn SDL_GetError() [*:0]const u8;
    pub extern "c" fn SDL_GL_SetAttribute(attr: SDL_GLAttr, value: c_int) bool;
    pub extern "c" fn SDL_CreateWindow(title: [*:0]const u8, w: c_int, h: c_int, flags: SDL_WindowFlags) ?*SDL_Window;
    pub extern "c" fn SDL_DestroyWindow(window: ?*SDL_Window) void;
    pub extern "c" fn SDL_GL_CreateContext(window: ?*SDL_Window) SDL_GLContext;
    pub extern "c" fn SDL_GL_DestroyContext(context: SDL_GLContext) bool;
    pub extern "c" fn SDL_GL_MakeCurrent(window: ?*SDL_Window, context: SDL_GLContext) bool;
    pub extern "c" fn SDL_GL_SetSwapInterval(interval: c_int) bool;
    pub extern "c" fn SDL_GetWindowFlags(window: ?*SDL_Window) SDL_WindowFlags;
    pub extern "c" fn SDL_PushEvent(event: *SDL_Event) bool;
    pub extern "c" fn SDL_RegisterEvents(numevents: c_int) u32;
    pub extern "c" fn SDL_GL_SwapWindow(window: ?*SDL_Window) bool;
    pub extern "c" fn SDL_GetWindowSize(window: ?*SDL_Window, w: ?*c_int, h: ?*c_int) bool;
    pub extern "c" fn SDL_GetWindowSizeInPixels(window: ?*SDL_Window, w: ?*c_int, h: ?*c_int) bool;
    pub extern "c" fn SDL_SetWindowMinimumSize(window: ?*SDL_Window, min_w: c_int, min_h: c_int) bool;
    pub extern "c" fn SDL_PollEvent(event: ?*SDL_Event) bool;
    pub extern "c" fn SDL_WaitEvent(event: ?*SDL_Event) bool;
    pub extern "c" fn SDL_WaitEventTimeout(event: ?*SDL_Event, timeoutMS: i32) bool;
    pub extern "c" fn SDL_GetModState() SDL_Keymod;
    pub extern "c" fn SDL_StartTextInput(window: ?*SDL_Window) bool;
    pub extern "c" fn SDL_StopTextInput(window: ?*SDL_Window) bool;
    pub extern "c" fn SDL_SetTextInputArea(window: ?*SDL_Window, rect: ?*const SDL_Rect, cursor: c_int) bool;
    pub extern "c" fn SDL_GetClipboardText() ?[*:0]u8;
    pub extern "c" fn SDL_SetClipboardText(text: [*:0]const u8) bool;
    pub extern "c" fn SDL_free(mem: ?*anyopaque) void;
    pub extern "c" fn SDL_CreateSystemCursor(id: SDL_SystemCursor) ?*SDL_Cursor;
    pub extern "c" fn SDL_SetCursor(cursor: ?*SDL_Cursor) bool;
    pub extern "c" fn SDL_DestroyCursor(cursor: ?*SDL_Cursor) void;
};

comptime {
    if (@sizeOf(sdl.SDL_Event) != 128 or @alignOf(sdl.SDL_Event) != 8) @compileError("SDL_Event ABI layout mismatch");
    if (@sizeOf(usize) == 8) {
        if (@sizeOf(sdl.SDL_TextInputEvent) != 32 or @offsetOf(sdl.SDL_TextInputEvent, "text") != 24) @compileError("SDL_TextInputEvent ABI mismatch");
        if (@sizeOf(sdl.SDL_TextEditingEvent) != 40 or @offsetOf(sdl.SDL_TextEditingEvent, "text") != 24 or @offsetOf(sdl.SDL_TextEditingEvent, "start") != 32 or @offsetOf(sdl.SDL_TextEditingEvent, "length") != 36) @compileError("SDL_TextEditingEvent ABI mismatch");
        if (@sizeOf(sdl.SDL_DropEvent) != 48 or @offsetOf(sdl.SDL_DropEvent, "source") != 32 or @offsetOf(sdl.SDL_DropEvent, "data") != 40) @compileError("SDL_DropEvent ABI mismatch");
    }
    for (.{
        .{ sdl.SDL_AudioSpec, 12 },       .{ sdl.SDL_CommonEvent, 16 },      .{ sdl.SDL_WindowEvent, 32 },
        .{ sdl.SDL_KeyboardEvent, 40 },   .{ sdl.SDL_MouseMotionEvent, 48 }, .{ sdl.SDL_MouseButtonEvent, 40 },
        .{ sdl.SDL_MouseWheelEvent, 56 }, .{ sdl.SDL_QuitEvent, 16 },        .{ sdl.SDL_Rect, 16 },
    }) |pair| if (@sizeOf(pair[0]) != pair[1]) @compileError("SDL3 struct size mismatch");
    for (.{
        .{ sdl.SDL_AudioSpec, "channels", 4 },         .{ sdl.SDL_AudioSpec, "freq", 8 },
        .{ sdl.SDL_WindowEvent, "data1", 20 },         .{ sdl.SDL_WindowEvent, "data2", 24 },
        .{ sdl.SDL_KeyboardEvent, "scancode", 24 },    .{ sdl.SDL_KeyboardEvent, "key", 28 },
        .{ sdl.SDL_KeyboardEvent, "mod", 32 },         .{ sdl.SDL_KeyboardEvent, "raw", 34 },
        .{ sdl.SDL_KeyboardEvent, "down", 36 },        .{ sdl.SDL_KeyboardEvent, "repeat", 37 },
        .{ sdl.SDL_MouseMotionEvent, "state", 24 },    .{ sdl.SDL_MouseMotionEvent, "x", 28 },
        .{ sdl.SDL_MouseMotionEvent, "y", 32 },        .{ sdl.SDL_MouseMotionEvent, "xrel", 36 },
        .{ sdl.SDL_MouseMotionEvent, "yrel", 40 },     .{ sdl.SDL_MouseButtonEvent, "button", 24 },
        .{ sdl.SDL_MouseButtonEvent, "down", 25 },     .{ sdl.SDL_MouseButtonEvent, "clicks", 26 },
        .{ sdl.SDL_MouseButtonEvent, "x", 28 },        .{ sdl.SDL_MouseButtonEvent, "y", 32 },
        .{ sdl.SDL_MouseWheelEvent, "x", 24 },         .{ sdl.SDL_MouseWheelEvent, "y", 28 },
        .{ sdl.SDL_MouseWheelEvent, "direction", 32 }, .{ sdl.SDL_MouseWheelEvent, "mouse_x", 36 },
        .{ sdl.SDL_MouseWheelEvent, "mouse_y", 40 },   .{ sdl.SDL_MouseWheelEvent, "integer_x", 44 },
        .{ sdl.SDL_MouseWheelEvent, "integer_y", 48 }, .{ sdl.SDL_Rect, "y", 4 },
        .{ sdl.SDL_Rect, "w", 8 },                     .{ sdl.SDL_Rect, "h", 12 },
    }) |check| if (@offsetOf(check[0], check[1]) != check[2]) @compileError("SDL3 struct field offset mismatch");
}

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
    active_cursor: host.CursorShape = .default,
    cursors: [8]?*sdl.SDL_Cursor = @splat(null),
    text_buf: [1024]u8 = undefined,
    drop_buf: [4096]u8 = undefined,

    pub fn init(cfg: host.WindowConfig) !DesktopWindow {
        if (!sdl.SDL_Init(sdl.SDL_INIT_VIDEO)) {
            std.log.err("SDL_Init failed: {s}", .{sdl.SDL_GetError()});
            return error.SdlInitFailed;
        }
        errdefer sdl.SDL_Quit();
        if (wake_event_type.load(.acquire) == 0) wake_event_type.store(sdl.SDL_RegisterEvents(1), .release);

        inline for (.{
            .{ sdl.SDL_GL_RED_SIZE, 8 }, .{ sdl.SDL_GL_GREEN_SIZE, 8 }, .{ sdl.SDL_GL_BLUE_SIZE, 8 }, .{ sdl.SDL_GL_ALPHA_SIZE, 8 }, .{ sdl.SDL_GL_DOUBLEBUFFER, 1 },
        }) |kv| _ = sdl.SDL_GL_SetAttribute(kv[0], kv[1]);
        const gl_attrs = if (comptime builtin.target.os.tag == .macos) .{
            .{ sdl.SDL_GL_CONTEXT_PROFILE_MASK, sdl.SDL_GL_CONTEXT_PROFILE_CORE },
            .{ sdl.SDL_GL_CONTEXT_MAJOR_VERSION, 4 },
            .{ sdl.SDL_GL_CONTEXT_MINOR_VERSION, 1 },
            .{ sdl.SDL_GL_CONTEXT_FLAGS, sdl.SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG },
        } else .{
            .{ sdl.SDL_GL_CONTEXT_PROFILE_MASK, sdl.SDL_GL_CONTEXT_PROFILE_ES },
            .{ sdl.SDL_GL_CONTEXT_MAJOR_VERSION, 3 },
            .{ sdl.SDL_GL_CONTEXT_MINOR_VERSION, 2 },
        };
        inline for (gl_attrs) |kv| _ = sdl.SDL_GL_SetAttribute(kv[0], kv[1]);

        var flags: sdl.SDL_WindowFlags = sdl.SDL_WINDOW_OPENGL;
        if (cfg.resizable) flags |= sdl.SDL_WINDOW_RESIZABLE;
        if (cfg.high_dpi) flags |= sdl.SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (cfg.transparent_framebuffer) flags |= sdl.SDL_WINDOW_TRANSPARENT;

        const window = sdl.SDL_CreateWindow(cfg.title.ptr, cfg.width, cfg.height, flags) orelse {
            std.log.err("SDL_CreateWindow failed: {s}", .{sdl.SDL_GetError()});
            return error.SdlWindowFailed;
        };
        errdefer sdl.SDL_DestroyWindow(window);

        if (cfg.min_width != 0 or cfg.min_height != 0) {
            if (!sdl.SDL_SetWindowMinimumSize(window, cfg.min_width, cfg.min_height)) {
                std.log.warn("SDL_SetWindowMinimumSize failed: {s}", .{sdl.SDL_GetError()});
            }
        }

        var gl_ctx = sdl.SDL_GL_CreateContext(window);
        if (gl_ctx == null and comptime builtin.target.os.tag != .macos) {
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
        for (&self.cursors) |*slot| {
            if (slot.*) |cur| {
                sdl.SDL_DestroyCursor(cur);
                slot.* = null;
            }
        }
        _ = sdl.SDL_GL_DestroyContext(self.gl_ctx);
        sdl.SDL_DestroyWindow(self.window);
        sdl.SDL_Quit();
    }

    pub fn startTextInput(self: *DesktopWindow) void {
        _ = sdl.SDL_StartTextInput(self.window);
    }

    pub fn stopTextInput(self: *DesktopWindow) void {
        _ = sdl.SDL_StopTextInput(self.window);
    }

    /// Sets the IME candidate window area in logical window coordinates.
    /// Returns `false` if SDL rejects the request (`SDL_GetError()`).
    pub fn setTextInputArea(self: *DesktopWindow, x: i32, y: i32, w: i32, h: i32, cursor: i32) bool {
        const rect = sdl.SDL_Rect{ .x = x, .y = y, .w = w, .h = h };
        return sdl.SDL_SetTextInputArea(self.window, &rect, cursor);
    }

    pub fn setCursor(self: *DesktopWindow, shape: host.CursorShape) void {
        if (self.active_cursor == shape) return;
        const idx = @backingInt(shape);
        if (self.cursors[idx] == null) {
            const sys_id: sdl.SDL_SystemCursor = switch (shape) {
                .default => sdl.SDL_SYSTEM_CURSOR_DEFAULT,
                .pointer => sdl.SDL_SYSTEM_CURSOR_POINTER,
                .text => sdl.SDL_SYSTEM_CURSOR_TEXT,
                .ew_resize => sdl.SDL_SYSTEM_CURSOR_EW_RESIZE,
                .ns_resize => sdl.SDL_SYSTEM_CURSOR_NS_RESIZE,
                .grab => sdl.SDL_SYSTEM_CURSOR_MOVE,
                .crosshair => sdl.SDL_SYSTEM_CURSOR_CROSSHAIR,
                .not_allowed => sdl.SDL_SYSTEM_CURSOR_NOT_ALLOWED,
            };
            self.cursors[idx] = sdl.SDL_CreateSystemCursor(sys_id);
        }
        if (self.cursors[idx]) |cur| {
            _ = sdl.SDL_SetCursor(cur);
            self.active_cursor = shape;
        }
    }

    /// Reads the OS clipboard as an owned UTF-8 slice (`null` if empty or unavailable).
    pub fn getClipboardText(_: *const DesktopWindow, allocator: std.mem.Allocator) !?[]u8 {
        const raw = sdl.SDL_GetClipboardText() orelse return null;
        defer sdl.SDL_free(@ptrCast(raw));
        const slice = std.mem.span(raw);
        if (slice.len == 0) return null;
        return try allocator.dupe(u8, slice);
    }

    /// Writes UTF-8 `text` to the OS clipboard (truncated at the first embedded NUL byte by SDL).
    pub fn setClipboardText(_: *const DesktopWindow, allocator: std.mem.Allocator, text: []const u8) !bool {
        const z = try allocator.dupeSentinel(u8, text, 0);
        defer allocator.free(z);
        return sdl.SDL_SetClipboardText(z.ptr);
    }

    /// True while the window is hidden, minimized, or fully occluded.
    pub fn isOccluded(self: *const DesktopWindow) bool {
        return sdl.SDL_GetWindowFlags(self.window) & (sdl.SDL_WINDOW_HIDDEN | sdl.SDL_WINDOW_MINIMIZED | sdl.SDL_WINDOW_OCCLUDED) != 0;
    }

    /// Presents the frame. While `isOccluded()`, skips the vsync swap (which can block for long
    /// stretches on hidden or locked macOS windows) and waits up to one 60 Hz frame for the next
    /// event instead, so the loop keeps pumping agents, stays paced, and wakes early on input or
    /// `pushWakeEvent`.
    pub fn swapBuffers(self: *DesktopWindow) void {
        if (self.isOccluded()) {
            _ = sdl.SDL_WaitEventTimeout(null, 16);
        } else _ = sdl.SDL_GL_SwapWindow(self.window);
    }

    /// Sets the minimum logical size of the window's client area (`0` removes the
    /// limit on that axis). Returns `false` if SDL rejects the request (call
    /// `sdl.SDL_GetError()` for details). Any resulting resize is delivered via
    /// the normal `.resize` event.
    pub fn setMinimumSize(self: *DesktopWindow, min_w: i32, min_h: i32) bool {
        return sdl.SDL_SetWindowMinimumSize(self.window, min_w, min_h);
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
        const got = if (timeout_ms == 0) sdl.SDL_PollEvent(&raw) else if (timeout_ms < 0) sdl.SDL_WaitEvent(&raw) else sdl.SDL_WaitEventTimeout(&raw, timeout_ms);
        return if (got) self.translate(&raw) else null;
    }

    pub fn pollEvent(self: *DesktopWindow) ?host.Event {
        return self.nextEvent(0);
    }

    fn translate(self: *DesktopWindow, ev: *const sdl.SDL_Event) ?host.Event {
        return switch (ev.type) {
            sdl.SDL_EVENT_QUIT, sdl.SDL_EVENT_WINDOW_CLOSE_REQUESTED => .quit,
            sdl.SDL_EVENT_WINDOW_RESIZED, sdl.SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED => blk: {
                self.refreshSizes();
                break :blk .{ .resize = .{ .logical_w = self.logical_w, .logical_h = self.logical_h, .fb_w = self.fb_w, .fb_h = self.fb_h, .dpr = self.dpr } };
            },
            sdl.SDL_EVENT_WINDOW_FOCUS_GAINED => .{ .window_focus = .{ .focused = true } },
            sdl.SDL_EVENT_WINDOW_FOCUS_LOST => .{ .window_focus = .{ .focused = false } },
            sdl.SDL_EVENT_MOUSE_MOTION => blk: {
                self.last_mouse_x = ev.motion.x;
                self.last_mouse_y = ev.motion.y;
                break :blk .{ .pointer_move = .{ .x = ev.motion.x, .y = ev.motion.y, .dx = ev.motion.xrel, .dy = ev.motion.yrel } };
            },
            sdl.SDL_EVENT_MOUSE_BUTTON_DOWN => self.translateButton(ev, true),
            sdl.SDL_EVENT_MOUSE_BUTTON_UP => self.translateButton(ev, false),
            sdl.SDL_EVENT_MOUSE_WHEEL => self.translateWheel(ev, mapMods(sdl.SDL_GetModState())),
            sdl.SDL_EVENT_KEY_DOWN => .{ .key_down = .{ .key = mapKey(ev.key.key), .repeat = ev.key.repeat, .mods = mapMods(ev.key.mod) } },
            sdl.SDL_EVENT_KEY_UP => .{ .key_up = .{ .key = mapKey(ev.key.key), .mods = mapMods(ev.key.mod) } },
            sdl.SDL_EVENT_TEXT_EDITING => self.translateTextEditing(ev),
            sdl.SDL_EVENT_TEXT_INPUT => self.translateTextInput(ev),
            sdl.SDL_EVENT_DROP_FILE => self.translateDrop(ev),
            else => null,
        };
    }

    fn translateButton(_: *DesktopWindow, ev: *const sdl.SDL_Event, down: bool) ?host.Event {
        const button = mapButton(ev.button.button) orelse return null;
        const mods = mapMods(sdl.SDL_GetModState());
        return if (down)
            .{ .pointer_down = .{ .x = ev.button.x, .y = ev.button.y, .button = button, .mods = mods } }
        else
            .{ .pointer_up = .{ .x = ev.button.x, .y = ev.button.y, .button = button, .mods = mods } };
    }

    fn translateWheel(self: *DesktopWindow, ev: *const sdl.SDL_Event, mods: host.Modifiers) host.Event {
        self.last_mouse_x = ev.wheel.mouse_x;
        self.last_mouse_y = ev.wheel.mouse_y;
        return .{ .wheel = .{
            .x = ev.wheel.mouse_x,
            .y = ev.wheel.mouse_y,
            .dx = ev.wheel.x,
            .dy = ev.wheel.y,
            .mods = mods,
        } };
    }

    fn translateTextInput(self: *DesktopWindow, ev: *const sdl.SDL_Event) ?host.Event {
        const ptr = ev.text.text orelse return null;
        const copied = copyUtf8Floor(self.text_buf[0..], std.mem.span(ptr));
        return .{ .text_input = .{ .text = copied } };
    }

    fn translateTextEditing(self: *DesktopWindow, ev: *const sdl.SDL_Event) host.Event {
        const src = if (ev.edit.text) |ptr| std.mem.span(ptr) else "";
        const copied = copyUtf8Floor(self.text_buf[0..], src);
        return .{ .text_editing = .{ .text = copied, .start = ev.edit.start, .length = ev.edit.length } };
    }

    fn translateDrop(self: *DesktopWindow, ev: *const sdl.SDL_Event) ?host.Event {
        const ptr = ev.drop.data orelse return null;
        const s = std.mem.span(ptr);
        if (s.len > self.drop_buf.len) {
            std.log.warn("SDL_EVENT_DROP_FILE path exceeds {d} bytes; dropping event", .{self.drop_buf.len});
            return null;
        }
        @memcpy(self.drop_buf[0..s.len], s);
        return .{ .file_drop = .{ .path = self.drop_buf[0..s.len], .x = ev.drop.x, .y = ev.drop.y } };
    }
};

/// Copies `src` into `dst`, flooring a truncated copy to a UTF-8 codepoint boundary.
fn copyUtf8Floor(dst: []u8, src: []const u8) []const u8 {
    const n = utf8FloorLen(src, dst.len);
    @memcpy(dst[0..n], src[0..n]);
    return dst[0..n];
}

fn utf8FloorLen(src: []const u8, max_len: usize) usize {
    var n = @min(src.len, max_len);
    while (n > 0 and n < src.len and (src[n] & 0xC0) == 0x80) n -= 1;
    return n;
}

/// Event type registered by the first `DesktopWindow.init`, so wakes never alias app-registered events.
var wake_event_type = std.atomic.Value(u32).init(0);

/// Thread-safe: wakes a `DesktopWindow.nextEvent` wait from any thread (it then returns `null`, as on
/// timeout). Pass it to `kiln_agent.socket.Waker.start` so agent traffic wakes an idle host loop.
/// App event filters (`SDL_SetEventFilter`) must let unknown event types through.
pub fn pushWakeEvent() void {
    var ev: sdl.SDL_Event = .{ .padding = @splat(0) };
    ev.type = wake_event_type.load(.acquire);
    if (ev.type != 0) _ = sdl.SDL_PushEvent(&ev);
}

fn mapButton(b: u8) ?host.MouseButton {
    return switch (b) {
        sdl.SDL_BUTTON_LEFT => .left,
        sdl.SDL_BUTTON_MIDDLE => .middle,
        sdl.SDL_BUTTON_RIGHT => .right,
        sdl.SDL_BUTTON_X1 => .x1,
        sdl.SDL_BUTTON_X2 => .x2,
        else => null,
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
        sdl.SDLK_F1...sdl.SDLK_F12 => @fromBackingInt(@backingInt(host.Key.f1) + @as(u16, @intCast(k - sdl.SDLK_F1))),
        'a'...'z' => @fromBackingInt(@backingInt(host.Key.a) + @as(u16, @intCast(k - 'a'))),
        '0'...'9' => @fromBackingInt(@backingInt(host.Key.num0) + @as(u16, @intCast(k - '0'))),
        '-' => .minus,
        '=' => .equals,
        '[' => .left_bracket,
        ']' => .right_bracket,
        '\\' => .backslash,
        ';' => .semicolon,
        '\'' => .apostrophe,
        '`' => .grave,
        ',' => .comma,
        '.' => .period,
        '/' => .slash,
        sdl.SDLK_MEDIA_PLAY => .media_play,
        sdl.SDLK_MEDIA_PAUSE => .media_pause,
        sdl.SDLK_MEDIA_PLAY_PAUSE => .media_play_pause,
        sdl.SDLK_MEDIA_STOP => .media_stop,
        sdl.SDLK_MEDIA_REWIND => .media_rewind,
        sdl.SDLK_MEDIA_FAST_FORWARD => .media_fast_forward,
        sdl.SDLK_MEDIA_NEXT_TRACK => .media_next_track,
        sdl.SDLK_MEDIA_PREVIOUS_TRACK => .media_prev_track,
        sdl.SDLK_AC_BACK => .browser_back,
        else => .unknown,
    };
}

test "sdl3 event layout, key/button/mod mapping" {
    var ev: sdl.SDL_Event = .{ .key = std.mem.zeroInit(sdl.SDL_KeyboardEvent, .{
        .type = sdl.SDL_EVENT_KEY_DOWN,
        .key = sdl.SDLK_KP_ENTER,
        .mod = sdl.SDL_KMOD_LSHIFT | sdl.SDL_KMOD_RCTRL,
        .down = true,
        .repeat = true,
    }) };
    try std.testing.expectEqual(sdl.SDL_EVENT_KEY_DOWN, ev.type);
    try std.testing.expectEqual(host.Key.enter, mapKey(ev.key.key));
    try std.testing.expectEqual(host.Key.z, mapKey('z'));
    try std.testing.expectEqual(host.Key.num9, mapKey('9'));
    try std.testing.expectEqual(host.MouseButton.right, mapButton(sdl.SDL_BUTTON_RIGHT).?);
    try std.testing.expectEqual(host.MouseButton.x1, mapButton(sdl.SDL_BUTTON_X1).?);
    try std.testing.expectEqual(host.MouseButton.x2, mapButton(sdl.SDL_BUTTON_X2).?);
    try std.testing.expect(mapButton(0) == null);
    try std.testing.expect(mapButton(6) == null);
    const mods = mapMods(ev.key.mod);
    try std.testing.expect(mods.shift and mods.ctrl and !mods.alt and !mods.super);
    ev = .{ .motion = std.mem.zeroInit(sdl.SDL_MouseMotionEvent, .{ .type = sdl.SDL_EVENT_MOUSE_MOTION, .x = @as(f32, 12.5) }) };
    try std.testing.expectEqual(sdl.SDL_EVENT_MOUSE_MOTION, ev.common.type);
    try std.testing.expectEqual(@as(f32, 12.5), ev.motion.x);
    try std.testing.expectEqual(host.Key.f1, mapKey(sdl.SDLK_F1));
    try std.testing.expectEqual(host.Key.f12, mapKey(sdl.SDLK_F12));
    try std.testing.expectEqual(host.Key.slash, mapKey('/'));
    try std.testing.expectEqual(host.Key.media_play_pause, mapKey(sdl.SDLK_MEDIA_PLAY_PAUSE));
    try std.testing.expectEqual(host.Key.browser_back, mapKey(sdl.SDLK_AC_BACK));
}

test "sdl3 declares audio gain, clipboard, and window minimum size bindings without forcing link refs" {
    // Use `@hasDecl` for `extern "c"` symbols so ELF `.debug_info` in non-SDL test
    // binaries (`zig build test`) never emits undefined SDL3 symbol relocations.
    // Full-body Zig Sema coverage of every `DesktopWindow` method runs via the
    // compile-only `kiln-sdl3-sema-check` object step in `build.zig`.
    comptime {
        std.debug.assert(@hasDecl(sdl, "SDL_SetAudioStreamGain"));
        std.debug.assert(@hasDecl(sdl, "SDL_SetWindowMinimumSize"));
        std.debug.assert(@hasDecl(sdl, "SDL_GetClipboardText"));
        std.debug.assert(@hasDecl(sdl, "SDL_SetClipboardText"));
        std.debug.assert(@hasDecl(sdl, "SDL_SetTextInputArea"));
        std.debug.assert(@hasDecl(DesktopWindow, "getClipboardText"));
        std.debug.assert(@hasDecl(DesktopWindow, "setClipboardText"));
        std.debug.assert(@hasDecl(DesktopWindow, "setTextInputArea"));
        std.debug.assert(@TypeOf(pushWakeEvent) == fn () void and @TypeOf(DesktopWindow.isOccluded) == fn (*const DesktopWindow) bool);
        std.debug.assert(@TypeOf(DesktopWindow.setMinimumSize) == fn (*DesktopWindow, i32, i32) bool);
        std.debug.assert(@TypeOf(DesktopWindow.setTextInputArea) == fn (*DesktopWindow, i32, i32, i32, i32, i32) bool);
        const get_clip_fn = @typeInfo(@TypeOf(DesktopWindow.getClipboardText)).@"fn";
        std.debug.assert(get_clip_fn.param_types.len == 2);
        std.debug.assert(get_clip_fn.param_types[0].? == *const DesktopWindow);
        std.debug.assert(get_clip_fn.param_types[1].? == std.mem.Allocator);
        std.debug.assert(@typeInfo(get_clip_fn.return_type.?).error_union.payload == ?[]u8);
        const set_clip_fn = @typeInfo(@TypeOf(DesktopWindow.setClipboardText)).@"fn";
        std.debug.assert(set_clip_fn.param_types.len == 3);
        std.debug.assert(set_clip_fn.param_types[0].? == *const DesktopWindow);
        std.debug.assert(set_clip_fn.param_types[1].? == std.mem.Allocator);
        std.debug.assert(set_clip_fn.param_types[2].? == []const u8);
        std.debug.assert(@typeInfo(set_clip_fn.return_type.?).error_union.payload == bool);
    }
}

test "sdl3 wheel uses event mouse coords, UTF-8 floors text, rejects overlong drops, and maps IME preedit" {
    var win: DesktopWindow = undefined;
    win.last_mouse_x = 1;
    win.last_mouse_y = 2;
    win.text_buf = undefined;
    win.drop_buf = undefined;

    var wheel_ev: sdl.SDL_Event = .{ .wheel = std.mem.zeroInit(sdl.SDL_MouseWheelEvent, .{
        .type = sdl.SDL_EVENT_MOUSE_WHEEL,
        .x = 0.5,
        .y = -1.25,
        .mouse_x = 40.0,
        .mouse_y = 80.0,
    }) };
    const wheel = win.translateWheel(&wheel_ev, .{});
    try std.testing.expectEqual(@as(f32, 40.0), wheel.wheel.x);
    try std.testing.expectEqual(@as(f32, 80.0), wheel.wheel.y);
    try std.testing.expectEqual(@as(f32, 40.0), win.last_mouse_x);
    try std.testing.expectEqual(@as(f32, 80.0), win.last_mouse_y);

    const ascii = "hello";
    var text_ev: sdl.SDL_Event = .{ .text = std.mem.zeroInit(sdl.SDL_TextInputEvent, .{
        .type = sdl.SDL_EVENT_TEXT_INPUT,
        .text = ascii.ptr,
    }) };
    const typed = win.translateTextInput(&text_ev).?;
    try std.testing.expectEqualStrings("hello", typed.text_input.text);

    var long_utf8: [1026]u8 = undefined;
    @memset(long_utf8[0..1022], 'a');
    long_utf8[1022] = 0xE3; // start of U+306B; buffer ends mid-sequence
    long_utf8[1023] = 0x81;
    long_utf8[1024] = 0xAB;
    long_utf8[1025] = 0;
    var long_ev: sdl.SDL_Event = .{ .text = std.mem.zeroInit(sdl.SDL_TextInputEvent, .{
        .type = sdl.SDL_EVENT_TEXT_INPUT,
        .text = @as(?[*:0]const u8, @ptrCast(&long_utf8[0])),
    }) };
    const truncated = win.translateTextInput(&long_ev).?;
    try std.testing.expectEqual(@as(usize, 1022), truncated.text_input.text.len);
    try std.testing.expect(std.unicode.utf8ValidateSlice(truncated.text_input.text));

    const preedit = "かな";
    var edit_ev: sdl.SDL_Event = .{ .edit = std.mem.zeroInit(sdl.SDL_TextEditingEvent, .{
        .type = sdl.SDL_EVENT_TEXT_EDITING,
        .text = preedit.ptr,
        .start = 1,
        .length = 2,
    }) };
    const editing = win.translateTextEditing(&edit_ev);
    try std.testing.expectEqualStrings("かな", editing.text_editing.text);
    try std.testing.expectEqual(@as(i32, 1), editing.text_editing.start);
    try std.testing.expectEqual(@as(i32, 2), editing.text_editing.length);

    const short_path = "/tmp/drop.txt";
    var drop_ev: sdl.SDL_Event = .{ .drop = std.mem.zeroInit(sdl.SDL_DropEvent, .{
        .type = sdl.SDL_EVENT_DROP_FILE,
        .x = 3,
        .y = 4,
        .data = short_path.ptr,
    }) };
    const dropped = win.translateDrop(&drop_ev).?;
    try std.testing.expectEqualStrings("/tmp/drop.txt", dropped.file_drop.path);

    var long_path: [4098]u8 = undefined;
    @memset(&long_path, 'p');
    long_path[4097] = 0;
    var long_drop: sdl.SDL_Event = .{ .drop = std.mem.zeroInit(sdl.SDL_DropEvent, .{
        .type = sdl.SDL_EVENT_DROP_FILE,
        .data = @as(?[*:0]const u8, @ptrCast(&long_path[0])),
    }) };
    try std.testing.expect(win.translateDrop(&long_drop) == null);

    try std.testing.expectEqual(@as(usize, 1024), win.text_buf.len);
    try std.testing.expectEqual(@as(usize, 4096), win.drop_buf.len);
}
