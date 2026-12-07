//! Backend-agnostic desktop/mobile window host & input event definitions.
const std = @import("std");

pub const WindowConfig = struct {
    title: [:0]const u8 = "Kiln",
    width: i32 = 1280,
    height: i32 = 720,
    resizable: bool = true,
    high_dpi: bool = true,
    vsync: bool = true,
    transparent_framebuffer: bool = false,
};

pub const Modifiers = packed struct(u8) {
    shift: bool = false,
    ctrl: bool = false,
    alt: bool = false,
    super: bool = false,
    _pad: u4 = 0,
};

pub const MouseButton = enum(u8) {
    left = 0,
    middle = 1,
    right = 2,
};

pub const Key = enum(u16) {
    unknown = 0,
    escape,
    enter,
    space,
    tab,
    backspace,
    delete,
    left,
    right,
    up,
    down,
    home,
    end,
    page_up,
    page_down,
    a,
    b,
    c,
    d,
    e,
    f,
    g,
    h,
    i,
    j,
    k,
    l,
    m,
    n,
    o,
    p,
    q,
    r,
    s,
    t,
    u,
    v,
    w,
    x,
    y,
    z,
    num0,
    num1,
    num2,
    num3,
    num4,
    num5,
    num6,
    num7,
    num8,
    num9,

    pub fn fromName(name: []const u8) Key {
        if (std.ascii.eqlIgnoreCase(name, "escape") or std.ascii.eqlIgnoreCase(name, "esc")) return .escape;
        if (std.ascii.eqlIgnoreCase(name, "enter") or std.ascii.eqlIgnoreCase(name, "return")) return .enter;
        if (std.ascii.eqlIgnoreCase(name, "space") or std.mem.eql(u8, name, " ")) return .space;
        if (std.ascii.eqlIgnoreCase(name, "tab")) return .tab;
        if (std.ascii.eqlIgnoreCase(name, "backspace")) return .backspace;
        if (std.ascii.eqlIgnoreCase(name, "delete")) return .delete;
        if (std.ascii.eqlIgnoreCase(name, "left") or std.ascii.eqlIgnoreCase(name, "arrowleft")) return .left;
        if (std.ascii.eqlIgnoreCase(name, "right") or std.ascii.eqlIgnoreCase(name, "arrowright")) return .right;
        if (std.ascii.eqlIgnoreCase(name, "up") or std.ascii.eqlIgnoreCase(name, "arrowup")) return .up;
        if (std.ascii.eqlIgnoreCase(name, "down") or std.ascii.eqlIgnoreCase(name, "arrowdown")) return .down;
        if (name.len == 1) {
            const ch = std.ascii.toLower(name[0]);
            if (ch >= 'a' and ch <= 'z') return @fromBackingInt(@backingInt(Key.a) + (ch - 'a'));
            if (ch >= '0' and ch <= '9') return @fromBackingInt(@backingInt(Key.num0) + (ch - '0'));
        }
        return .unknown;
    }
};

pub const Event = union(enum) {
    quit,
    resize: struct { logical_w: f32, logical_h: f32, fb_w: i32, fb_h: i32, dpr: f32 },
    pointer_move: struct { x: f32, y: f32, dx: f32, dy: f32 },
    pointer_down: struct { x: f32, y: f32, button: MouseButton, mods: Modifiers },
    pointer_up: struct { x: f32, y: f32, button: MouseButton, mods: Modifiers },
    wheel: struct { x: f32, y: f32, dx: f32, dy: f32, mods: Modifiers },
    key_down: struct { key: Key, repeat: bool, mods: Modifiers },
    key_up: struct { key: Key, mods: Modifiers },
};
