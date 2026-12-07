//! Backend-agnostic desktop/mobile window host & input event definitions.
const std = @import("std");

/// A host-owned readiness source. Wait at most timeout_ms, returning true to resume the host loop.
pub const WakeSource = struct {
    ctx: *anyopaque,
    wait: *const fn (ctx: *anyopaque, timeout_ms: i32) bool,
};

pub const WindowConfig = struct {
    title: [:0]const u8 = "Kiln",
    width: i32 = 1280,
    height: i32 = 720,
    /// Minimum logical window width (`0` = no limit; negative values are rejected by SDL).
    /// If larger than `width`, the window is grown to satisfy the minimum.
    min_width: i32 = 0,
    /// Minimum logical window height (`0` = no limit; negative values are rejected by SDL).
    /// If larger than `height`, the window is grown to satisfy the minimum.
    min_height: i32 = 0,
    resizable: bool = true,
    high_dpi: bool = true,
    vsync: bool = true,
    transparent_framebuffer: bool = false,
};

/// Provenance of an input event or semantic action so consumers can distinguish
/// interactive human edits from automated agent or programmatic mutations.
pub const InputSource = enum(u8) {
    user = 0,
    agent = 1,
    programmatic = 2,
};

/// Standard pointer cursor hints for desktop hosts.
pub const CursorShape = enum(u8) {
    default = 0,
    pointer = 1,
    text = 2,
    ew_resize = 3,
    ns_resize = 4,
    grab = 5,
    crosshair = 6,
    not_allowed = 7,
};

pub const Modifiers = packed struct(u8) {
    shift: bool = false,
    ctrl: bool = false,
    alt: bool = false,
    super: bool = false,
    _pad: u4 = 0,

    pub fn any(self: Modifiers) bool {
        return self.shift or self.ctrl or self.alt or self.super;
    }

    pub fn eql(a: Modifiers, b: Modifiers) bool {
        return a.shift == b.shift and a.ctrl == b.ctrl and a.alt == b.alt and a.super == b.super;
    }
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
    f1,
    f2,
    f3,
    f4,
    f5,
    f6,
    f7,
    f8,
    f9,
    f10,
    f11,
    f12,
    minus,
    equals,
    left_bracket,
    right_bracket,
    backslash,
    semicolon,
    apostrophe,
    grave,
    comma,
    period,
    slash,
    media_play,
    media_pause,
    media_play_pause,
    media_stop,
    media_rewind,
    media_fast_forward,
    media_next_track,
    media_prev_track,
    browser_back,

    pub fn fromName(raw: []const u8) Key {
        const name = std.mem.trim(u8, raw, " \t");
        if (name.len == 0) return if (std.mem.eql(u8, raw, " ")) .space else .unknown;
        if (std.ascii.eqlIgnoreCase(name, "escape") or std.ascii.eqlIgnoreCase(name, "esc")) return .escape;
        if (std.ascii.eqlIgnoreCase(name, "enter") or std.ascii.eqlIgnoreCase(name, "return")) return .enter;
        if (std.ascii.eqlIgnoreCase(name, "space")) return .space;
        if (std.ascii.eqlIgnoreCase(name, "tab")) return .tab;
        if (std.ascii.eqlIgnoreCase(name, "backspace")) return .backspace;
        if (std.ascii.eqlIgnoreCase(name, "delete") or std.ascii.eqlIgnoreCase(name, "del")) return .delete;
        if (std.ascii.eqlIgnoreCase(name, "left") or std.ascii.eqlIgnoreCase(name, "arrowleft")) return .left;
        if (std.ascii.eqlIgnoreCase(name, "right") or std.ascii.eqlIgnoreCase(name, "arrowright")) return .right;
        if (std.ascii.eqlIgnoreCase(name, "up") or std.ascii.eqlIgnoreCase(name, "arrowup")) return .up;
        if (std.ascii.eqlIgnoreCase(name, "down") or std.ascii.eqlIgnoreCase(name, "arrowdown")) return .down;
        if (std.ascii.eqlIgnoreCase(name, "home")) return .home;
        if (std.ascii.eqlIgnoreCase(name, "end")) return .end;
        if (std.ascii.eqlIgnoreCase(name, "page_up") or std.ascii.eqlIgnoreCase(name, "pageup") or std.ascii.eqlIgnoreCase(name, "pgup")) return .page_up;
        if (std.ascii.eqlIgnoreCase(name, "page_down") or std.ascii.eqlIgnoreCase(name, "pagedown") or std.ascii.eqlIgnoreCase(name, "pgdn")) return .page_down;
        if (std.ascii.eqlIgnoreCase(name, "minus") or std.ascii.eqlIgnoreCase(name, "dash")) return .minus;
        if (std.ascii.eqlIgnoreCase(name, "equals") or std.ascii.eqlIgnoreCase(name, "equal") or std.ascii.eqlIgnoreCase(name, "plus")) return .equals;
        if (std.ascii.eqlIgnoreCase(name, "left_bracket") or std.ascii.eqlIgnoreCase(name, "bracketleft")) return .left_bracket;
        if (std.ascii.eqlIgnoreCase(name, "right_bracket") or std.ascii.eqlIgnoreCase(name, "bracketright")) return .right_bracket;
        if (std.ascii.eqlIgnoreCase(name, "backslash")) return .backslash;
        if (std.ascii.eqlIgnoreCase(name, "semicolon")) return .semicolon;
        if (std.ascii.eqlIgnoreCase(name, "apostrophe") or std.ascii.eqlIgnoreCase(name, "quote")) return .apostrophe;
        if (std.ascii.eqlIgnoreCase(name, "grave") or std.ascii.eqlIgnoreCase(name, "backtick")) return .grave;
        if (std.ascii.eqlIgnoreCase(name, "comma")) return .comma;
        if (std.ascii.eqlIgnoreCase(name, "period") or std.ascii.eqlIgnoreCase(name, "dot")) return .period;
        if (std.ascii.eqlIgnoreCase(name, "slash")) return .slash;
        if (std.ascii.eqlIgnoreCase(name, "media_play")) return .media_play;
        if (std.ascii.eqlIgnoreCase(name, "media_pause")) return .media_pause;
        if (std.ascii.eqlIgnoreCase(name, "media_play_pause") or std.ascii.eqlIgnoreCase(name, "play_pause") or std.ascii.eqlIgnoreCase(name, "mediaplaypause")) return .media_play_pause;
        if (std.ascii.eqlIgnoreCase(name, "media_stop")) return .media_stop;
        if (std.ascii.eqlIgnoreCase(name, "media_rewind") or std.ascii.eqlIgnoreCase(name, "rewind")) return .media_rewind;
        if (std.ascii.eqlIgnoreCase(name, "media_fast_forward") or std.ascii.eqlIgnoreCase(name, "fast_forward") or std.ascii.eqlIgnoreCase(name, "media_ff")) return .media_fast_forward;
        if (std.ascii.eqlIgnoreCase(name, "media_next_track") or std.ascii.eqlIgnoreCase(name, "media_next")) return .media_next_track;
        if (std.ascii.eqlIgnoreCase(name, "media_prev_track") or std.ascii.eqlIgnoreCase(name, "media_previous_track") or std.ascii.eqlIgnoreCase(name, "media_prev")) return .media_prev_track;
        if (std.ascii.eqlIgnoreCase(name, "browser_back") or std.ascii.eqlIgnoreCase(name, "back")) return .browser_back;

        if ((name[0] == 'f' or name[0] == 'F') and name.len >= 2 and name.len <= 3) {
            const num = std.fmt.parseUnsigned(u8, name[1..], 10) catch 0;
            if (num >= 1 and num <= 12) return @fromBackingInt(@backingInt(Key.f1) + (num - 1));
        }

        if (name.len == 1) {
            const ch = std.ascii.toLower(name[0]);
            if (ch >= 'a' and ch <= 'z') return @fromBackingInt(@backingInt(Key.a) + (ch - 'a'));
            if (ch >= '0' and ch <= '9') return @fromBackingInt(@backingInt(Key.num0) + (ch - '0'));
            return switch (name[0]) {
                '-' => .minus,
                '=', '+' => .equals,
                '[' => .left_bracket,
                ']' => .right_bracket,
                '\\' => .backslash,
                ';' => .semicolon,
                '\'' => .apostrophe,
                '`' => .grave,
                ',' => .comma,
                '.' => .period,
                '/' => .slash,
                else => .unknown,
            };
        }
        return .unknown;
    }
};

/// Parsed key + modifier chord (e.g. `"ctrl+shift+k"`, `"cmd+z"`, `"Space"`, `"+"`).
pub const KeyShortcut = struct {
    key: Key = .unknown,
    mods: Modifiers = .{},

    pub fn parse(raw: []const u8) KeyShortcut {
        if (std.mem.eql(u8, raw, " ")) return .{ .key = .space };
        const trimmed = std.mem.trim(u8, raw, " \t");
        if (trimmed.len == 0) return .{};
        if (std.mem.eql(u8, trimmed, "+")) return .{ .key = .equals, .mods = .{ .shift = true } };

        var out: KeyShortcut = .{};
        var rest = trimmed;
        while (std.mem.findScalar(u8, rest, '+')) |plus_idx| {
            const tok = std.mem.trim(u8, rest[0..plus_idx], " \t");
            const tail = rest[plus_idx + 1 ..];
            if (tail.len == 0) {
                // Trailing `+` means the literal `+` key (e.g. `"ctrl++"`).
                if (applyModifier(&out.mods, tok)) {
                    out.key = .equals;
                    return out;
                }
                break;
            }
            if (!applyModifier(&out.mods, tok)) {
                return .{ .key = Key.fromName(trimmed) };
            }
            rest = tail;
        }
        out.key = Key.fromName(rest);
        return out;
    }

    fn applyModifier(mods: *Modifiers, tok: []const u8) bool {
        if (std.ascii.eqlIgnoreCase(tok, "ctrl") or std.ascii.eqlIgnoreCase(tok, "control")) {
            mods.ctrl = true;
            return true;
        }
        if (std.ascii.eqlIgnoreCase(tok, "shift")) {
            mods.shift = true;
            return true;
        }
        if (std.ascii.eqlIgnoreCase(tok, "alt") or std.ascii.eqlIgnoreCase(tok, "option") or std.ascii.eqlIgnoreCase(tok, "opt")) {
            mods.alt = true;
            return true;
        }
        if (std.ascii.eqlIgnoreCase(tok, "super") or std.ascii.eqlIgnoreCase(tok, "cmd") or std.ascii.eqlIgnoreCase(tok, "command") or std.ascii.eqlIgnoreCase(tok, "meta") or std.ascii.eqlIgnoreCase(tok, "gui")) {
            mods.super = true;
            return true;
        }
        return false;
    }
};

pub const Event = union(enum) {
    quit,
    resize: struct { logical_w: f32, logical_h: f32, fb_w: i32, fb_h: i32, dpr: f32 },
    window_focus: struct { focused: bool },
    pointer_move: struct { x: f32, y: f32, dx: f32, dy: f32, source: InputSource = .user },
    pointer_down: struct { x: f32, y: f32, button: MouseButton, mods: Modifiers, source: InputSource = .user },
    pointer_up: struct { x: f32, y: f32, button: MouseButton, mods: Modifiers, source: InputSource = .user },
    wheel: struct { x: f32, y: f32, dx: f32, dy: f32, mods: Modifiers, source: InputSource = .user },
    key_down: struct { key: Key, repeat: bool, mods: Modifiers, source: InputSource = .user },
    key_up: struct { key: Key, mods: Modifiers, source: InputSource = .user },
    /// UTF-8 text entry (from IME / keyboard text input or agent `text` action).
    text_input: struct { text: []const u8, source: InputSource = .user },
    /// Clipboard or agent paste payload.
    paste: struct { text: []const u8, source: InputSource = .user },
    /// File path dropped onto the window (logical coordinates when provided by the host).
    file_drop: struct { path: []const u8, x: f32 = 0, y: f32 = 0 },
};

test "Key.fromName covers navigation, function, punctuation, and media keys" {
    try std.testing.expectEqual(Key.home, Key.fromName("Home"));
    try std.testing.expectEqual(Key.end, Key.fromName("end"));
    try std.testing.expectEqual(Key.page_up, Key.fromName("PageUp"));
    try std.testing.expectEqual(Key.page_down, Key.fromName("page_down"));
    try std.testing.expectEqual(Key.f1, Key.fromName("F1"));
    try std.testing.expectEqual(Key.f12, Key.fromName("f12"));
    try std.testing.expectEqual(Key.unknown, Key.fromName("f13"));
    try std.testing.expectEqual(Key.space, Key.fromName(" "));
    try std.testing.expectEqual(Key.minus, Key.fromName("-"));
    try std.testing.expectEqual(Key.slash, Key.fromName("/"));
    try std.testing.expectEqual(Key.left_bracket, Key.fromName("["));
    try std.testing.expectEqual(Key.media_play_pause, Key.fromName("media_play_pause"));
    try std.testing.expectEqual(Key.media_rewind, Key.fromName("rewind"));
    try std.testing.expectEqual(Key.media_fast_forward, Key.fromName("fast_forward"));
    try std.testing.expectEqual(Key.browser_back, Key.fromName("browser_back"));
}

test "KeyShortcut.parse extracts modifier chords and handles literal plus" {
    const s1 = KeyShortcut.parse("ctrl+shift+k");
    try std.testing.expectEqual(Key.k, s1.key);
    try std.testing.expect(s1.mods.ctrl and s1.mods.shift and !s1.mods.alt and !s1.mods.super);

    const s2 = KeyShortcut.parse("cmd+alt+Enter");
    try std.testing.expectEqual(Key.enter, s2.key);
    try std.testing.expect(s2.mods.super and s2.mods.alt and !s2.mods.ctrl and !s2.mods.shift);

    const s3 = KeyShortcut.parse("ctrl++");
    try std.testing.expectEqual(Key.equals, s3.key);
    try std.testing.expect(s3.mods.ctrl);

    const s4 = KeyShortcut.parse(" ");
    try std.testing.expectEqual(Key.space, s4.key);
    try std.testing.expect(!s4.mods.any());
}

test "WindowConfig defaults are backwards-compatible with unconstrained min size" {
    const cfg: WindowConfig = .{};
    try std.testing.expectEqualStrings("Kiln", cfg.title);
    try std.testing.expectEqual(@as(i32, 1280), cfg.width);
    try std.testing.expectEqual(@as(i32, 720), cfg.height);
    try std.testing.expectEqual(@as(i32, 0), cfg.min_width);
    try std.testing.expectEqual(@as(i32, 0), cfg.min_height);
    try std.testing.expect(cfg.resizable);
    try std.testing.expect(cfg.high_dpi);
    try std.testing.expect(cfg.vsync);
    try std.testing.expect(!cfg.transparent_framebuffer);
}
