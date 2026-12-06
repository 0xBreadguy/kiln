//! Patched Clay v0.14 wrapper with ABI-safe flat text-measure trampoline,
//! clean EGL-safe global context detach, and per-frame scratch arena.
const std = @import("std");
const format_mod = @import("kiln-core").layout.format;

pub const c = @cImport({
    @cInclude("clay.h");
});

pub const MeasureTextFn = *const fn (
    text: []const u8,
    font_id: u16,
    font_size: u16,
    letter_spacing: u16,
    user_data: ?*anyopaque,
) c.Clay_Dimensions;

const MeasureBridge = struct {
    func: MeasureTextFn,
    user_data: ?*anyopaque,
};

const KilnMeasureTextFlatFn = *const fn (
    chars: [*c]const u8,
    len: i32,
    font_id: u16,
    font_size: u16,
    letter_spacing: u16,
    user_data: ?*anyopaque,
    out_w: *f32,
    out_h: *f32,
) callconv(.C) void;

extern fn kiln_clay_set_measure_text_flat(fn_ptr: KilnMeasureTextFlatFn, user_data: ?*anyopaque) callconv(.C) void;
extern fn kiln_clay_release_context(ctx: ?*anyopaque) callconv(.C) void;
extern fn kiln_clay_element_count() callconv(.C) i32;

fn clayMeasureFlatAdapter(
    chars: [*c]const u8,
    len_i32: i32,
    font_id: u16,
    font_size: u16,
    letter_spacing: u16,
    user_data: ?*anyopaque,
    out_w: *f32,
    out_h: *f32,
) callconv(.C) void {
    const bridge: *const MeasureBridge = @ptrCast(@alignCast(user_data orelse {
        out_w.* = 0.0;
        out_h.* = 20.0;
        return;
    }));
    const len: usize = if (len_i32 > 0) @intCast(len_i32) else 0;
    const bytes: []const u8 = if (len > 0 and chars != null) chars[0..len] else "";
    const dims = bridge.func(bytes, font_id, font_size, letter_spacing, bridge.user_data);
    out_w.* = dims.width;
    out_h.* = dims.height;
}

var clay_error_logged: [16]std.atomic.Value(bool) = [_]std.atomic.Value(bool){std.atomic.Value(bool).init(false)} ** 16;
var clay_init_mutex: std.Thread.Mutex = .{};

fn clayErrorHandler(err: c.Clay_ErrorData) callconv(.C) void {
    const t: usize = @intCast(err.errorType);
    if (t < clay_error_logged.len and !clay_error_logged[t].swap(true, .acq_rel)) {
        const len: usize = if (err.errorText.length > 0) @intCast(err.errorText.length) else 0;
        const msg: []const u8 = if (len > 0 and err.errorText.chars != null) err.errorText.chars[0..len] else "";
        std.log.warn("Kiln Clay error {d}: {s}", .{ t, msg });
    }
}

pub const LayoutConfig = struct {
    width: f32 = 1920.0,
    height: f32 = 1080.0,
    max_elements: i32 = 2048,
};

pub const LayoutContext = struct {
    allocator: std.mem.Allocator,
    clay_mem: []u8,
    clay_ctx: *c.Clay_Context,
    measure_bridge: MeasureBridge,
    frame_arena: std.heap.ArenaAllocator,
    logical_w: f32,
    logical_h: f32,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: LayoutConfig,
        measure_fn: MeasureTextFn,
        measure_user_data: ?*anyopaque,
    ) !*LayoutContext {
        const self = try allocator.create(LayoutContext);
        errdefer allocator.destroy(self);

        // Serialize global Clay default-sizing globals during init; per-thread `_Thread_local`
        // `Clay__currentContext` isolates concurrent layout transactions afterwards.
        clay_init_mutex.lock();
        defer clay_init_mutex.unlock();

        // Detach any prior thread-local context before sizing the arena (EGL recreation safety).
        c.Clay_SetCurrentContext(null);
        c.Clay_SetMaxElementCount(cfg.max_elements);
        const min_mem: usize = @intCast(c.Clay_MinMemorySize());
        const clay_mem = try allocator.alloc(u8, min_mem);
        errdefer allocator.free(clay_mem);

        self.* = .{
            .allocator = allocator,
            .clay_mem = clay_mem,
            .clay_ctx = undefined,
            .measure_bridge = .{ .func = measure_fn, .user_data = measure_user_data },
            .frame_arena = std.heap.ArenaAllocator.init(allocator),
            .logical_w = @max(cfg.width, 1.0),
            .logical_h = @max(cfg.height, 1.0),
        };

        const arena = c.Clay_CreateArenaWithCapacityAndMemory(clay_mem.len, clay_mem.ptr);
        const ctx = c.Clay_Initialize(
            arena,
            .{ .width = self.logical_w, .height = self.logical_h },
            .{ .errorHandlerFunction = clayErrorHandler, .userData = null },
        ) orelse return error.ClayInitFailed;
        self.clay_ctx = ctx;

        kiln_clay_set_measure_text_flat(clayMeasureFlatAdapter, &self.measure_bridge);
        return self;
    }

    pub fn deinit(self: *LayoutContext) void {
        // Detach Clay's global context BEFORE freeing its arena.
        kiln_clay_release_context(self.clay_ctx);
        self.frame_arena.deinit();
        self.allocator.free(self.clay_mem);
        self.allocator.destroy(self);
    }

    pub fn makeCurrent(self: *LayoutContext) void {
        c.Clay_SetCurrentContext(self.clay_ctx);
    }

    pub fn setDimensions(self: *LayoutContext, width: f32, height: f32) void {
        self.logical_w = @max(width, 1.0);
        self.logical_h = @max(height, 1.0);
        self.makeCurrent();
        c.Clay_SetLayoutDimensions(.{ .width = self.logical_w, .height = self.logical_h });
    }

    pub fn setPointerState(self: *LayoutContext, x: f32, y: f32, down: bool) void {
        self.makeCurrent();
        c.Clay_SetPointerState(.{ .x = x, .y = y }, down);
    }

    pub fn beginLayout(self: *LayoutContext) void {
        _ = self.frame_arena.reset(.retain_capacity);
        self.makeCurrent();
        c.Clay_SetLayoutDimensions(.{ .width = self.logical_w, .height = self.logical_h });
        c.Clay_BeginLayout();
    }

    pub fn endLayout(self: *LayoutContext) c.Clay_RenderCommandArray {
        self.makeCurrent();
        return c.Clay_EndLayout();
    }

    pub fn elementCount(self: *LayoutContext) i32 {
        self.makeCurrent();
        return kiln_clay_element_count();
    }

    pub fn frameAllocator(self: *LayoutContext) std.mem.Allocator {
        return self.frame_arena.allocator();
    }

    pub fn fmt(self: *LayoutContext, comptime format: []const u8, args: anytype) []const u8 {
        return format_mod.allocPrint(self.frame_arena.allocator(), format, args);
    }

    pub fn dupeStr(self: *LayoutContext, s: []const u8) []const u8 {
        return self.frame_arena.allocator().dupe(u8, s) catch "";
    }

    pub fn allocCustom(self: *LayoutContext, value: anytype) ?*anyopaque {
        const T = @TypeOf(value);
        const ptr = self.frame_arena.allocator().create(T) catch return null;
        ptr.* = value;
        return ptr;
    }

    pub fn getElementData(self: *LayoutContext, elem_id: c.Clay_ElementId) c.Clay_ElementData {
        self.makeCurrent();
        return c.Clay_GetElementData(elem_id);
    }

    pub fn pointerOver(self: *LayoutContext, elem_id: c.Clay_ElementId) bool {
        self.makeCurrent();
        return c.Clay_PointerOver(elem_id);
    }
};

// -----------------------------------------------------------------------------
// Ergonomic Clay builders
// -----------------------------------------------------------------------------

pub fn clayString(s: []const u8) c.Clay_String {
    return .{
        .isStaticallyAllocated = false,
        .length = @intCast(s.len),
        .chars = if (s.len > 0) s.ptr else "",
    };
}

pub fn id(label: []const u8) c.Clay_ElementId {
    return c.Clay__HashString(clayString(label), 0, 0);
}

pub fn idIndexed(label: []const u8, index: u32) c.Clay_ElementId {
    return c.Clay__HashString(clayString(label), index, 0);
}

pub fn sizingFixed(v: f32) c.Clay_SizingAxis {
    return .{
        .size = .{ .minMax = .{ .min = v, .max = v } },
        .type = c.CLAY__SIZING_TYPE_FIXED,
    };
}

pub fn sizingGrow() c.Clay_SizingAxis {
    return .{
        .size = .{ .minMax = .{ .min = 0.0, .max = 0.0 } },
        .type = c.CLAY__SIZING_TYPE_GROW,
    };
}

pub fn sizingFit() c.Clay_SizingAxis {
    return .{
        .size = .{ .minMax = .{ .min = 0.0, .max = 0.0 } },
        .type = c.CLAY__SIZING_TYPE_FIT,
    };
}

pub fn sizingPercent(p: f32) c.Clay_SizingAxis {
    return .{
        .size = .{ .percent = p },
        .type = c.CLAY__SIZING_TYPE_PERCENT,
    };
}

pub fn cornerRadius(r: f32) c.Clay_CornerRadius {
    return .{ .topLeft = r, .topRight = r, .bottomLeft = r, .bottomRight = r };
}

pub fn borderAll(w: u16) c.Clay_BorderWidth {
    return .{ .left = w, .right = w, .top = w, .bottom = w, .betweenChildren = 0 };
}

pub fn paddingAll(p: u16) c.Clay_Padding {
    return .{ .left = p, .right = p, .top = p, .bottom = p };
}

pub fn rgba(r: f32, g: f32, b: f32, a: f32) c.Clay_Color {
    return .{ .r = r, .g = g, .b = b, .a = a };
}

pub fn openElement(decl: c.Clay_ElementDeclaration) void {
    var local = decl;
    c.Clay__OpenElement();
    c.Clay__ConfigureOpenElementPtr(&local);
}

pub fn closeElement() void {
    c.Clay__CloseElement();
}

pub fn text(content: []const u8, cfg: c.Clay_TextElementConfig) void {
    const stored = c.Clay__StoreTextElementConfig(cfg);
    c.Clay__OpenTextElement(clayString(content), stored);
}

test "LayoutContext init, layout, element lookup, and recreate detach cleanly" {
    const dummyMeasure = struct {
        fn call(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) c.Clay_Dimensions {
            return .{
                .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.5,
                .height = @floatFromInt(size),
            };
        }
    }.call;

    // Recreating twice tests the global context detach guardrail (no UAF in Clay_SetMaxElementCount).
    for (0..2) |_| {
        const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 1280, .height = 720 }, dummyMeasure, null);
        defer ctx.deinit();

        ctx.beginLayout();
        const root_id = id("root");
        const box_id = id("box");
        openElement(.{
            .id = root_id,
            .layout = .{
                .sizing = .{ .width = sizingGrow(), .height = sizingGrow() },
                .padding = paddingAll(16),
            },
        });
        openElement(.{
            .id = box_id,
            .layout = .{
                .sizing = .{ .width = sizingFixed(200), .height = sizingFixed(80) },
            },
            .backgroundColor = rgba(20, 20, 20, 255),
        });
        text("hello kiln", .{
            .textColor = rgba(255, 255, 255, 255),
            .fontId = 0,
            .fontSize = 18,
        });
        closeElement();
        closeElement();

        const cmds = ctx.endLayout();
        try std.testing.expect(cmds.length > 0);
        const data = ctx.getElementData(box_id);
        try std.testing.expect(data.found);
        try std.testing.expectApproxEqAbs(@as(f32, 16.0), data.boundingBox.x, 0.5);
        try std.testing.expectApproxEqAbs(@as(f32, 200.0), data.boundingBox.width, 0.5);
    }
}

test "LayoutContext supports concurrent multi-threaded layout sessions via thread-local Clay context" {
    const Worker = struct {
        fn run(tid: usize, failed: *std.atomic.Value(bool)) void {
            const dummyMeasure = struct {
                fn call(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) c.Clay_Dimensions {
                    return .{
                        .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.5,
                        .height = @floatFromInt(size),
                    };
                }
            }.call;

            const w: f32 = 800.0 + @as(f32, @floatFromInt(tid)) * 100.0;
            const ctx = LayoutContext.init(std.heap.c_allocator, .{ .width = w, .height = 600.0, .max_elements = 256 }, dummyMeasure, null) catch {
                failed.store(true, .release);
                return;
            };
            defer ctx.deinit();

            const box_w: f32 = 100.0 + @as(f32, @floatFromInt(tid)) * 37.0;
            for (0..32) |_| {
                ctx.beginLayout();
                openElement(.{
                    .id = id("root"),
                    .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .padding = paddingAll(10) },
                });
                openElement(.{
                    .id = id("probe"),
                    .layout = .{ .sizing = .{ .width = sizingFixed(box_w), .height = sizingFixed(40) } },
                });
                closeElement();
                closeElement();
                const cmds = ctx.endLayout();
                const data = ctx.getElementData(id("probe"));
                if (cmds.length < 0 or !data.found or @abs(data.boundingBox.width - box_w) > 0.5) {
                    failed.store(true, .release);
                    return;
                }
            }
        }
    };

    var failed = std.atomic.Value(bool).init(false);
    var threads: [4]std.Thread = undefined;
    for (0..4) |i| {
        threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ i, &failed });
    }
    for (threads) |t| t.join();
    try std.testing.expect(!failed.load(.acquire));
}
