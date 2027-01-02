//! Patched Clay v0.14 wrapper with ABI-safe flat text-measure trampoline,
//! clean EGL-safe global context detach, and per-frame scratch arena.
const std = @import("std");
const format_mod = @import("kiln-core").layout.format;

pub const c = struct {
    pub const Clay_String = extern struct { isStaticallyAllocated: bool = false, length: i32 = 0, chars: [*c]const u8 = null };
    pub const Clay_StringSlice = extern struct { length: i32 = 0, chars: [*c]const u8 = null, baseChars: [*c]const u8 = null };
    pub const Clay_Context = opaque {};
    pub const Clay_Arena = extern struct { nextAllocation: usize = 0, capacity: usize = 0, memory: [*c]u8 = null };
    pub const Clay_Dimensions = extern struct { width: f32 = 0, height: f32 = 0 };
    pub const Clay_Vector2 = extern struct { x: f32 = 0, y: f32 = 0 };
    pub const Clay_Color = extern struct { r: f32 = 0, g: f32 = 0, b: f32 = 0, a: f32 = 0 };
    pub const Clay_BoundingBox = extern struct { x: f32 = 0, y: f32 = 0, width: f32 = 0, height: f32 = 0 };
    pub const Clay_ElementId = extern struct { id: u32 = 0, offset: u32 = 0, baseId: u32 = 0, stringId: Clay_String = .{} };
    pub const Clay_ElementIdArray = extern struct { capacity: i32 = 0, length: i32 = 0, internalArray: [*c]Clay_ElementId = null };
    pub const Clay_CornerRadius = extern struct { topLeft: f32 = 0, topRight: f32 = 0, bottomLeft: f32 = 0, bottomRight: f32 = 0 };
    pub const Clay_LayoutDirection = u8;
    pub const CLAY_LEFT_TO_RIGHT: Clay_LayoutDirection = 0;
    pub const CLAY_TOP_TO_BOTTOM: Clay_LayoutDirection = 1;
    pub const Clay_LayoutAlignmentX = u8;
    pub const CLAY_ALIGN_X_LEFT: Clay_LayoutAlignmentX = 0;
    pub const CLAY_ALIGN_X_RIGHT: Clay_LayoutAlignmentX = 1;
    pub const CLAY_ALIGN_X_CENTER: Clay_LayoutAlignmentX = 2;
    pub const Clay_LayoutAlignmentY = u8;
    pub const CLAY_ALIGN_Y_TOP: Clay_LayoutAlignmentY = 0;
    pub const CLAY_ALIGN_Y_BOTTOM: Clay_LayoutAlignmentY = 1;
    pub const CLAY_ALIGN_Y_CENTER: Clay_LayoutAlignmentY = 2;
    pub const Clay__SizingType = u8;
    pub const CLAY__SIZING_TYPE_FIT: Clay__SizingType = 0;
    pub const CLAY__SIZING_TYPE_GROW: Clay__SizingType = 1;
    pub const CLAY__SIZING_TYPE_PERCENT: Clay__SizingType = 2;
    pub const CLAY__SIZING_TYPE_FIXED: Clay__SizingType = 3;
    pub const Clay_ChildAlignment = extern struct { x: Clay_LayoutAlignmentX = CLAY_ALIGN_X_LEFT, y: Clay_LayoutAlignmentY = CLAY_ALIGN_Y_TOP };
    pub const Clay_SizingMinMax = extern struct { min: f32 = 0, max: f32 = 0 };
    pub const Clay_SizingAxis = extern struct {
        size: extern union { minMax: Clay_SizingMinMax, percent: f32 } = .{ .minMax = .{} },
        type: Clay__SizingType = CLAY__SIZING_TYPE_FIT,
    };
    pub const Clay_Sizing = extern struct { width: Clay_SizingAxis = .{}, height: Clay_SizingAxis = .{} };
    pub const Clay_Padding = extern struct { left: u16 = 0, right: u16 = 0, top: u16 = 0, bottom: u16 = 0 };
    pub const Clay_LayoutConfig = extern struct {
        sizing: Clay_Sizing = .{},
        padding: Clay_Padding = .{},
        childGap: u16 = 0,
        childAlignment: Clay_ChildAlignment = .{},
        layoutDirection: Clay_LayoutDirection = CLAY_LEFT_TO_RIGHT,
    };
    pub extern "c" var CLAY_LAYOUT_DEFAULT: Clay_LayoutConfig;
    pub const Clay_TextElementConfigWrapMode = u8;
    pub const CLAY_TEXT_WRAP_WORDS: Clay_TextElementConfigWrapMode = 0;
    pub const CLAY_TEXT_WRAP_NEWLINES: Clay_TextElementConfigWrapMode = 1;
    pub const CLAY_TEXT_WRAP_NONE: Clay_TextElementConfigWrapMode = 2;
    pub const Clay_TextAlignment = u8;
    pub const CLAY_TEXT_ALIGN_LEFT: Clay_TextAlignment = 0;
    pub const CLAY_TEXT_ALIGN_CENTER: Clay_TextAlignment = 1;
    pub const CLAY_TEXT_ALIGN_RIGHT: Clay_TextAlignment = 2;
    pub const Clay_TextElementConfig = extern struct {
        userData: ?*anyopaque = null,
        textColor: Clay_Color = .{},
        fontId: u16 = 0,
        fontSize: u16 = 0,
        letterSpacing: u16 = 0,
        lineHeight: u16 = 0,
        wrapMode: Clay_TextElementConfigWrapMode = CLAY_TEXT_WRAP_WORDS,
        textAlignment: Clay_TextAlignment = CLAY_TEXT_ALIGN_LEFT,
    };
    pub const Clay_AspectRatioElementConfig = extern struct { aspectRatio: f32 = 0 };
    pub const Clay_ImageElementConfig = extern struct { imageData: ?*anyopaque = null };
    pub const Clay_FloatingAttachPointType = u8;
    pub const CLAY_ATTACH_POINT_LEFT_TOP: Clay_FloatingAttachPointType = 0;
    pub const CLAY_ATTACH_POINT_LEFT_CENTER: Clay_FloatingAttachPointType = 1;
    pub const CLAY_ATTACH_POINT_LEFT_BOTTOM: Clay_FloatingAttachPointType = 2;
    pub const CLAY_ATTACH_POINT_CENTER_TOP: Clay_FloatingAttachPointType = 3;
    pub const CLAY_ATTACH_POINT_CENTER_CENTER: Clay_FloatingAttachPointType = 4;
    pub const CLAY_ATTACH_POINT_CENTER_BOTTOM: Clay_FloatingAttachPointType = 5;
    pub const CLAY_ATTACH_POINT_RIGHT_TOP: Clay_FloatingAttachPointType = 6;
    pub const CLAY_ATTACH_POINT_RIGHT_CENTER: Clay_FloatingAttachPointType = 7;
    pub const CLAY_ATTACH_POINT_RIGHT_BOTTOM: Clay_FloatingAttachPointType = 8;
    pub const Clay_FloatingAttachPoints = extern struct { element: Clay_FloatingAttachPointType = CLAY_ATTACH_POINT_LEFT_TOP, parent: Clay_FloatingAttachPointType = CLAY_ATTACH_POINT_LEFT_TOP };
    pub const Clay_PointerCaptureMode = u8;
    pub const CLAY_POINTER_CAPTURE_MODE_CAPTURE: Clay_PointerCaptureMode = 0;
    pub const CLAY_POINTER_CAPTURE_MODE_PASSTHROUGH: Clay_PointerCaptureMode = 1;
    pub const Clay_FloatingAttachToElement = u8;
    pub const CLAY_ATTACH_TO_NONE: Clay_FloatingAttachToElement = 0;
    pub const CLAY_ATTACH_TO_PARENT: Clay_FloatingAttachToElement = 1;
    pub const CLAY_ATTACH_TO_ELEMENT_WITH_ID: Clay_FloatingAttachToElement = 2;
    pub const CLAY_ATTACH_TO_ROOT: Clay_FloatingAttachToElement = 3;
    pub const Clay_FloatingClipToElement = u8;
    pub const CLAY_CLIP_TO_NONE: Clay_FloatingClipToElement = 0;
    pub const CLAY_CLIP_TO_ATTACHED_PARENT: Clay_FloatingClipToElement = 1;
    pub const Clay_FloatingElementConfig = extern struct {
        offset: Clay_Vector2 = .{},
        expand: Clay_Dimensions = .{},
        parentId: u32 = 0,
        zIndex: i16 = 0,
        attachPoints: Clay_FloatingAttachPoints = .{},
        pointerCaptureMode: Clay_PointerCaptureMode = CLAY_POINTER_CAPTURE_MODE_CAPTURE,
        attachTo: Clay_FloatingAttachToElement = CLAY_ATTACH_TO_NONE,
        clipTo: Clay_FloatingClipToElement = CLAY_CLIP_TO_NONE,
    };
    pub const Clay_CustomElementConfig = extern struct { customData: ?*anyopaque = null };
    pub const Clay_ClipElementConfig = extern struct { horizontal: bool = false, vertical: bool = false, childOffset: Clay_Vector2 = .{} };
    pub const Clay_BorderWidth = extern struct { left: u16 = 0, right: u16 = 0, top: u16 = 0, bottom: u16 = 0, betweenChildren: u16 = 0 };
    pub const Clay_BorderElementConfig = extern struct { color: Clay_Color = .{}, width: Clay_BorderWidth = .{} };
    pub const Clay_TextRenderData = extern struct {
        stringContents: Clay_StringSlice = .{},
        textColor: Clay_Color = .{},
        fontId: u16 = 0,
        fontSize: u16 = 0,
        letterSpacing: u16 = 0,
        lineHeight: u16 = 0,
    };
    pub const Clay_RectangleRenderData = extern struct { backgroundColor: Clay_Color = .{}, cornerRadius: Clay_CornerRadius = .{} };
    pub const Clay_ImageRenderData = extern struct { backgroundColor: Clay_Color = .{}, cornerRadius: Clay_CornerRadius = .{}, imageData: ?*anyopaque = null };
    pub const Clay_CustomRenderData = extern struct { backgroundColor: Clay_Color = .{}, cornerRadius: Clay_CornerRadius = .{}, customData: ?*anyopaque = null };
    pub const Clay_ClipRenderData = extern struct { horizontal: bool = false, vertical: bool = false };
    pub const Clay_ScrollRenderData = Clay_ClipRenderData;
    pub const Clay_BorderRenderData = extern struct { color: Clay_Color = .{}, cornerRadius: Clay_CornerRadius = .{}, width: Clay_BorderWidth = .{} };
    pub const Clay_RenderData = extern union {
        rectangle: Clay_RectangleRenderData,
        text: Clay_TextRenderData,
        image: Clay_ImageRenderData,
        custom: Clay_CustomRenderData,
        border: Clay_BorderRenderData,
        clip: Clay_ClipRenderData,
    };
    pub const Clay_ScrollContainerData = extern struct {
        scrollPosition: [*c]Clay_Vector2 = null,
        scrollContainerDimensions: Clay_Dimensions = .{},
        contentDimensions: Clay_Dimensions = .{},
        config: Clay_ClipElementConfig = .{},
        found: bool = false,
    };
    pub const Clay_ElementData = extern struct { boundingBox: Clay_BoundingBox = .{}, found: bool = false };
    pub const Clay_RenderCommandType = u8;
    pub const CLAY_RENDER_COMMAND_TYPE_NONE: Clay_RenderCommandType = 0;
    pub const CLAY_RENDER_COMMAND_TYPE_RECTANGLE: Clay_RenderCommandType = 1;
    pub const CLAY_RENDER_COMMAND_TYPE_BORDER: Clay_RenderCommandType = 2;
    pub const CLAY_RENDER_COMMAND_TYPE_TEXT: Clay_RenderCommandType = 3;
    pub const CLAY_RENDER_COMMAND_TYPE_IMAGE: Clay_RenderCommandType = 4;
    pub const CLAY_RENDER_COMMAND_TYPE_SCISSOR_START: Clay_RenderCommandType = 5;
    pub const CLAY_RENDER_COMMAND_TYPE_SCISSOR_END: Clay_RenderCommandType = 6;
    pub const CLAY_RENDER_COMMAND_TYPE_CUSTOM: Clay_RenderCommandType = 7;
    pub const Clay_RenderCommand = extern struct {
        boundingBox: Clay_BoundingBox = .{},
        renderData: Clay_RenderData = std.mem.zeroes(Clay_RenderData),
        userData: ?*anyopaque = null,
        id: u32 = 0,
        zIndex: i16 = 0,
        commandType: Clay_RenderCommandType = CLAY_RENDER_COMMAND_TYPE_NONE,
    };
    pub const Clay_RenderCommandArray = extern struct { capacity: i32 = 0, length: i32 = 0, internalArray: [*c]Clay_RenderCommand = null };
    pub const Clay_PointerDataInteractionState = u8;
    pub const CLAY_POINTER_DATA_PRESSED_THIS_FRAME: Clay_PointerDataInteractionState = 0;
    pub const CLAY_POINTER_DATA_PRESSED: Clay_PointerDataInteractionState = 1;
    pub const CLAY_POINTER_DATA_RELEASED_THIS_FRAME: Clay_PointerDataInteractionState = 2;
    pub const CLAY_POINTER_DATA_RELEASED: Clay_PointerDataInteractionState = 3;
    pub const Clay_PointerData = extern struct { position: Clay_Vector2 = .{}, state: Clay_PointerDataInteractionState = CLAY_POINTER_DATA_PRESSED_THIS_FRAME };
    pub const Clay_ElementDeclaration = extern struct {
        id: Clay_ElementId = .{},
        layout: Clay_LayoutConfig = .{},
        backgroundColor: Clay_Color = .{},
        cornerRadius: Clay_CornerRadius = .{},
        aspectRatio: Clay_AspectRatioElementConfig = .{},
        image: Clay_ImageElementConfig = .{},
        floating: Clay_FloatingElementConfig = .{},
        custom: Clay_CustomElementConfig = .{},
        clip: Clay_ClipElementConfig = .{},
        border: Clay_BorderElementConfig = .{},
        userData: ?*anyopaque = null,
    };
    pub const Clay_ErrorType = u8;
    pub const CLAY_ERROR_TYPE_TEXT_MEASUREMENT_FUNCTION_NOT_PROVIDED: Clay_ErrorType = 0;
    pub const CLAY_ERROR_TYPE_ARENA_CAPACITY_EXCEEDED: Clay_ErrorType = 1;
    pub const CLAY_ERROR_TYPE_ELEMENTS_CAPACITY_EXCEEDED: Clay_ErrorType = 2;
    pub const CLAY_ERROR_TYPE_TEXT_MEASUREMENT_CAPACITY_EXCEEDED: Clay_ErrorType = 3;
    pub const CLAY_ERROR_TYPE_DUPLICATE_ID: Clay_ErrorType = 4;
    pub const CLAY_ERROR_TYPE_FLOATING_CONTAINER_PARENT_NOT_FOUND: Clay_ErrorType = 5;
    pub const CLAY_ERROR_TYPE_PERCENTAGE_OVER_1: Clay_ErrorType = 6;
    pub const CLAY_ERROR_TYPE_INTERNAL_ERROR: Clay_ErrorType = 7;
    pub const Clay_ErrorData = extern struct { errorType: Clay_ErrorType = CLAY_ERROR_TYPE_TEXT_MEASUREMENT_FUNCTION_NOT_PROVIDED, errorText: Clay_String = .{}, userData: ?*anyopaque = null };
    pub const Clay_ErrorHandler = extern struct { errorHandlerFunction: ?*const fn (errorText: Clay_ErrorData) callconv(.c) void = null, userData: ?*anyopaque = null };
    pub extern "c" fn Clay_MinMemorySize() u32;
    pub extern "c" fn Clay_CreateArenaWithCapacityAndMemory(capacity: usize, memory: ?*anyopaque) Clay_Arena;
    pub extern "c" fn Clay_SetPointerState(position: Clay_Vector2, pointerDown: bool) void;
    pub extern "c" fn Clay_Initialize(arena: Clay_Arena, layoutDimensions: Clay_Dimensions, errorHandler: Clay_ErrorHandler) ?*Clay_Context;
    pub extern "c" fn Clay_GetCurrentContext() ?*Clay_Context;
    pub extern "c" fn Clay_SetCurrentContext(context: ?*Clay_Context) void;
    pub extern "c" fn Clay_UpdateScrollContainers(enableDragScrolling: bool, scrollDelta: Clay_Vector2, deltaTime: f32) void;
    pub extern "c" fn Clay_GetScrollOffset() Clay_Vector2;
    pub extern "c" fn Clay_SetLayoutDimensions(dimensions: Clay_Dimensions) void;
    pub extern "c" fn Clay_BeginLayout() void;
    pub extern "c" fn Clay_EndLayout() Clay_RenderCommandArray;
    pub extern "c" fn Clay_GetElementId(idString: Clay_String) Clay_ElementId;
    pub extern "c" fn Clay_GetElementIdWithIndex(idString: Clay_String, index: u32) Clay_ElementId;
    pub extern "c" fn Clay_GetElementData(id: Clay_ElementId) Clay_ElementData;
    pub extern "c" fn Clay_Hovered() bool;
    pub extern "c" fn Clay_OnHover(onHoverFunction: ?*const fn (elementId: Clay_ElementId, pointerData: Clay_PointerData, userData: isize) callconv(.c) void, userData: isize) void;
    pub extern "c" fn Clay_PointerOver(elementId: Clay_ElementId) bool;
    pub extern "c" fn Clay_GetPointerOverIds() Clay_ElementIdArray;
    pub extern "c" fn Clay_GetScrollContainerData(id: Clay_ElementId) Clay_ScrollContainerData;
    pub extern "c" fn Clay_SetMeasureTextFunction(measureTextFunction: ?*const fn (text: Clay_StringSlice, config: [*c]Clay_TextElementConfig, userData: ?*anyopaque) callconv(.c) Clay_Dimensions, userData: ?*anyopaque) void;
    pub extern "c" fn Clay_SetQueryScrollOffsetFunction(queryScrollOffsetFunction: ?*const fn (elementId: u32, userData: ?*anyopaque) callconv(.c) Clay_Vector2, userData: ?*anyopaque) void;
    pub extern "c" fn Clay_RenderCommandArray_Get(array: [*c]Clay_RenderCommandArray, index: i32) [*c]Clay_RenderCommand;
    pub extern "c" fn Clay_SetDebugModeEnabled(enabled: bool) void;
    pub extern "c" fn Clay_IsDebugModeEnabled() bool;
    pub extern "c" fn Clay_SetCullingEnabled(enabled: bool) void;
    pub extern "c" fn Clay_GetMaxElementCount() i32;
    pub extern "c" fn Clay_SetMaxElementCount(maxElementCount: i32) void;
    pub extern "c" fn Clay_GetMaxMeasureTextCacheWordCount() i32;
    pub extern "c" fn Clay_SetMaxMeasureTextCacheWordCount(maxMeasureTextCacheWordCount: i32) void;
    pub extern "c" fn Clay_ResetMeasureTextCache() void;
    pub extern "c" fn Clay__OpenElement() void;
    pub extern "c" fn Clay__ConfigureOpenElement(config: Clay_ElementDeclaration) void;
    pub extern "c" fn Clay__ConfigureOpenElementPtr(config: *const Clay_ElementDeclaration) void;
    pub extern "c" fn Clay__CloseElement() void;
    pub extern "c" fn Clay__HashString(key: Clay_String, offset: u32, seed: u32) Clay_ElementId;
    pub extern "c" fn Clay__OpenTextElement(text: Clay_String, textConfig: [*c]Clay_TextElementConfig) void;
    pub extern "c" fn Clay__StoreTextElementConfig(config: Clay_TextElementConfig) [*c]Clay_TextElementConfig;
    pub extern "c" fn Clay__GetParentElementId() u32;
    pub extern "c" var Clay__debugViewHighlightColor: Clay_Color;
    pub extern "c" var Clay__debugViewWidth: u32;
};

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
) callconv(.c) void;

extern fn kiln_clay_set_measure_text_flat(fn_ptr: KilnMeasureTextFlatFn, user_data: ?*anyopaque) callconv(.c) void;
extern fn kiln_clay_release_context(ctx: ?*anyopaque) callconv(.c) void;
extern fn kiln_clay_element_count() callconv(.c) i32;
extern fn kiln_clay_layout_overflowed() callconv(.c) bool;
extern fn kiln_clay_element_index(elem_id: u32) callconv(.c) i32;
extern fn kiln_clay_fill_paint_ranks(out_ids: [*]u32, out_ranks: [*]u32, capacity: i32) callconv(.c) i32;
extern fn kiln_clay_fill_parents(out_parents: [*]u32, capacity: i32) callconv(.c) i32;
extern fn kiln_clay_point_hits_element(elem_id: u32, x: f32, y: f32) callconv(.c) bool;
extern fn kiln_clay_point_hits_element_ex(elem_id: u32, x: f32, y: f32, check_target_clip: bool) callconv(.c) bool;
extern fn kiln_clay_fill_command_groups(
    cmds: [*]const c.Clay_RenderCommand,
    cmd_count: i32,
    tag_ids: [*]const u32,
    tag_groups: [*]const u8,
    tag_count: i32,
    scratch_parents: [*]u32,
    scratch_elem_groups: [*]u8,
    elem_cap: i32,
    scratch_map_keys: [*]u32,
    scratch_map_vals: [*]u8,
    map_cap: i32,
    out_cmd_groups: [*]u8,
) callconv(.c) i32;
extern fn kiln_clay_resolve_element_box(
    elem_id: u32,
    out_x: *f32,
    out_y: *f32,
    out_w: *f32,
    out_h: *f32,
    out_clip_x: *f32,
    out_clip_y: *f32,
    out_clip_w: *f32,
    out_clip_h: *f32,
) callconv(.c) bool;

pub const ResolvedBox = struct {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    clip_x: f32,
    clip_y: f32,
    clip_w: f32,
    clip_h: f32,
};

const KilnClayAbiSizes = extern struct {
    element_declaration: usize = 0,
    render_command: usize = 0,
    render_command_array: usize = 0,
    element_data: usize = 0,
    text_element_config: usize = 0,
    layout_config: usize = 0,
    render_data: usize = 0,
    error_data: usize = 0,
    arena: usize = 0,
    string: usize = 0,
    off_decl_user_data: usize = 0,
    off_cmd_type: usize = 0,
    off_string_chars: usize = 0,
    off_err_text: usize = 0,
};
extern fn kiln_clay_abi_sizes(out: *KilnClayAbiSizes) callconv(.c) void;

fn clayMeasureFlatAdapter(
    chars: [*c]const u8,
    len_i32: i32,
    font_id: u16,
    font_size: u16,
    letter_spacing: u16,
    user_data: ?*anyopaque,
    out_w: *f32,
    out_h: *f32,
) callconv(.c) void {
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

var clay_error_logged: [16]std.atomic.Value(bool) = @splat(std.atomic.Value(bool).init(false));
// TLS-free atomic spinlock: Android bionic < API 29 cannot load shared libs with PT_TLS.
var clay_init_mutex: struct {
    state: std.atomic.Value(u32) = .init(0),
    fn lock(m: *@This()) void {
        while (m.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }
    fn unlock(m: *@This()) void {
        m.state.store(0, .release);
    }
} = .{};

fn clayErrorHandler(err: c.Clay_ErrorData) callconv(.c) void {
    if (err.userData) |data| {
        const ctx: *LayoutContext = @ptrCast(@alignCast(data));
        ctx.last_error_type = err.errorType;
        switch (err.errorType) {
            c.CLAY_ERROR_TYPE_ARENA_CAPACITY_EXCEEDED,
            c.CLAY_ERROR_TYPE_ELEMENTS_CAPACITY_EXCEEDED,
            c.CLAY_ERROR_TYPE_TEXT_MEASUREMENT_CAPACITY_EXCEEDED,
            c.CLAY_ERROR_TYPE_DUPLICATE_ID,
            c.CLAY_ERROR_TYPE_INTERNAL_ERROR,
            => ctx.layout_truncated = true,
            else => {},
        }
    }
    const t: usize = @intCast(err.errorType);
    if (t < clay_error_logged.len and !clay_error_logged[t].swap(true, .acq_rel)) {
        const len: usize = if (err.errorText.length > 0) @intCast(err.errorText.length) else 0;
        const msg: []const u8 = if (len > 0 and err.errorText.chars != null) err.errorText.chars[0..len] else "";
        std.log.warn("Kiln Clay error {d}: {s}", .{ t, msg });
    }
}

/// Minimum Clay layout element capacity: `Clay_SetMaxElementCount(n)` sets
/// `maxMeasureTextCacheWordCount = n * 2`, and `Clay__MeasureTextCached` (`deps/clay.h`)
/// indexes buckets via `id % (maxMeasureTextCacheWordCount / 32)`, which divides by zero for `n < 16`.
pub const MIN_LAYOUT_ELEMENTS: i32 = 16;
/// Upper bound on Clay layout element capacity (~187 MiB arena on 64-bit), keeping
/// `Clay_SetMaxElementCount()` (`maxElementCount * 2` in `i32`), `Clay__Array_Allocate_Arena()`
/// (`capacity * itemSize` in `u32`), and `Clay_MinMemorySize()` (`u32` return) overflow-free.
pub const MAX_LAYOUT_ELEMENTS: i32 = 262_144;

pub fn validateMaxElements(max_elements: i32) !void {
    if (max_elements < MIN_LAYOUT_ELEMENTS or max_elements > MAX_LAYOUT_ELEMENTS) {
        return error.InvalidMaxElements;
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
    layout_truncated: bool = false,
    last_error_type: ?c.Clay_ErrorType = null,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: LayoutConfig,
        measure_fn: MeasureTextFn,
        measure_user_data: ?*anyopaque,
    ) !*LayoutContext {
        try validateMaxElements(cfg.max_elements);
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
            .{ .errorHandlerFunction = clayErrorHandler, .userData = self },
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
        self.layout_truncated = false;
        self.last_error_type = null;
        _ = self.frame_arena.reset(.retain_capacity);
        self.makeCurrent();
        c.Clay_SetLayoutDimensions(.{ .width = self.logical_w, .height = self.logical_h });
        c.Clay_BeginLayout();
    }

    pub fn endLayout(self: *LayoutContext) c.Clay_RenderCommandArray {
        self.makeCurrent();
        return c.Clay_EndLayout();
    }

    /// True if Clay hit a capacity limit or internal error since beginLayout().
    pub fn isTruncated(self: *LayoutContext) bool {
        self.makeCurrent();
        return self.layout_truncated or kiln_clay_layout_overflowed();
    }

    /// Most recent Clay error in this frame, including non-truncating diagnostics.
    pub fn lastError(self: *const LayoutContext) ?c.Clay_ErrorType {
        return self.last_error_type;
    }

    pub fn elementCount(self: *LayoutContext) i32 {
        self.makeCurrent();
        return kiln_clay_element_count();
    }

    pub fn maxElements(self: *LayoutContext) i32 {
        self.makeCurrent();
        return c.Clay_GetMaxElementCount();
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

    /// Resolves `elem_id` from the most recent completed layout pass together with its
    /// active scissor axes intersected with the logical viewport.
    /// Returns `null` if `elem_id` was not declared in the current layout frame.
    pub fn resolveElementBox(self: *LayoutContext, elem_id: c.Clay_ElementId) ?ResolvedBox {
        self.makeCurrent();
        var box: ResolvedBox = undefined;
        if (!kiln_clay_resolve_element_box(
            elem_id.id,
            &box.x,
            &box.y,
            &box.w,
            &box.h,
            &box.clip_x,
            &box.clip_y,
            &box.clip_w,
            &box.clip_h,
        )) return null;
        return box;
    }

    pub fn pointerOver(self: *LayoutContext, elem_id: c.Clay_ElementId) bool {
        self.makeCurrent();
        return c.Clay_PointerOver(elem_id);
    }

    /// Returns the 0-based Clay `layoutElements` index for `elem_id` in the most recent
    /// completed layout pass, or `null` if absent.
    pub fn elementIndex(self: *LayoutContext, elem_id: u32) ?usize {
        if (elem_id == 0) return null;
        self.makeCurrent();
        const idx = kiln_clay_element_index(elem_id);
        return if (idx >= 0) @intCast(idx) else null;
    }

    /// Fills `out_ids` and `out_ranks` with 1-based pre-order Clay paint ranks across all
    /// `zIndex`-sorted tree roots. Returns the number of elements written.
    pub fn fillPaintRanks(self: *LayoutContext, out_ids: []u32, out_ranks: []u32) usize {
        const cap = @min(out_ids.len, out_ranks.len);
        if (cap == 0) return 0;
        self.makeCurrent();
        const cap_i32: i32 = @intCast(@min(cap, @as(usize, std.math.maxInt(i32))));
        const written = kiln_clay_fill_paint_ranks(out_ids.ptr, out_ranks.ptr, cap_i32);
        return if (written > 0) @intCast(written) else 0;
    }

    /// Fills `out_parents` with each Clay element's parent index in `layoutElements`
    /// (`std.math.maxInt(u32)` for top-level roots), following child lists and floating
    /// attach targets. Returns the number of elements written.
    pub fn fillElementParents(self: *LayoutContext, out_parents: []u32) usize {
        if (out_parents.len == 0) return 0;
        self.makeCurrent();
        const cap_i32: i32 = @intCast(@min(out_parents.len, @as(usize, std.math.maxInt(i32))));
        const written = kiln_clay_fill_parents(out_parents.ptr, cap_i32);
        return if (written > 0) @intCast(written) else 0;
    }

    /// Read-only z-ordered Clay hit test: returns true iff logical `(x, y)` hits `elem_id`
    /// (respecting enclosing clip rects) without being intercepted by any higher
    /// `CLAY_POINTER_CAPTURE_MODE_CAPTURE` floating root. Does not mutate Clay pointer state.
    pub fn pointHitsElement(self: *LayoutContext, elem_id: u32, x: f32, y: f32) bool {
        if (elem_id == 0) return false;
        self.makeCurrent();
        return kiln_clay_point_hits_element(elem_id, x, y);
    }

    /// Variant of `pointHitsElement` that still rejects points intercepted by any higher
    /// `CLAY_POINTER_CAPTURE_MODE_CAPTURE` floating root, but skips Clay's own static clip
    /// check on `elem_id` for callers that already validated an effective (e.g. group-moved) clip.
    pub fn pointHitsElementWithEffectiveClip(self: *LayoutContext, elem_id: u32, x: f32, y: f32) bool {
        if (elem_id == 0) return false;
        self.makeCurrent();
        return kiln_clay_point_hits_element_ex(elem_id, x, y, false);
    }
};

/// Element count of the current thread's active Clay context (0 when none is current).
pub fn currentElementCount() usize {
    const count = kiln_clay_element_count();
    return if (count > 0) @intCast(count) else 0;
}

/// Propagates `tag_ids`/`tag_groups` through the current Clay context's element tree into
/// `out_cmd_groups` when `cmds` is that context's live render-command array. Returns the
/// number of entries written, `0` when `cmds` is synthetic or no tag matched, or `-1` when
/// caller scratch buffers need to grow.
pub fn fillCommandGroups(
    cmds: []const c.Clay_RenderCommand,
    tag_ids: []const u32,
    tag_groups: []const u8,
    scratch_parents: []u32,
    scratch_elem_groups: []u8,
    scratch_map_keys: []u32,
    scratch_map_vals: []u8,
    out_cmd_groups: []u8,
) i32 {
    if (cmds.len == 0 or tag_ids.len == 0 or tag_ids.len != tag_groups.len or out_cmd_groups.len < cmds.len) return 0;
    const elem_cap = @min(scratch_parents.len, scratch_elem_groups.len);
    const map_cap = @min(scratch_map_keys.len, scratch_map_vals.len);
    if (elem_cap == 0 or map_cap == 0) return -1;
    return kiln_clay_fill_command_groups(
        cmds.ptr,
        @intCast(@min(cmds.len, @as(usize, std.math.maxInt(i32)))),
        tag_ids.ptr,
        tag_groups.ptr,
        @intCast(@min(tag_ids.len, @as(usize, std.math.maxInt(i32)))),
        scratch_parents.ptr,
        scratch_elem_groups.ptr,
        @intCast(@min(elem_cap, @as(usize, std.math.maxInt(i32)))),
        scratch_map_keys.ptr,
        scratch_map_vals.ptr,
        @intCast(@min(map_cap, @as(usize, std.math.maxInt(i32)))),
        out_cmd_groups.ptr,
    );
}

// -----------------------------------------------------------------------------
// Ergonomic Clay builders
// -----------------------------------------------------------------------------

pub fn clayString(s: []const u8) c.Clay_String {
    return .{ .isStaticallyAllocated = false, .length = @intCast(s.len), .chars = if (s.len > 0) s.ptr else "" };
}

pub fn id(label: []const u8) c.Clay_ElementId {
    return c.Clay__HashString(clayString(label), 0, 0);
}

pub fn idIndexed(label: []const u8, index: u32) c.Clay_ElementId {
    return c.Clay__HashString(clayString(label), index, 0);
}

pub fn sizingFixed(v: f32) c.Clay_SizingAxis {
    return .{ .size = .{ .minMax = .{ .min = v, .max = v } }, .type = c.CLAY__SIZING_TYPE_FIXED };
}

pub fn sizingGrow() c.Clay_SizingAxis {
    return .{ .size = .{ .minMax = .{ .min = 0.0, .max = 0.0 } }, .type = c.CLAY__SIZING_TYPE_GROW };
}

pub fn sizingFit() c.Clay_SizingAxis {
    return .{ .size = .{ .minMax = .{ .min = 0.0, .max = 0.0 } }, .type = c.CLAY__SIZING_TYPE_FIT };
}

pub fn sizingPercent(p: f32) c.Clay_SizingAxis {
    return .{ .size = .{ .percent = p }, .type = c.CLAY__SIZING_TYPE_PERCENT };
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

fn testMeasure(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) c.Clay_Dimensions {
    return .{ .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.5, .height = @floatFromInt(size) };
}

test "LayoutContext init, layout, element lookup, and recreate detach cleanly" {
    // Recreating twice tests the global context detach guardrail (no UAF in Clay_SetMaxElementCount).
    for (0..2) |_| {
        const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 1280, .height = 720 }, testMeasure, null);
        defer ctx.deinit();

        ctx.beginLayout();
        const box_id = id("box");
        openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .padding = paddingAll(16) } });
        openElement(.{ .id = box_id, .layout = .{ .sizing = .{ .width = sizingFixed(200), .height = sizingFixed(80) } }, .backgroundColor = rgba(20, 20, 20, 255) });
        text("hello kiln", .{ .textColor = rgba(255, 255, 255, 255), .fontId = 0, .fontSize = 18 });
        closeElement();
        closeElement();

        try std.testing.expect(ctx.endLayout().length > 0);
        const data = ctx.getElementData(box_id);
        try std.testing.expect(data.found);
        try std.testing.expectApproxEqAbs(@as(f32, 16.0), data.boundingBox.x, 0.5);
        try std.testing.expectApproxEqAbs(@as(f32, 200.0), data.boundingBox.width, 0.5);
    }
}

test "clip containers shrink below their childGap total on the clipped axis" {
    // 100 rows * 20 px + 99 gaps * 8 px overflow the 300 px window; the vertical scroll list must
    // still fit its parent. Unpatched v0.14 counted the gaps as minimum height (792 px).
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasure, null);
    defer ctx.deinit();

    ctx.beginLayout();
    const list_id = id("list");
    openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .layoutDirection = c.CLAY_TOP_TO_BOTTOM } });
    openElement(.{ .id = list_id, .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .childGap = 8, .layoutDirection = c.CLAY_TOP_TO_BOTTOM }, .clip = .{ .vertical = true } });
    for (0..100) |i| {
        openElement(.{ .id = idIndexed("row", @intCast(i)), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingFixed(20) } } });
        closeElement();
    }
    closeElement();
    closeElement();
    _ = ctx.endLayout();

    const data = ctx.getElementData(list_id);
    try std.testing.expect(data.found);
    try std.testing.expectApproxEqAbs(@as(f32, 300.0), data.boundingBox.height, 0.5);
}

test "floating elements with percent sizing size from their attach parent" {
    // Unpatched v0.14 collapsed PERCENT floating roots to 0x0 via the minMax clamp.
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasure, null);
    defer ctx.deinit();

    ctx.beginLayout();
    const modal_id = id("modal");
    openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() } } });
    openElement(.{ .id = modal_id, .layout = .{ .sizing = .{ .width = sizingPercent(0.5), .height = sizingPercent(0.25) } }, .floating = .{ .attachTo = c.CLAY_ATTACH_TO_PARENT } });
    closeElement();
    closeElement();
    _ = ctx.endLayout();

    const data = ctx.getElementData(modal_id);
    try std.testing.expect(data.found);
    try std.testing.expectApproxEqAbs(@as(f32, 200.0), data.boundingBox.width, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 75.0), data.boundingBox.height, 0.5);
}

test "attached floating trees inherit only the nearest scissor and its enabled axis" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasure, null);
    defer ctx.deinit();

    for ([_]bool{ true, false }) |horizontal| {
        ctx.beginLayout();
        openElement(.{
            .id = id("outer"),
            .layout = .{ .sizing = .{ .width = sizingFixed(40), .height = sizingFixed(40) } },
            .clip = .{ .horizontal = true, .vertical = true },
        });
        openElement(.{
            .id = id("inner"),
            .layout = .{ .sizing = .{ .width = sizingFixed(120), .height = sizingFixed(120) } },
            .clip = .{ .horizontal = horizontal, .vertical = !horizontal },
        });
        const size = c.Clay_Sizing{ .width = sizingFixed(160), .height = sizingFixed(160) };
        openElement(.{
            .id = id("popup"),
            .layout = .{ .sizing = size },
            .floating = .{ .attachTo = c.CLAY_ATTACH_TO_PARENT, .clipTo = c.CLAY_CLIP_TO_ATTACHED_PARENT, .zIndex = 5 },
        });
        openElement(.{ .id = id("content"), .layout = .{ .sizing = size }, .backgroundColor = rgba(10, 20, 30, 255) });
        for (0..4) |_| closeElement();
        const commands = ctx.endLayout();
        var starts: usize = 0;
        for (commands.internalArray[0..@intCast(commands.length)]) |cmd| {
            if (cmd.zIndex != 5 or cmd.commandType != c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START) continue;
            starts += 1;
            try std.testing.expectEqual(horizontal, cmd.renderData.clip.horizontal);
            try std.testing.expectEqual(!horizontal, cmd.renderData.clip.vertical);
            try std.testing.expectEqual(@as(f32, 120), cmd.boundingBox.width);
        }
        try std.testing.expectEqual(1, starts);
        for ([_]c.Clay_ElementId{ id("popup"), id("content") }) |target| {
            const box = ctx.resolveElementBox(target).?;
            try std.testing.expectEqual(@as(f32, if (horizontal) 120 else 400), box.clip_w);
            try std.testing.expectEqual(@as(f32, if (horizontal) 300 else 120), box.clip_h);
            try std.testing.expect(ctx.pointHitsElement(target.id, 90, 90));
            try std.testing.expectEqual(horizontal, ctx.pointHitsElement(target.id, 90, 140));
            try std.testing.expectEqual(!horizontal, ctx.pointHitsElement(target.id, 140, 90));
            // Clay_SetPointerState / pointerOver must match the single-axis clip too.
            ctx.setPointerState(90, 140, false);
            try std.testing.expectEqual(horizontal, ctx.pointerOver(target));
            ctx.setPointerState(140, 90, false);
            try std.testing.expectEqual(!horizontal, ctx.pointerOver(target));
        }
    }
}

test "negative-zIndex floating root moving ancestor uses the exact emitted scissor box" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 300 }, testMeasure, null);
    defer ctx.deinit();
    for ([_]u16{ 10, 120 }) |pad_left| {
        ctx.beginLayout();
        openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .padding = .{ .left = pad_left } } });
        openElement(.{
            .id = id("anc"),
            .layout = .{ .sizing = .{ .width = sizingFixed(80), .height = sizingFixed(80) } },
            .clip = .{ .horizontal = true, .vertical = true },
        });
        openElement(.{
            .id = id("neg"),
            .layout = .{ .sizing = .{ .width = sizingFixed(160), .height = sizingFixed(40) } },
            .floating = .{ .attachTo = c.CLAY_ATTACH_TO_PARENT, .clipTo = c.CLAY_CLIP_TO_ATTACHED_PARENT, .zIndex = -1 },
        });
        closeElement();
        closeElement();
        closeElement();
        const cmds = ctx.endLayout();
        var emitted_x: ?f32 = null;
        for (cmds.internalArray[0..@intCast(cmds.length)]) |cmd| {
            if (cmd.zIndex == -1 and cmd.commandType == c.CLAY_RENDER_COMMAND_TYPE_SCISSOR_START) {
                emitted_x = cmd.boundingBox.x;
                break;
            }
        }
        const resolved = ctx.resolveElementBox(id("neg")).?;
        try std.testing.expectEqual(emitted_x.?, resolved.clip_x);
    }
}

test "clip walk reaches the outermost of 64 nested containers" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{}, testMeasure, null);
    defer ctx.deinit();
    ctx.beginLayout();
    for (0..64) |i| {
        openElement(.{
            .id = idIndexed("panel", @intCast(i)),
            .layout = .{ .sizing = .{ .width = sizingFixed(if (i == 0) 30 else 100), .height = sizingFixed(100) } },
            .clip = .{ .horizontal = true },
        });
    }
    const target = id("deep");
    openElement(.{ .id = target, .layout = .{ .sizing = .{ .width = sizingFixed(100), .height = sizingFixed(100) } } });
    for (0..65) |_| closeElement();
    _ = ctx.endLayout();
    try std.testing.expect(!ctx.isTruncated());
    try std.testing.expectEqual(@as(f32, 30), ctx.resolveElementBox(target).?.clip_w);
    try std.testing.expect(ctx.pointHitsElement(target.id, 20, 20));
    try std.testing.expect(!ctx.pointHitsElement(target.id, 50, 20));
}

test "Clay render command overflow and diagnostics belong to the current layout context" {
    const small = try LayoutContext.init(std.testing.allocator, .{ .max_elements = 16 }, testMeasure, null);
    defer small.deinit();
    const other = try LayoutContext.init(std.testing.allocator, .{}, testMeasure, null);
    defer other.deinit();
    small.beginLayout();
    for (0..8) |i| {
        openElement(.{ .id = idIndexed("clip", @intCast(i)), .clip = .{ .vertical = true } });
        closeElement();
    }
    _ = small.endLayout();
    other.beginLayout();
    for (0..2) |_| {
        openElement(.{ .id = id("duplicate") });
        closeElement();
    }
    _ = other.endLayout();
    try std.testing.expect(small.isTruncated());
    try std.testing.expectEqual(c.CLAY_ERROR_TYPE_ELEMENTS_CAPACITY_EXCEEDED, small.lastError().?);
    try std.testing.expect(other.isTruncated());
    try std.testing.expectEqual(c.CLAY_ERROR_TYPE_DUPLICATE_ID, other.lastError().?);
    small.beginLayout();
    try std.testing.expect(!small.isTruncated());
    try std.testing.expectEqual(null, small.lastError());
    _ = small.endLayout();
}

test "continuous element ID churn compacts the persistent hash table without dropping frames" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 400, .max_elements = 128 }, testMeasure, null);
    defer ctx.deinit();
    for (0..600) |frame| {
        ctx.beginLayout();
        openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .layoutDirection = c.CLAY_TOP_TO_BOTTOM } });
        for (0..20) |row| {
            openElement(.{
                .id = idIndexed("row", @intCast(frame + row)),
                .layout = .{ .sizing = .{ .width = sizingFixed(100), .height = sizingFixed(10) } },
                .backgroundColor = rgba(40, 50, 60, 255),
            });
            closeElement();
        }
        closeElement();
        const cmds = ctx.endLayout();
        try std.testing.expect(!ctx.isTruncated());
        try std.testing.expect(cmds.length >= 20);
    }

    // Full page switches (700 fresh IDs every 4 frames at default 2048 cap) must never drop a frame.
    const page_ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 400, .max_elements = 2048 }, testMeasure, null);
    defer page_ctx.deinit();
    for (0..24) |frame| {
        const page = frame / 4;
        page_ctx.beginLayout();
        openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() } } });
        for (0..700) |row| {
            openElement(.{
                .id = idIndexed("pg", @intCast(page * 1000 + row)),
                .layout = .{ .sizing = .{ .width = sizingFixed(10), .height = sizingFixed(2) } },
                .backgroundColor = rgba(20, 30, 40, 255),
            });
            closeElement();
        }
        closeElement();
        const cmds = page_ctx.endLayout();
        try std.testing.expect(!page_ctx.isTruncated());
        try std.testing.expect(cmds.length >= 700);
    }
}

test "more than 64 sibling clip containers do not trigger truncation" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 400, .height = 400, .max_elements = 256 }, testMeasure, null);
    defer ctx.deinit();
    ctx.beginLayout();
    openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .layoutDirection = c.CLAY_TOP_TO_BOTTOM } });
    for (0..70) |i| {
        openElement(.{
            .id = idIndexed("clip-sib", @intCast(i)),
            .layout = .{ .sizing = .{ .width = sizingFixed(20), .height = sizingFixed(4) } },
            .clip = .{ .horizontal = true, .vertical = true },
        });
        closeElement();
    }
    closeElement();
    _ = ctx.endLayout();
    try std.testing.expect(!ctx.isTruncated());
}

test "text measurement overflow clears before measuring the next valid frame" {
    const ctx = try LayoutContext.init(std.testing.allocator, .{ .max_elements = 16 }, testMeasure, null);
    defer ctx.deinit();
    ctx.beginLayout();
    text("one two three four five six seven eight nine ten " ++
        "one two three four five six seven eight nine ten " ++
        "one two three four five six seven eight nine ten eleven twelve", .{ .fontSize = 12 });
    _ = ctx.endLayout();
    try std.testing.expect(ctx.isTruncated());
    try std.testing.expectEqual(c.CLAY_ERROR_TYPE_TEXT_MEASUREMENT_CAPACITY_EXCEEDED, ctx.lastError().?);

    ctx.beginLayout();
    text("valid", .{ .fontSize = 12 });
    try std.testing.expect(ctx.endLayout().length > 0);
    try std.testing.expect(!ctx.isTruncated());
    try std.testing.expectEqual(null, ctx.lastError());
}

test "LayoutContext supports concurrent multi-threaded layout sessions via thread-local Clay context" {
    const Worker = struct {
        fn run(tid: usize, failed: *std.atomic.Value(bool)) void {
            const w: f32 = 800.0 + @as(f32, @floatFromInt(tid)) * 100.0;
            const ctx = LayoutContext.init(std.heap.c_allocator, .{ .width = w, .height = 600.0, .max_elements = 256 }, testMeasure, null) catch {
                failed.store(true, .release);
                return;
            };
            defer ctx.deinit();

            const box_w: f32 = 100.0 + @as(f32, @floatFromInt(tid)) * 37.0;
            for (0..32) |_| {
                ctx.beginLayout();
                openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() }, .padding = paddingAll(10) } });
                openElement(.{ .id = id("probe"), .layout = .{ .sizing = .{ .width = sizingFixed(box_w), .height = sizingFixed(40) } } });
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
    for (0..4) |i| threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ i, &failed });
    for (threads) |t| t.join();
    try std.testing.expect(!failed.load(.acquire));
}

test "LayoutContext validates max_elements bounds and supports custom capacity > 2048" {
    for ([_]i32{ std.math.minInt(i32), -1, 0, MIN_LAYOUT_ELEMENTS - 1, MAX_LAYOUT_ELEMENTS + 1, std.math.maxInt(i32) }) |bad| {
        try std.testing.expectError(error.InvalidMaxElements, validateMaxElements(bad));
        try std.testing.expectError(
            error.InvalidMaxElements,
            LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240, .max_elements = bad }, testMeasure, null),
        );
    }

    const min_ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 320, .height = 240, .max_elements = MIN_LAYOUT_ELEMENTS }, testMeasure, null);
    defer min_ctx.deinit();
    try std.testing.expectEqual(MIN_LAYOUT_ELEMENTS, min_ctx.maxElements());
    min_ctx.beginLayout();
    openElement(.{ .id = id("min.root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() } } });
    text("hi", .{ .textColor = rgba(255, 255, 255, 255), .fontId = 0, .fontSize = 16 });
    closeElement();
    try std.testing.expect(min_ctx.endLayout().length > 0);

    const big_ctx = try LayoutContext.init(std.testing.allocator, .{ .width = 640, .height = 480, .max_elements = 8192 }, testMeasure, null);
    defer big_ctx.deinit();
    try std.testing.expectEqual(@as(i32, 8192), big_ctx.maxElements());

    const child_count: u32 = 2500;
    big_ctx.beginLayout();
    openElement(.{ .id = id("root"), .layout = .{ .sizing = .{ .width = sizingGrow(), .height = sizingGrow() } } });
    for (0..child_count) |i| {
        openElement(.{
            .id = idIndexed("item", @intCast(i)),
            .layout = .{ .sizing = .{ .width = sizingFixed(4), .height = sizingFixed(4) } },
        });
        closeElement();
    }
    closeElement();
    _ = big_ctx.endLayout();

    try std.testing.expect(big_ctx.elementCount() >= @as(i32, @intCast(child_count)) + 2);
    const last = big_ctx.getElementData(idIndexed("item", child_count - 1));
    try std.testing.expect(last.found);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), last.boundingBox.width, 0.5);
}

test "Clay C ABI struct sizes and field offsets match clay.h" {
    var sizes: KilnClayAbiSizes = .{};
    kiln_clay_abi_sizes(&sizes);
    inline for (.{
        .{ "element_declaration", c.Clay_ElementDeclaration },  .{ "render_command", c.Clay_RenderCommand },
        .{ "render_command_array", c.Clay_RenderCommandArray }, .{ "element_data", c.Clay_ElementData },
        .{ "text_element_config", c.Clay_TextElementConfig },   .{ "layout_config", c.Clay_LayoutConfig },
        .{ "render_data", c.Clay_RenderData },                  .{ "error_data", c.Clay_ErrorData },
        .{ "arena", c.Clay_Arena },                             .{ "string", c.Clay_String },
    }) |pair| try std.testing.expectEqual(@field(sizes, pair[0]), @sizeOf(pair[1]));
    inline for (.{
        .{ "off_decl_user_data", c.Clay_ElementDeclaration, "userData" },
        .{ "off_cmd_type", c.Clay_RenderCommand, "commandType" },
        .{ "off_string_chars", c.Clay_String, "chars" },
        .{ "off_err_text", c.Clay_ErrorData, "errorText" },
    }) |pair| try std.testing.expectEqual(@field(sizes, pair[0]), @offsetOf(pair[1], pair[2]));
}
