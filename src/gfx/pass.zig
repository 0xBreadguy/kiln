//! Batchable custom pass contract: consumer-defined instanced materials that draw in Clay paint
//! order without paying one draw call (and one GL state reset) per element.
//!
//! A `CustomPass` is a long-lived description owned by the consumer. Attach it to a Clay element
//! with `CustomElement.customPass(&pass, data)`; during `Renderer.render()` Kiln calls `emit` once
//! per element, in paint order. `emit` describes the element with the renderer's paint-ordered
//! queue calls:
//!
//! - `Renderer.queuePassInstance` appends one instance of `instance_stride` bytes to this frame's
//!   shared instance VBO.
//! - `Renderer.queuePassInstanceTextured` does the same for instances that sample cached textures:
//!   it assigns slots, splits runs past 8 textures, and binds them before `draw`.
//! - `Renderer.queueSdfRect` / `queueImage` / `queueText` add built-in primitives around it.
//!
//! Kiln then merges every instance queued for the same `CustomPass` pointer into one `PassRun` and
//! calls `draw` once per run (`initVao` / `bindRun` set up the instance attributes). Runs only split where paint order demands it: a different pass, a
//! scissor change, a viewport / `app_custom` element, a 9th distinct texture, or an overlapping primitive that has to land
//! underneath an instance already queued.
//!
//! Within one batch the draw order is fixed: SDF rects, then images, then pass instances, then
//! text. So "rect background, pass material, text label" batches across any number of
//! non-overlapping elements, while an SDF rect or image queued on top of an earlier pass instance
//! splits the run.
//!
//! Built-in primitives are clipped in Kiln's shaders and can move with a group
//! (`Renderer.patchGroupTransform`). By default (`use_gpu_clip = false`), pass instances get neither:
//! they are cut by the exact rectangular hardware scissor in `PassFrame.clip` and stay where they
//! were queued. Passes that set `use_gpu_clip = true` can opt into Kiln's `ClipBlock` (binding 0)
//! and `GroupBlock` (binding 1) UBOs using `shaders.FRAME_VERT_GLSL`, `shaders.FRAME_FRAG_GLSL`,
//! `shaders.bindFrameBlocks()`, and `PassFrame.clip_id`/`group_id` (or `Renderer.activeFrameMeta()`).
//! Kiln keeps its own buffers on uniform buffer binding points 0 and 1 and rebinds them after every
//! callback, so a pass that uses those points for its own buffers must rebind them in each `draw`.
const gl_mod = @import("gl.zig");
const gl = gl_mod.c;
const shaders = @import("shaders.zig");
const viewport = @import("viewport.zig");
const renderer_mod = @import("renderer.zig");

/// Per-frame context handed to `CustomPass.emit` and `CustomPass.draw`.
pub const PassFrame = struct {
    /// Clock and frame counters from the `RenderFrameParams` of the `render()` that built the frame,
    /// or the latest values given to `replayStableEx()` / `replayPatchedEx()` since. The plain
    /// `replayStable()` / `replayPatched()` pass the previous values again.
    time_secs: f64,
    dt_secs: f32,
    frame_index: u64,
    /// Logical canvas size (top-left origin) and physical framebuffer size.
    logical_w: f32,
    logical_h: f32,
    fb_w: i32,
    fb_h: i32,
    dpr: f32,
    /// Increments on every GL context recreation so the pass can rebuild programs and VAOs.
    gl_generation: u32,
    /// Active Clay scissor in physical GL pixels (bottom-left origin); null = unclipped.
    /// Kiln has already applied it as the GL scissor when `draw` runs.
    clip: ?viewport.PixelRect,
    /// False for `emit` and for the `draw` of a fresh `render()`. True when `draw` reruns from
    /// a `replay*()` call: `emit` did not run and `PassRun` is unchanged.
    replay: bool,
    /// Shared `glProgramBinary` disk cache for linking the pass's shaders.
    program_cache: *shaders.ProgramCache,
    caps: gl_mod.GlCaps,
    /// Active GPU `ClipBlock` index (`0..255`; `0` = unclipped or hardware-scissored past the GPU
    /// clip limit) at entry to `emit`. Always `0` during `draw`, since one `PassRun` can span
    /// multiple GPU clips. For live values after `pushGroup`/`beginGroup`, see `Renderer.activeClipId()`.
    clip_id: u8 = 0,
    /// Active `GroupBlock` index (`0..255`; `0` = ungrouped) at entry to `emit`. Always `0` during `draw`.
    group_id: u8 = 0,
};

/// One contiguous run of instances for a single `CustomPass`, already uploaded.
pub const PassRun = struct {
    /// Kiln's frame VBO holding the instance bytes. Bind it to `GL_ARRAY_BUFFER`, do not write it.
    vbo: u32,
    /// Byte offset of the first instance inside `vbo` (always a multiple of 4).
    byte_offset: usize,
    /// Number of `instance_stride`-byte instances, in the order they were queued.
    instance_count: u32,
    /// GL names behind the slots `Renderer.queuePassInstanceTextured` handed out. Kiln has already
    /// bound `textures[i]` to `GL_TEXTURE0 + 1 + i` when `draw` runs, so a pass only has to point its
    /// sampler uniforms at units `1..8`. Entries past `texture_count` are 0 and not bound.
    textures: [shaders.IMAGE_TEXTURE_SLOTS]u32 = @splat(0),
    texture_count: u8 = 0,
};

pub const Retention = enum(u8) {
    /// Output depends only on the queued instances: safe to replay without re-running layout.
    retained,
    /// Output changes every frame (e.g. time-driven): `Renderer.hasDynamicContent()` reports true
    /// so the host keeps calling `render()` instead of replaying. A pass that is animated purely by
    /// the clock in `draw` can also be driven with `Renderer.replayStableEx()`.
    dynamic,
};

pub const CustomPass = struct {
    ctx: *anyopaque,
    /// Per-instance byte stride (must be a multiple of 4; 0 = emit-only widget that uses `queueText`/`queueSdfRect`/`queueImage`).
    instance_stride: u16 = 0,
    /// Called once per Clay element during `Renderer.render()`, in paint order. Use the
    /// renderer's `queue*` calls here (no GL draws and no `render()` / `replay*()`).
    /// Lazy texture lookups/uploads are tolerated (Kiln restores baseline GL state before
    /// submission), though mutating `TextureCache` mid-frame invalidates retained replay.
    emit: *const fn (
        ctx: *anyopaque,
        r: *renderer_mod.Renderer,
        box: viewport.LogicalRect,
        elem_id: u32,
        data: ?*const anyopaque,
        frame: *const PassFrame,
    ) void,
    /// Called once per batched run with VAO 0 bound. Bind your own program and VAO, point your
    /// instanced attributes at `run.vbo` + `run.byte_offset`, and draw `run.instance_count`
    /// instances into the currently bound framebuffer. Kiln restores its own GL state afterwards,
    /// so nothing needs to be put back. Required whenever `instance_stride != 0`.
    draw: ?*const fn (ctx: *anyopaque, run: PassRun, frame: *const PassFrame) void = null,
    retention: Retention = .retained,
    /// Opt into Addressable Frame shader clipping and group transforms (`ClipBlock` binding 0 and
    /// `GroupBlock` binding 1; see `shaders.FRAME_VERT_GLSL`, `shaders.FRAME_FRAG_GLSL`, and
    /// `shaders.bindFrameBlocks()`). Shaders opting in must apply BOTH the clip and group transform
    /// (not clip-only), and passes that call `pushGroup()`/`beginGroup()` inside `emit` must read
    /// `Renderer.activeFrameMeta()` (or `activeClipId()`/`activeGroupId()`) after the push. When true,
    /// instances batch across GPU-evaluated clips without hardware `glScissor` splits, follow parent
    /// group transforms/opacity on `replayPatched()`, and are tracked at their transformed pose by
    /// `explain()`, `verifyPaintContracts()`, and `collectPrivateMaskRects()`. Defaults to `false`
    /// (rectangular `glScissor`, no group motion).
    use_gpu_clip: bool = false,
};

const AttribSpec = struct { len: gl.GLint, gl_type: gl.GLenum, normalized: gl.GLboolean };

fn attribSpec(comptime FieldType: type) AttribSpec {
    const Child, const len = switch (@typeInfo(FieldType)) {
        .array => |a| .{ a.child, a.len },
        else => .{ FieldType, 1 },
    };
    if (len < 1 or len > 4) @compileError("instance attribute fields hold 1 to 4 components, got " ++ @typeName(FieldType));
    return switch (Child) {
        f32 => .{ .len = len, .gl_type = gl.GL_FLOAT, .normalized = gl.GL_FALSE },
        u16 => .{ .len = len, .gl_type = gl.GL_UNSIGNED_SHORT, .normalized = gl.GL_FALSE },
        u8 => .{ .len = len, .gl_type = gl.GL_UNSIGNED_BYTE, .normalized = gl.GL_TRUE },
        else => @compileError("unsupported instance attribute field type " ++ @typeName(FieldType)),
    };
}

fn checkInstanceType(comptime Instance: type) void {
    const info = @typeInfo(Instance).@"struct";
    if (info.layout != .@"extern") @compileError(@typeName(Instance) ++ " must be an extern struct: its memory layout is the vertex layout");
    if (@sizeOf(Instance) % 4 != 0) @compileError(@typeName(Instance) ++ " must be a multiple of 4 bytes");
    if (info.field_names.len > 16) @compileError(@typeName(Instance) ++ " has more than 16 fields (GLES 3.0 guarantees 16 attributes)");
}

/// Creates a VAO for an instanced `extern struct`, one attribute per field: field `i` is
/// `layout(location = i)`. Fields may be `f32`, `[1..4]f32`, or `u8` / `[1..4]u8` (normalized to
/// `0..1`, e.g. RGBA8 colors). Pass `caps.separate_vertex_bindings` here and to `bindRun`.
/// Leaves the new VAO bound.
pub fn initVao(comptime Instance: type, vao: *gl.GLuint, separate_bindings: bool) void {
    comptime checkInstanceType(Instance);
    const info = @typeInfo(Instance).@"struct";
    gl.glGenVertexArrays(1, vao);
    gl.glBindVertexArray(vao.*);
    inline for (info.field_names, info.field_types, 0..) |name, FieldType, attr| {
        const spec = comptime attribSpec(FieldType);
        gl.glEnableVertexAttribArray(attr);
        if ((comptime !gl_mod.is_macos) and separate_bindings) {
            gl.glVertexAttribFormat(attr, spec.len, spec.gl_type, spec.normalized, @offsetOf(Instance, name));
            gl.glVertexAttribBinding(attr, 0);
        } else {
            gl.glVertexAttribDivisor(attr, 1);
        }
    }
    if ((comptime !gl_mod.is_macos) and separate_bindings) gl.glVertexBindingDivisor(0, 1);
}

/// Binds `vao` (from `initVao` with the same `Instance` and `separate_bindings`) and points its
/// attributes at the instances of `run`. Call it from `CustomPass.draw`, then draw
/// `run.instance_count` instances.
pub fn bindRun(comptime Instance: type, vao: gl.GLuint, run: PassRun, separate_bindings: bool) void {
    gl.glBindVertexArray(vao);
    bindInstanceBuffer(Instance, run.vbo, run.byte_offset, separate_bindings);
}

/// Points the currently bound VAO at `vbo` + `offset`. Shared with the built-in renderer lanes.
pub fn bindInstanceBuffer(comptime Instance: type, vbo: gl.GLuint, offset: usize, separate_bindings: bool) void {
    comptime checkInstanceType(Instance);
    const stride = @sizeOf(Instance);
    if (comptime !gl_mod.is_macos) if (separate_bindings) {
        gl.glBindVertexBuffer(0, vbo, @intCast(offset), stride);
        return;
    };
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo);
    const info = @typeInfo(Instance).@"struct";
    inline for (info.field_names, info.field_types, 0..) |name, FieldType, attr| {
        const spec = comptime attribSpec(FieldType);
        gl.glVertexAttribPointer(attr, spec.len, spec.gl_type, spec.normalized, stride, @ptrFromInt(offset + @offsetOf(Instance, name)));
    }
}
