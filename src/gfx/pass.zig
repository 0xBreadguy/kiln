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
//! - `Renderer.queueSdfRect` / `queueImage` / `queueText` add built-in primitives around it.
//!
//! Kiln then merges every instance queued for the same `CustomPass` pointer into one `PassRun` and
//! calls `draw` once per run. Runs only split where paint order demands it: a different pass, a
//! scissor change, a viewport / `app_custom` element, or an overlapping primitive that has to land
//! underneath an instance already queued.
//!
//! Within one batch the draw order is fixed: SDF rects, then images, then pass instances, then
//! text. So "rect background, pass material, text label" batches across any number of
//! non-overlapping elements, while an SDF rect or image queued on top of an earlier pass instance
//! splits the run.
const gl_mod = @import("gl.zig");
const shaders = @import("shaders.zig");
const viewport = @import("viewport.zig");
const renderer_mod = @import("renderer.zig");

/// Per-frame context handed to `CustomPass.emit` and `CustomPass.draw`.
pub const PassFrame = struct {
    /// Clock and frame counters from the `RenderFrameParams` of the `render()` that built the frame.
    /// A retained replay passes the same values again.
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
    /// `replayStable()` / `replayPatched()`: `emit` did not run and `PassRun` is unchanged.
    replay: bool,
    /// Shared `glProgramBinary` disk cache for linking the pass's shaders.
    program_cache: *shaders.ProgramCache,
    caps: gl_mod.GlCaps,
};

/// One contiguous run of instances for a single `CustomPass`, already uploaded.
pub const PassRun = struct {
    /// Kiln's frame VBO holding the instance bytes. Bind it to `GL_ARRAY_BUFFER`, do not write it.
    vbo: u32,
    /// Byte offset of the first instance inside `vbo` (always a multiple of 4).
    byte_offset: usize,
    /// Number of `instance_stride`-byte instances, in the order they were queued.
    instance_count: u32,
};

pub const Retention = enum(u8) {
    /// Output depends only on the queued instances: safe to replay without re-running layout.
    retained,
    /// Output changes every frame (e.g. time-driven): `Renderer.hasDynamicContent()` reports true
    /// so the host keeps calling `render()` instead of replaying.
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
};
