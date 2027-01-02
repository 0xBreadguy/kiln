//! Deterministic headless EGL/CGL agent driver built on `kiln.headless.session.AgentSession`,
//! implementing Kiln's `snapshot / act / seek / resize / export_frame` contract over both a
//! direct Zig API and NDJSON stdin/stdout with jailed PNG writes and readback privacy masking.
const std = @import("std");
const egl_mod = @import("egl.zig");
const clock_mod = @import("kiln-core").headless.clock;
const png_mod = @import("png.zig");
const renderer_mod = @import("../gfx/renderer.zig");
const clay_mod = @import("../layout/clay.zig");
const semantics_mod = @import("../layout/semantics.zig");
const loop_mod = @import("kiln-core").loop;
const viewport_mod = @import("../gfx/viewport.zig");
const host_mod = @import("../host/host.zig");
const gl_mod = @import("../gfx/gl.zig");
const gl = gl_mod.c;
const readback_mod = @import("readback.zig");
pub const session_mod = @import("session.zig");

pub const MAX_VIEWPORT_DIM = session_mod.MAX_VIEWPORT_DIM;
pub const MAX_VIEWPORT_PIXELS = session_mod.MAX_VIEWPORT_PIXELS;
pub const MAX_PROBES_PER_SNAPSHOT = session_mod.MAX_PROBES_PER_SNAPSHOT;
pub const MAX_SEEK_FRAMES = session_mod.MAX_SEEK_FRAMES;
pub const MAX_SETTLE_FRAMES = session_mod.MAX_SETTLE_FRAMES;
pub const MAX_DRAG_STEPS = session_mod.MAX_DRAG_STEPS;
pub const MAX_ACTION_DELTA = session_mod.MAX_ACTION_DELTA;
pub const DEFAULT_MAX_LINE_BYTES: usize = 1024 * 1024;
pub const HARD_MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Backwards-compatible alias for `DEFAULT_MAX_LINE_BYTES`.
pub const MAX_LINE_BYTES: usize = DEFAULT_MAX_LINE_BYTES;

pub fn validateMaxLineBytes(limit: usize) error{InvalidConfig}!usize {
    if (limit == 0 or limit > HARD_MAX_LINE_BYTES) return error.InvalidConfig;
    return limit;
}

pub const AppCallbacks = session_mod.AppCallbacks;
pub const BatchBegin = session_mod.BatchBegin;
pub const BatchEnd = session_mod.BatchEnd;
pub const SemanticAction = session_mod.SemanticAction;
pub const ActionResult = session_mod.ActionResult;
pub const PolicyAction = session_mod.PolicyAction;
pub const AllowFn = session_mod.AllowFn;

pub const SessionConfig = struct {
    width: i32 = 1920,
    height: i32 = 1080,
    dpr: f32 = 1.0,
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    seed: u64 = 0x4B49_4C4E_0000_0001,
    max_elements: i32 = 2048,
    clear_color: [4]f32 = .{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 },
    /// Trusted directory confining NDJSON `snapshot`/`export_frame` PNG writes (null = current working directory).
    output_dir: ?[]const u8 = null,
    /// Maximum inbound NDJSON line length in bytes (`1..=HARD_MAX_LINE_BYTES`).
    max_line_bytes: usize = DEFAULT_MAX_LINE_BYTES,

    pub fn validate(self: SessionConfig) !f32 {
        const safe_dpr = try session_mod.validateViewport(self.width, self.height, self.dpr);
        try clay_mod.validateMaxElements(self.max_elements);
        _ = try validateMaxLineBytes(self.max_line_bytes);
        return safe_dpr;
    }
};

/// Streams privacy-masked frames of any GL framebuffer into a `std.Io.Writer` (e.g. `ffmpeg -f rawvideo`
/// stdin) through a pipelined `ReadbackRing` (one frame of latency). Call `capture` from
/// `BackendHooks.frame_stepped` (as `HeadlessDriver.recorder` does) so the recording holds exactly the
/// frames the session steps, including every tick of agent `act` commands.
pub const FrameRecorder = struct {
    ring: readback_mod.ReadbackRing,
    sink: *std.Io.Writer,
    /// Frames written to `sink` so far.
    frames: u64 = 0,
    /// Frames accepted into the readback ring so far (used for exact 0-based `record_ordinal`).
    queued_frames: u64 = 0,
    /// Frames skipped because `width`/`height` did not match the recorder ring.
    skipped_size_mismatch: u64 = 0,
    /// When true, a size mismatch also sets `err = error.FrameSizeMismatch`.
    fail_on_size_mismatch: bool = false,
    /// First readback or sink error; later frames are dropped and `finish` returns it.
    err: ?anyerror = null,

    const REDACT_COLOR = [4]f32{ 24.0 / 255.0, 24.0 / 255.0, 28.0 / 255.0, 1.0 }; // `secretHatchPixel` dark tone

    /// `width` x `height` must match the captured framebuffer; `format` picks the ring layout
    /// (top-row-first `rgba8` for `-pix_fmt rgba`, or GPU-packed `nv12` / `p010`). Needs a current GL context.
    pub fn init(allocator: std.mem.Allocator, width: i32, height: i32, format: readback_mod.PixelFormat, sink: *std.Io.Writer) !FrameRecorder {
        return .{ .ring = try readback_mod.ReadbackRing.init(allocator, width, height, format), .sink = sink };
    }

    pub fn deinit(self: *FrameRecorder) void {
        self.ring.deinit();
    }

    /// Redacts `.secret` (solid fill) and `.hidden` (`clear_color`) rects of `sem` in `fbo` (the whole
    /// frame when `sem.truncated`), queues it for readback, and writes the previous frame. Frames of
    /// another size are skipped (compare `frames` with the steps taken to detect this). Enables all color
    /// writes, the color buffer, and rasterization (so leaked GL state cannot skip redaction) and leaves scissor disabled, so
    /// GL-state-caching callers must resync (e.g. `Renderer.invalidateGlState()`).
    /// Layout-space convenience wrapper around `captureWithMasks`. Callers that animate
    /// private content via `Renderer.patchGroupTransform` must call `captureWithMasks` with
    /// `Renderer.collectPrivateMaskRects` so moved private pixels are redacted.
    pub fn capture(self: *FrameRecorder, fbo: gl.GLuint, color_tex: gl.GLuint, width: i32, height: i32, dpr: f32, sem: *const semantics_mod.SemanticTree, clear_color: [4]f32) void {
        self.captureWithMasks(fbo, color_tex, width, height, dpr, dpr, sem, clear_color, null, false);
    }

    /// `capture()` using precomputed paint-aware `masks` (e.g. from `Renderer.collectPrivateMaskRects`)
    /// and independent per-axis canvas scales `(scale_x, scale_y)`.
    /// When `force_redact` is true (e.g. mask collection failed), redacts the entire frame fail-closed.
    pub fn captureWithMasks(
        self: *FrameRecorder,
        fbo: gl.GLuint,
        color_tex: gl.GLuint,
        width: i32,
        height: i32,
        scale_x: f32,
        scale_y: f32,
        sem: *const semantics_mod.SemanticTree,
        clear_color: [4]f32,
        masks: ?[]const renderer_mod.PrivateMaskRect,
        force_redact: bool,
    ) void {
        if (self.err != null) return;
        if (std.math.cast(usize, width) != self.ring.width or std.math.cast(usize, height) != self.ring.height) {
            self.noteSizeMismatch();
            return;
        }
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo);
        gl_mod.selectColorBuffer(fbo);
        gl.glColorMask(gl.GL_TRUE, gl.GL_TRUE, gl.GL_TRUE, gl.GL_TRUE);
        gl.glDisable(gl.GL_RASTERIZER_DISCARD);
        gl.glEnable(gl.GL_SCISSOR_TEST);
        if (sem.truncated or force_redact) {
            fillRect(.{ 0, 0, self.ring.width, self.ring.height }, height, REDACT_COLOR);
        } else if (masks) |list| {
            for (list) |m| {
                const col = if (m.privacy == .hidden) clear_color else REDACT_COLOR;
                if (session_mod.boundsPhysicalRectXY(m.bounds, width, height, scale_x, scale_y)) |rect| fillRect(rect, height, col);
            }
        } else for (sem.nodes.items) |*n| {
            if (n.privacy == .public) continue;
            const col = if (n.privacy == .hidden) clear_color else REDACT_COLOR;
            if (session_mod.boundsPhysicalRectXY(n.visible_bounds, width, height, scale_x, scale_y)) |rect| fillRect(rect, height, col);
        }
        gl.glDisable(gl.GL_SCISSOR_TEST);
        const popped = self.ring.pushTextureAndPop(color_tex, fbo) catch |e| {
            self.err = e;
            return;
        };
        self.queued_frames += 1;
        self.write(popped);
    }

    /// Drains the in-flight frame and returns the total frames written, or the first error.
    pub fn finish(self: *FrameRecorder) !u64 {
        if (self.err == null) self.write(self.ring.flushLast());
        return self.err orelse self.frames;
    }

    fn noteSizeMismatch(self: *FrameRecorder) void {
        self.skipped_size_mismatch += 1;
        if (self.fail_on_size_mismatch) self.err = error.FrameSizeMismatch;
    }

    fn write(self: *FrameRecorder, popped: anyerror!?[]const u8) void {
        const px = (popped catch |e| {
            self.err = e;
            return;
        }) orelse return;
        self.sink.writeAll(px) catch |e| {
            self.err = e;
            return;
        };
        self.frames += 1;
    }

    /// Clears top-left-origin physical rect `{x0, y0, x1, y1}` (GL scissor origin is bottom-left).
    fn fillRect(r: [4]usize, height: i32, color: [4]f32) void {
        gl.glScissor(@intCast(r[0]), height - @as(i32, @intCast(r[3])), @intCast(r[2] - r[0]), @intCast(r[3] - r[1]));
        gl.glClearColor(color[0], color[1], color[2], color[3]);
        gl.glClear(gl.GL_COLOR_BUFFER_BIT);
    }
};

pub const HeadlessDriver = struct {
    allocator: std.mem.Allocator,
    egl: egl_mod.EglHeadless,
    renderer: *renderer_mod.Renderer,
    layout_ctx: *clay_mod.LayoutContext,
    session: session_mod.AgentSession,
    dpr: f32,
    clear_color: [4]f32,
    output_dir_fd: std.Io.Dir,
    max_line_bytes: usize,
    /// When set, every frame the session steps (never `export_frame` renders) is captured into it.
    recorder: ?*FrameRecorder = null,
    /// Last successfully recorded frame ordinal, or null when not recording / skipped.
    last_record_ordinal: ?u64 = null,

    /// Opens and pins the output directory as a real OS directory descriptor at initialization
    /// (including `"."` when `output_dir == null`) so later `chdir()` or pathname swaps cannot
    /// relocate or escape the capture jail.
    pub fn pinOutputDir(output_dir: ?[]const u8) !std.Io.Dir {
        const io = std.Io.Threaded.global_single_threaded.io();
        const d = output_dir orelse ".";
        return if (std.Io.Dir.path.isAbsolute(d))
            try std.Io.Dir.openDirAbsolute(io, d, .{ .follow_symlinks = false })
        else
            try std.Io.Dir.cwd().openDir(io, d, .{ .follow_symlinks = false });
    }

    pub fn init(allocator: std.mem.Allocator, cfg: SessionConfig, atlas_blob: ?[]const u8, app: AppCallbacks) !HeadlessDriver {
        const safe_dpr = try cfg.validate();
        var out_dir_fd = try pinOutputDir(cfg.output_dir);
        errdefer out_dir_fd.close(std.Io.Threaded.global_single_threaded.io());

        var egl_ctx = try egl_mod.EglHeadless.init(.{ .width = cfg.width, .height = cfg.height });
        errdefer egl_ctx.deinit();

        const logical_w = @as(f32, @floatFromInt(cfg.width)) / safe_dpr;
        const logical_h = @as(f32, @floatFromInt(cfg.height)) / safe_dpr;

        const renderer = try renderer_mod.Renderer.init(allocator, .{
            .fb_width = cfg.width,
            .fb_height = cfg.height,
            .logical_width = logical_w,
            .logical_height = logical_h,
        }, atlas_blob);
        errdefer renderer.deinit();
        renderer.setMainFbo(egl_ctx.fbo);

        const measure_fn: clay_mod.MeasureTextFn = if (renderer.text_atlas != null)
            @import("../text/atlas.zig").TextAtlas.measureCallback
        else
            fallbackMeasure;
        const layout_ctx = try clay_mod.LayoutContext.init(allocator, .{
            .width = logical_w,
            .height = logical_h,
            .max_elements = cfg.max_elements,
        }, measure_fn, renderer.text_atlas);
        errdefer layout_ctx.deinit();

        const clock = clock_mod.VirtualClock.init(cfg.fps_num, cfg.fps_den, cfg.seed);
        return .{
            .allocator = allocator,
            .egl = egl_ctx,
            .renderer = renderer,
            .layout_ctx = layout_ctx,
            .session = session_mod.AgentSession.init(allocator, layout_ctx, clock, app),
            .dpr = safe_dpr,
            .clear_color = cfg.clear_color,
            .output_dir_fd = out_dir_fd,
            .max_line_bytes = cfg.max_line_bytes,
        };
    }

    pub fn deinit(self: *HeadlessDriver) void {
        self.output_dir_fd.close(std.Io.Threaded.global_single_threaded.io());
        self.session.deinit();
        self.layout_ctx.deinit();
        self.renderer.deinit();
        self.egl.deinit();
    }

    pub fn semantics(self: *const HeadlessDriver) *const semantics_mod.SemanticTree {
        return &self.session.semantics;
    }

    pub fn setPolicyGate(self: *HeadlessDriver, allow_fn: ?AllowFn, ctx: ?*anyopaque) void {
        self.session.setPolicyGate(allow_fn, ctx);
    }

    fn fallbackMeasure(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
        return .{ .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.55, .height = @floatFromInt(size) };
    }

    /// Hooks for attaching an external live transport to this driver and its existing session.
    /// Keeps `verify_paint_with_options = null` so v1.3.0 callers that override or clear
    /// `verify_paint` (or wrap `ctx`) keep exact v1.3.0 dispatch behavior; use
    /// `backendHooksWithOptions()` when exposing thresholded `verify_paint` to external transports.
    pub fn backendHooks(self: *HeadlessDriver) session_mod.BackendHooks {
        return .{
            .ctx = self,
            .render_frame = renderFrameCb,
            .viewport_info = viewportInfoCb,
            .route_viewport_input = routeViewportInputCb,
            .viewport_input_gated = true,
            .resize = resizeCb,
            .capture_png = capturePngCb,
            .probe_pixel = probePixelCb,
            .capture_png_and_probe = capturePngAndProbeCb,
            .frame_stepped = frameSteppedCb,
            .current_record_ordinal = recordOrdinalCb,
            .explain_pixel = explainPixelCb,
            .verify_paint = verifyPaintCb,
        };
    }

    /// Like `backendHooks()`, plus `verify_paint_with_options` so NDJSON `verify_paint` honors
    /// `min_contrast`, `min_body_contrast`, and `max_clipped`.
    pub fn backendHooksWithOptions(self: *HeadlessDriver) session_mod.BackendHooks {
        var hooks = self.backendHooks();
        hooks.verify_paint_with_options = verifyPaintWithOptionsCb;
        return hooks;
    }

    fn explainPixelCb(raw: *anyopaque, x: i32, y: i32, sem: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        const dpr = if (std.math.isFinite(self.dpr) and self.dpr > 0.0) self.dpr else 1.0;
        const lx = (@as(f32, @floatFromInt(x)) + 0.5) / dpr;
        const ly = (@as(f32, @floatFromInt(y)) + 0.5) / dpr;
        var res = try self.renderer.explain(self.allocator, lx, ly, sem);
        defer res.deinit(self.allocator);
        try res.writeJson(writer);
    }

    fn verifyPaintCb(raw: *anyopaque, sem: *const semantics_mod.SemanticTree, writer: *std.Io.Writer) anyerror!void {
        return verifyPaintWithOptionsCb(raw, sem, .{}, writer);
    }

    fn verifyPaintWithOptionsCb(raw: *anyopaque, sem: *const semantics_mod.SemanticTree, params: session_mod.VerifyPaintParams, writer: *std.Io.Writer) anyerror!void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        const rgba = try png_mod.readFramebufferRgba(self.allocator, self.egl.fbo, self.egl.width, self.egl.height);
        defer self.allocator.free(rgba);
        self.applyFrameMasks(rgba, sem);
        var rep = try self.renderer.verifyPaintContracts(self.allocator, sem, .{
            .min_contrast = params.min_contrast orelse 3.0,
            .min_body_contrast = params.min_body_contrast,
            .max_clipped = params.max_clipped orelse 0.1,
            .framebuffer = .{
                .rgba = rgba,
                .width = self.egl.width,
                .height = self.egl.height,
                .clear_color = self.clear_color,
            },
        });
        defer rep.deinit(self.allocator);
        try rep.writeJson(writer);
    }

    fn frameSteppedCb(raw: *anyopaque, sem: *const semantics_mod.SemanticTree, _: u64) void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        self.last_record_ordinal = null;
        const rec = self.recorder orelse return;
        const before = rec.queued_frames;
        const s = self.maskScales();
        if (self.renderer.collectPrivateMaskRects(self.allocator, sem)) |masks| {
            defer self.allocator.free(masks);
            rec.captureWithMasks(self.egl.fbo, self.egl.color_tex, self.egl.width, self.egl.height, s[0], s[1], sem, self.clear_color, masks, false);
        } else |_| {
            rec.captureWithMasks(self.egl.fbo, self.egl.color_tex, self.egl.width, self.egl.height, s[0], s[1], sem, self.clear_color, null, true);
        }
        if (rec.queued_frames > before) self.last_record_ordinal = rec.queued_frames - 1;
        self.renderer.invalidateGlState();
    }

    fn recordOrdinalCb(raw: *anyopaque) ?u64 {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        return self.last_record_ordinal;
    }

    fn renderFrameCb(raw: *anyopaque, cmds: clay_mod.c.Clay_RenderCommandArray, sem: *semantics_mod.SemanticTree) void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        self.last_record_ordinal = null;
        self.egl.bind();
        self.renderer.render(cmds, .{
            .logical_w = self.layout_ctx.logical_w,
            .logical_h = self.layout_ctx.logical_h,
            .fb_w = self.egl.width,
            .fb_h = self.egl.height,
            .dpr = self.dpr,
            .clear_color = self.clear_color,
            .time_secs = self.session.timeSecs(),
            .dt_secs = self.session.clock.dtSecs(),
            .frame_index = self.session.clock.frame_index,
            .headless = true,
            .semantics = sem,
        });
        if (self.renderer.frameTruncated()) sem.truncated = true;
    }

    fn viewportInfoCb(raw: *anyopaque) session_mod.ViewportInfo {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        return .{
            .width = self.egl.width,
            .height = self.egl.height,
            .dpr = self.dpr,
            .draws = self.renderer.draws,
            .vram_bytes = self.renderer.textures.total_vram_bytes,
        };
    }

    fn routeViewportInputCb(
        raw: *anyopaque,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
        mods: u8,
        source: host_mod.InputSource,
    ) bool {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        return self.renderer.routeViewportInputCheckedWithSource(self.layout_ctx, &self.session.semantics, kind, x, y, delta, button, mods, source);
    }

    fn resizeCb(raw: *anyopaque, width: i32, height: i32, dpr: f32) anyerror!void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        try self.resize(width, height, dpr);
    }

    fn capturePngCb(raw: *anyopaque, rel_path: []const u8, sem: *const semantics_mod.SemanticTree) anyerror!void {
        return capturePngAndProbeCb(raw, rel_path, &.{}, &.{}, sem);
    }

    fn maskScales(self: *const HeadlessDriver) [2]f32 {
        const sx = if (self.renderer.logical_w > 0.0) @as(f32, @floatFromInt(self.egl.width)) / self.renderer.logical_w else self.dpr;
        const sy = if (self.renderer.logical_h > 0.0) @as(f32, @floatFromInt(self.egl.height)) / self.renderer.logical_h else self.dpr;
        return .{ sx, sy };
    }

    fn applyFrameMasks(self: *const HeadlessDriver, rgba: []u8, sem: *const semantics_mod.SemanticTree) void {
        if (sem.truncated) {
            session_mod.maskPrivatePixels(rgba, self.egl.width, self.egl.height, self.dpr, sem, self.clear_color);
            return;
        }
        const scales = self.maskScales();
        const masks = self.renderer.collectPrivateMaskRects(self.allocator, sem) catch {
            session_mod.maskBoundsPixelsXY(rgba, self.egl.width, self.egl.height, 1.0, 1.0, .{
                .x = 0,
                .y = 0,
                .w = @floatFromInt(self.egl.width),
                .h = @floatFromInt(self.egl.height),
            }, .secret, self.clear_color);
            return;
        };
        defer self.allocator.free(masks);
        for (masks) |m| {
            session_mod.maskBoundsPixelsXY(rgba, self.egl.width, self.egl.height, scales[0], scales[1], m.bounds, m.privacy, self.clear_color);
        }
    }

    fn capturePngAndProbeCb(
        raw: *anyopaque,
        rel_path: []const u8,
        probes: []const [2]i32,
        out_pixels: [][4]u8,
        sem: *const semantics_mod.SemanticTree,
    ) anyerror!void {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        if (sem.truncated) return error.SemanticTreeTruncated;
        if (out_pixels.len < probes.len) return error.InvalidProbeBuffer;
        try png_mod.validateSafeRelativePath(rel_path);
        const rgba = try png_mod.readFramebufferRgba(self.allocator, self.egl.fbo, self.egl.width, self.egl.height);
        defer self.allocator.free(rgba);
        self.applyFrameMasks(rgba, sem);
        const png_bytes = try png_mod.encodePng(self.allocator, self.egl.width, self.egl.height, rgba);
        defer self.allocator.free(png_bytes);
        try png_mod.writeBytesAtomicInDir(self.output_dir_fd, rel_path, png_bytes);
        for (probes, 0..) |pt, i| out_pixels[i] = png_mod.sampleTopDownRgba(rgba, self.egl.width, self.egl.height, pt[0], pt[1]);
    }

    fn probePixelCb(raw: *anyopaque, x: i32, y: i32, sem: *const semantics_mod.SemanticTree) [4]u8 {
        const self: *HeadlessDriver = @ptrCast(@alignCast(raw));
        if (sem.truncated) {
            if (session_mod.maskedPixelAt(x, y, self.egl.width, self.egl.height, self.dpr, sem, self.clear_color)) |masked| return masked;
        }
        const scales = self.maskScales();
        const masks = self.renderer.collectPrivateMaskRects(self.allocator, sem) catch {
            const full = semantics_mod.Bounds{
                .x = 0,
                .y = 0,
                .w = @floatFromInt(self.egl.width),
                .h = @floatFromInt(self.egl.height),
            };
            if (session_mod.maskedBoundsPixelAtXY(x, y, self.egl.width, self.egl.height, 1.0, 1.0, full, .secret, self.clear_color)) |m| return m;
            return .{ 0, 0, 0, 255 };
        };
        defer self.allocator.free(masks);
        // Walk in reverse so later / `.hidden` masks win, matching `applyFrameMasks`.
        var i = masks.len;
        while (i > 0) {
            i -= 1;
            const m = masks[i];
            if (session_mod.maskedBoundsPixelAtXY(x, y, self.egl.width, self.egl.height, scales[0], scales[1], m.bounds, m.privacy, self.clear_color)) |masked| return masked;
        }
        return png_mod.probePixel(self.egl.fbo, self.egl.width, self.egl.height, x, y);
    }

    pub fn stepOne(self: *HeadlessDriver) void {
        self.session.stepOne(self.backendHooks());
    }

    pub fn renderCurrent(self: *HeadlessDriver) void {
        self.session.renderCurrent(self.backendHooks());
    }

    pub fn seekFrames(self: *HeadlessDriver, frames: u64) void {
        self.session.seekFrames(self.backendHooks(), frames);
    }

    pub fn settle(self: *HeadlessDriver, max_frames: u64) u64 {
        return self.session.settle(self.backendHooks(), max_frames);
    }

    pub fn resize(self: *HeadlessDriver, width: i32, height: i32, dpr: f32) !void {
        const safe_dpr = try session_mod.validateViewport(width, height, dpr);
        try self.egl.resize(width, height);
        self.renderer.setMainFbo(self.egl.fbo);
        self.dpr = safe_dpr;
        const lw = @as(f32, @floatFromInt(self.egl.width)) / self.dpr;
        const lh = @as(f32, @floatFromInt(self.egl.height)) / self.dpr;
        self.renderer.resize(self.egl.width, self.egl.height, lw, lh);
        self.renderer.invalidateRetained();
        self.layout_ctx.setDimensions(lw, lh);
        self.session.pacer.invalidate();
    }

    pub fn capturePng(self: *HeadlessDriver, rel_path: []const u8) !void {
        try capturePngCb(self, rel_path, &self.session.semantics);
    }

    pub fn probePixel(self: *const HeadlessDriver, x: i32, y: i32) [4]u8 {
        return probePixelCb(@constCast(self), x, y, &self.session.semantics);
    }

    /// Dispatches a raw-coordinate pointer or wheel event through `AgentSession`, applying
    /// semantic modal/overlay occlusion guards and drag-capture consistency before routing to
    /// `Renderer.routeViewportInput` or `app.on_event`.
    pub fn dispatchPointer(
        self: *HeadlessDriver,
        kind: @FieldType(viewport_mod.ViewportInput, "kind"),
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
        mods: host_mod.Modifiers,
    ) void {
        self.session.dispatchPointer(self.backendHooks(), kind, x, y, delta, button, mods);
    }

    /// Executes a single NDJSON request line (`snapshot`, `act`, `seek`, `resize`, `export_frame`, `query`, `wait`, `assert`, `explain`, `verify_paint`)
    /// and writes the single-line JSON response to `writer`.
    pub fn handleCommandJson(self: *HeadlessDriver, line: []const u8, writer: *std.Io.Writer) !void {
        try self.session.handleCommandJson(self.backendHooksWithOptions(), line, writer);
    }

    pub fn runStdioLoop(self: *HeadlessDriver) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var in_buf: [4096]u8 = undefined;
        var out_buf: [4096]u8 = undefined;
        var in_r = std.Io.File.stdin().readerStreaming(io, &in_buf);
        var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
        processNdjsonStreamLimited(self.allocator, &in_r.interface, &out_w.interface, self, handleCommandJson, self.max_line_bytes) catch |err| return switch (err) {
            error.ReadFailed => in_r.err orelse error.ReadFailed,
            error.WriteFailed => out_w.err orelse error.WriteFailed,
            else => err,
        };
    }
};

pub fn processNdjsonStream(allocator: std.mem.Allocator, stdin: *std.Io.Reader, stdout: *std.Io.Writer, ctx: anytype, comptime handle: anytype) !void {
    return processNdjsonStreamLimited(allocator, stdin, stdout, ctx, handle, MAX_LINE_BYTES);
}

pub fn processNdjsonStreamLimited(allocator: std.mem.Allocator, stdin: *std.Io.Reader, stdout: *std.Io.Writer, ctx: anytype, comptime handle: anytype, max_line_bytes: usize) !void {
    const limit = try validateMaxLineBytes(max_line_bytes);
    var line_w: std.Io.Writer.Allocating = .init(allocator);
    defer line_w.deinit();
    while (true) {
        line_w.clearRetainingCapacity();
        var eof = false;
        if (stdin.streamDelimiterLimit(&line_w.writer, '\n', .limited(limit + 2))) |_| {
            _ = stdin.takeByte() catch |err| switch (err) {
                error.EndOfStream => eof = true,
                error.ReadFailed => return error.ReadFailed,
            };
            const raw = line_w.written();
            if (eof and raw.len == 0) break;
            const no_cr = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
            if (no_cr.len > limit) {
                try session_mod.writeErr(stdout, "line_too_long");
                try stdout.flush();
                if (eof) break;
                continue;
            }
            const trimmed = std.mem.trim(u8, no_cr, " \t");
            if (trimmed.len > 0) {
                handle(ctx, trimmed, stdout) catch |err| if (err == error.WriteFailed) return error.WriteFailed else try session_mod.writeErr(stdout, @errorName(err));
                try stdout.flush();
            }
        } else |err| switch (err) {
            error.StreamTooLong => {
                _ = stdin.discardDelimiterInclusive('\n') catch |de| switch (de) {
                    error.EndOfStream => eof = true,
                    error.ReadFailed => return error.ReadFailed,
                };
                try session_mod.writeErr(stdout, "line_too_long");
                try stdout.flush();
            },
            error.ReadFailed => return error.ReadFailed,
            error.WriteFailed => return error.OutOfMemory,
        }
        if (eof) break;
    }
}

test "pinOutputDir pins null default CWD against subsequent chdir" {
    const io = std.testing.io;
    var orig_cwd = try std.Io.Dir.cwd().openDir(io, ".", .{});
    defer {
        std.process.setCurrentDir(io, orig_cwd) catch {};
        orig_cwd.close(io);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "dir_a", .default_dir);
    try tmp.dir.createDir(io, "dir_b", .default_dir);
    var dir_a = try tmp.dir.openDir(io, "dir_a", .{});
    defer dir_a.close(io);
    var dir_b = try tmp.dir.openDir(io, "dir_b", .{});
    defer dir_b.close(io);

    try std.process.setCurrentDir(io, dir_a);
    var pinned = try HeadlessDriver.pinOutputDir(null);
    defer pinned.close(io);

    // Relocate process CWD after pinning; writes must still land inside dir_a, never dir_b.
    try std.process.setCurrentDir(io, dir_b);
    try png_mod.writeBytesAtomicInDir(pinned, "captured.png", "PNG");

    var lbuf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("PNG", try dir_a.readFile(io, "captured.png", &lbuf));
    try std.testing.expectError(error.FileNotFound, dir_b.openFile(io, "captured.png", .{}));
}

test "processNdjsonStream handles EOF without newline, oversized lines, flushes, and WriteFailed" {
    const H = struct {
        calls: usize = 0,
        fail: bool = false,
        w: std.Io.Writer,
        flushes: usize = 0,
        fn cb(self: *@This(), line: []const u8, w: *std.Io.Writer) !void {
            self.calls += 1;
            if (self.fail) return error.WriteFailed;
            if (std.mem.eql(u8, line, "err")) return error.BadReq;
            try w.print("ok:{d}\n", .{line.len});
        }
        fn flush(io_w: *std.Io.Writer) std.Io.Writer.Error!void {
            @as(*@This(), @fieldParentPtr("w", io_w)).flushes += 1;
        }
    };
    const big = try std.testing.allocator.alloc(u8, MAX_LINE_BYTES);
    defer std.testing.allocator.free(big);
    @memset(big, 'x');
    const in_s = try std.fmt.allocPrint(std.testing.allocator, "{s}\n{s}y\nerr\n \nfinal", .{ big, big });
    defer std.testing.allocator.free(in_s);
    var out_buf: [256]u8 = undefined;
    var h = H{ .w = .{ .vtable = &.{ .drain = std.Io.Writer.fixedDrain, .flush = H.flush }, .buffer = &out_buf } };
    var r: std.Io.Reader = .fixed(in_s);
    try processNdjsonStream(std.testing.allocator, &r, &h.w, &h, H.cb);
    try std.testing.expectEqual([2]usize{ 3, 4 }, .{ h.calls, h.flushes });
    try std.testing.expectEqualStrings("ok:1048576\n{\"ok\":false,\"error\":\"line_too_long\"}\n{\"ok\":false,\"error\":\"BadReq\"}\nok:5\n", h.w.buffered());
    r = .fixed(in_s[big.len + 1 .. big.len + 1 + MAX_LINE_BYTES + 1]);
    h.w.end = 0;
    try processNdjsonStream(std.testing.allocator, &r, &h.w, &h, H.cb);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}\n", h.w.buffered());
    r = .fixed("x\n");
    h.fail = true;
    try std.testing.expectError(error.WriteFailed, processNdjsonStream(std.testing.allocator, &r, &h.w, &h, H.cb));
}

test "HeadlessDriver.SessionConfig exposes max_elements with parity and fail-fast validation" {
    const cpu_cfg: @import("cpu_driver.zig").Config = .{};
    const gpu_cfg: SessionConfig = .{};
    try std.testing.expectEqual(cpu_cfg.max_elements, gpu_cfg.max_elements);
    try std.testing.expectEqual(@as(i32, 2048), gpu_cfg.max_elements);
    try std.testing.expectEqual(@as(f32, 1.0), try gpu_cfg.validate());
    try std.testing.expectEqual(@as(f32, 1.0), try (SessionConfig{ .max_elements = 8192 }).validate());
    try std.testing.expectEqual(DEFAULT_MAX_LINE_BYTES, (SessionConfig{}).max_line_bytes);
    try std.testing.expectError(error.InvalidConfig, (SessionConfig{ .max_line_bytes = 0 }).validate());
    try std.testing.expectError(error.InvalidConfig, (SessionConfig{ .max_line_bytes = HARD_MAX_LINE_BYTES + 1 }).validate());

    for ([_]i32{ std.math.minInt(i32), -1, 0, clay_mod.MIN_LAYOUT_ELEMENTS - 1, clay_mod.MAX_LAYOUT_ELEMENTS + 1, std.math.maxInt(i32) }) |bad| {
        try std.testing.expectError(error.InvalidMaxElements, (SessionConfig{ .max_elements = bad }).validate());
    }
}

test "FrameRecorder surfaces size mismatches without a GL context" {
    var rec = FrameRecorder{
        .ring = undefined,
        .sink = undefined,
    };
    rec.ring.width = 8;
    rec.ring.height = 4;
    rec.noteSizeMismatch();
    try std.testing.expectEqual(@as(u64, 1), rec.skipped_size_mismatch);
    try std.testing.expect(rec.err == null);
    rec.fail_on_size_mismatch = true;
    rec.noteSizeMismatch();
    try std.testing.expectEqual(@as(u64, 2), rec.skipped_size_mismatch);
    try std.testing.expectEqual(error.FrameSizeMismatch, rec.err.?);
}

test "png.sampleTopDownRgba reads packed pixels and zeros OOB coords" {
    const rgba = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    try std.testing.expectEqual([4]u8{ 1, 2, 3, 4 }, png_mod.sampleTopDownRgba(&rgba, 2, 2, 0, 0));
    try std.testing.expectEqual([4]u8{ 13, 14, 15, 16 }, png_mod.sampleTopDownRgba(&rgba, 2, 2, 1, 1));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, png_mod.sampleTopDownRgba(&rgba, 2, 2, -1, 0));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, png_mod.sampleTopDownRgba(&rgba, 2, 2, 2, 0));
}
