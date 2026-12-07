//! Deterministic headless agent driver implementing Kiln's `snapshot / act / seek / resize / export_frame`
//! contract over both a direct Zig API and NDJSON stdin/stdout.
const std = @import("std");
const egl_mod = @import("egl.zig");
const clock_mod = @import("kiln-core").headless.clock;
const png_mod = @import("png.zig");
const renderer_mod = @import("../gfx/renderer.zig");
const clay_mod = @import("../layout/clay.zig");
const semantics_mod = @import("../layout/semantics.zig");
const cursor_mod = @import("kiln-core").json.cursor;
const host_mod = @import("../host/host.zig");
const loop_mod = @import("kiln-core").loop;
const viewport_mod = @import("../gfx/viewport.zig");

pub const MAX_VIEWPORT_DIM: i32 = 8192;
pub const MAX_VIEWPORT_PIXELS: u64 = 8192 * 4320; // 8K UHD budget
pub const MAX_PROBES_PER_SNAPSHOT: usize = 256;
pub const MAX_SEEK_FRAMES: u64 = 3_600;
pub const MAX_SETTLE_FRAMES: u64 = 600;
pub const MAX_DRAG_STEPS: u32 = 120;
pub const MAX_ACTION_DELTA: f32 = 16_384.0;
pub const MAX_LINE_BYTES: usize = 256 * 1024;

pub const SessionConfig = struct {
    width: i32 = 1920,
    height: i32 = 1080,
    dpr: f32 = 1.0,
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    seed: u64 = 0x4B49_4C4E_0000_0001,
    clear_color: [4]f32 = .{ 10.0 / 255.0, 9.0 / 255.0, 8.0 / 255.0, 1.0 },
    /// Trusted directory confining NDJSON `snapshot`/`export_frame` PNG writes (null = current working directory).
    output_dir: ?[]const u8 = null,
};

pub const AppCallbacks = struct {
    ctx: *anyopaque,
    /// Advance app simulation/springs by `dt_secs` at `time_secs`; return `true` while animating.
    update: *const fn (ctx: *anyopaque, dt_secs: f32, time_secs: f64, frame_index: u64) bool,
    /// Build the Clay layout and emit `semantics.annotate(...)` entries.
    layout: *const fn (ctx: *anyopaque, layout: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void,
    /// Optional event handler for synthesized pointer/key/scroll actions.
    on_event: ?*const fn (ctx: *anyopaque, event: host_mod.Event) void = null,
};

pub const HeadlessDriver = struct {
    allocator: std.mem.Allocator,
    egl: egl_mod.EglHeadless,
    renderer: *renderer_mod.Renderer,
    layout_ctx: *clay_mod.LayoutContext,
    semantics: semantics_mod.SemanticTree,
    clock: clock_mod.VirtualClock,
    pacer: loop_mod.FramePacer = .{},
    dpr: f32,
    clear_color: [4]f32,
    app: AppCallbacks,
    settled: bool = false,
    output_dir_fd: std.Io.Dir,

    fn validateViewport(width: i32, height: i32, dpr: f32) !f32 {
        if (width <= 0 or height <= 0 or width > MAX_VIEWPORT_DIM or height > MAX_VIEWPORT_DIM) {
            return error.InvalidDimensions;
        }
        const pixels = @as(u64, @intCast(width)) * @as(u64, @intCast(height));
        if (pixels > MAX_VIEWPORT_PIXELS) return error.InvalidDimensions;
        if (!std.math.isFinite(dpr) or dpr < 0.25 or dpr > 8.0) return error.InvalidDimensions;
        return dpr;
    }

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
        const safe_dpr = try validateViewport(cfg.width, cfg.height, cfg.dpr);
        var out_dir_fd = try pinOutputDir(cfg.output_dir);
        errdefer out_dir_fd.close(std.Io.Threaded.global_single_threaded.io());

        var egl_ctx = try egl_mod.EglHeadless.init(.{ .width = cfg.width, .height = cfg.height });
        errdefer egl_ctx.deinit();

        const logical_w = @as(f32, @floatFromInt(cfg.width)) / safe_dpr;
        const logical_h = @as(f32, @floatFromInt(cfg.height)) / safe_dpr;

        const renderer = try renderer_mod.Renderer.init(allocator, .{ .fb_width = cfg.width, .fb_height = cfg.height, .logical_width = logical_w, .logical_height = logical_h }, atlas_blob);
        errdefer renderer.deinit();
        renderer.setMainFbo(egl_ctx.fbo);

        const measure_fn: clay_mod.MeasureTextFn = if (renderer.text_atlas != null) @import("../text/atlas.zig").TextAtlas.measureCallback else fallbackMeasure;
        const layout_ctx = try clay_mod.LayoutContext.init(allocator, .{ .width = logical_w, .height = logical_h }, measure_fn, renderer.text_atlas);
        errdefer layout_ctx.deinit();

        return .{
            .allocator = allocator,
            .egl = egl_ctx,
            .renderer = renderer,
            .layout_ctx = layout_ctx,
            .semantics = semantics_mod.SemanticTree.init(allocator),
            .clock = clock_mod.VirtualClock.init(cfg.fps_num, cfg.fps_den, cfg.seed),
            .dpr = safe_dpr,
            .clear_color = cfg.clear_color,
            .app = app,
            .output_dir_fd = out_dir_fd,
        };
    }

    pub fn deinit(self: *HeadlessDriver) void {
        self.output_dir_fd.close(std.Io.Threaded.global_single_threaded.io());
        self.semantics.deinit();
        self.layout_ctx.deinit();
        self.renderer.deinit();
        self.egl.deinit();
    }

    fn fallbackMeasure(str: []const u8, _: u16, size: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
        return .{ .width = @as(f32, @floatFromInt(str.len)) * @as(f32, @floatFromInt(size)) * 0.55, .height = @floatFromInt(size) };
    }

    pub fn stepOne(self: *HeadlessDriver) void {
        const dt = self.clock.dtSecs();
        const moving = self.app.update(self.app.ctx, dt, self.clock.timeSecs(), self.clock.frame_index);
        self.settled = !moving;

        self.renderCurrent();
        self.clock.step(1);
    }

    /// Re-layouts and renders the current frame without advancing simulation or virtual clock.
    pub fn renderCurrent(self: *HeadlessDriver) void {
        self.layout_ctx.beginLayout();
        self.semantics.reset();
        self.app.layout(self.app.ctx, self.layout_ctx, &self.semantics);
        const cmds = self.layout_ctx.endLayout();
        self.semantics.resolve(self.layout_ctx);

        self.egl.bind();
        self.renderer.render(cmds, .{
            .logical_w = self.layout_ctx.logical_w,
            .logical_h = self.layout_ctx.logical_h,
            .fb_w = self.egl.width,
            .fb_h = self.egl.height,
            .dpr = self.dpr,
            .clear_color = self.clear_color,
            .time_secs = self.clock.timeSecs(),
            .dt_secs = self.clock.dtSecs(),
            .frame_index = self.clock.frame_index,
            .headless = true,
            .semantics = &self.semantics,
        });
    }

    pub fn seekFrames(self: *HeadlessDriver, frames: u64) void {
        for (0..frames) |_| self.stepOne();
    }

    pub fn settle(self: *HeadlessDriver, max_frames: u64) u64 {
        var steps: u64 = 0;
        while (steps < max_frames) : (steps += 1) {
            self.stepOne();
            if (self.settled) break;
        }
        return steps;
    }

    pub fn resize(self: *HeadlessDriver, width: i32, height: i32, dpr: f32) !void {
        const safe_dpr = try validateViewport(width, height, dpr);
        try self.egl.resize(width, height);
        self.renderer.setMainFbo(self.egl.fbo);
        self.dpr = safe_dpr;
        const lw = @as(f32, @floatFromInt(self.egl.width)) / self.dpr;
        const lh = @as(f32, @floatFromInt(self.egl.height)) / self.dpr;
        self.layout_ctx.setDimensions(lw, lh);
        self.pacer.invalidate();
    }

    /// Captures the current framebuffer to a validated relative path inside the pinned `output_dir_fd`,
    /// walking every directory segment with `follow_symlinks = false` and writing via an exclusive temp file + atomic rename.
    pub fn capturePng(self: *HeadlessDriver, rel_path: []const u8) !void {
        try png_mod.captureFramebufferPngInDir(self.allocator, self.egl.fbo, self.egl.width, self.egl.height, self.output_dir_fd, rel_path);
    }

    pub fn probePixel(self: *const HeadlessDriver, x: i32, y: i32) [4]u8 {
        return png_mod.probePixel(self.egl.fbo, self.egl.width, self.egl.height, x, y);
    }

    fn readPair(cur: *cursor_mod.Cursor, comptime T: type, default: [2]T) !?[2]T {
        if (!try cur.begin('[')) return null;
        var pair = cursor_mod.Array{};
        var out = default;
        for (&out) |*slot| {
            if (!try cur.nextElement(&pair)) return out;
            slot.* = if (T == i32)
                (try cur.signed(i32)) orelse 0
            else
                std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, 0.0, 1.0);
        }
        while (try cur.nextElement(&pair)) try cur.skip();
        return out;
    }

    fn restoreExportState(self: *HeadlessDriver, prev_w: i32, prev_h: i32, prev_dpr: f32, prev_frame: u64, sought_time: bool) !void {
        self.clock.seekFrame(prev_frame);
        const resized_back = self.egl.width != prev_w or self.egl.height != prev_h or self.dpr != prev_dpr;
        if (resized_back) try self.resize(prev_w, prev_h, prev_dpr);
        // Re-render restored dimensions/frame so FBO and semantic bounds stay valid for subsequent snapshots.
        if (resized_back or sought_time) self.renderCurrent();
    }

    /// Executes a single NDJSON request line (`snapshot`, `act`, `seek`, `resize`, `export_frame`)
    /// and writes the single-line JSON response to `writer`.
    pub fn handleCommandJson(self: *HeadlessDriver, line: []const u8, writer: *std.Io.Writer) !void {
        const ReqField = enum { op, png, include_hidden, probe, action, target, key, frames, time_ms, settle, max_frames, width, height, dpr, dx, dy, steps, from };
        const Req = struct {
            op_buf: [32]u8 = undefined,
            op: []const u8 = "",
            png_path: ?[]u8 = null,
            include_hidden: bool = false,
            probes: std.ArrayList([2]i32) = .empty,
            action_buf: [32]u8 = undefined,
            action: []const u8 = "",
            target: ?[]u8 = null,
            key_name: ?[]u8 = null,
            frames: ?u64 = null,
            time_ms: ?f64 = null,
            do_settle: bool = false,
            max_frames: u64 = 180,
            width: ?i32 = null,
            height: ?i32 = null,
            dpr: f32,
            dx: f32 = 0,
            dy: f32 = 0,
            steps: u32 = 1,
            from_uv: [2]f32 = .{ 0.5, 0.5 },

            fn deinit(r: *@This(), a: std.mem.Allocator) void {
                inline for (.{ r.png_path, r.target, r.key_name }) |s| if (s) |p| a.free(p);
                r.probes.deinit(a);
            }
        };

        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = line };
        cur.space();
        if (!try cur.begin('{')) return writeErr(writer, "invalid_json");
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);
        var req = Req{ .dpr = self.dpr };
        defer req.deinit(self.allocator);

        while (try cur.field(ReqField, &obj)) |f| switch (f) {
            .op => req.op = try (try cur.text()).view(&req.op_buf),
            .png => req.png_path = try cur.optString(),
            .include_hidden => req.include_hidden = (try cur.boolean()) orelse false,
            .probe => if (try cur.begin('[')) {
                var arr = cursor_mod.Array{};
                while (try cur.nextElement(&arr)) {
                    const pt = (try readPair(&cur, i32, .{ 0, 0 })) orelse continue;
                    if (req.probes.items.len >= MAX_PROBES_PER_SNAPSHOT) return error.TooManyProbes;
                    try req.probes.append(self.allocator, pt);
                }
            },
            .action => req.action = try (try cur.text()).view(&req.action_buf),
            .target => req.target = try cur.optString(),
            .key => req.key_name = try cur.optString(),
            .frames => req.frames = try cur.uint(u64, MAX_SEEK_FRAMES),
            .time_ms => req.time_ms = try cur.real(),
            .settle => req.do_settle = (try cur.boolean()) orelse false,
            .max_frames => req.max_frames = (try cur.uint(u64, MAX_SETTLE_FRAMES)) orelse 180,
            .width => req.width = try cur.signed(i32),
            .height => req.height = try cur.signed(i32),
            .dpr => req.dpr = (try cur.real32()) orelse return error.InvalidDimensions,
            .dx => req.dx = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .dy => req.dy = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .steps => req.steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1),
            .from => if (try readPair(&cur, f32, req.from_uv)) |uv| {
                req.from_uv = uv;
            },
        };

        switch (std.meta.stringToEnum(enum { snapshot, seek, resize, export_frame, act }, req.op) orelse return writeErr(writer, "unknown_op")) {
            .snapshot => {
                if (self.clock.frame_index == 0) self.stepOne();
                if (req.png_path) |p| try self.capturePng(p);
                try writer.print("{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"settled\":{},\"draws\":{d},\"vram_bytes\":{d},\"focus\":", .{ self.clock.frame_index, self.clock.timeMs(), self.egl.width, self.egl.height, self.dpr, self.settled, self.renderer.draws, self.renderer.textures.total_vram_bytes });
                if (self.semantics.publicFocusId()) |fid| try std.json.Stringify.encodeJsonString(fid, .{}, writer) else try writer.writeAll("null");
                if (req.png_path) |p| {
                    try writer.writeAll(",\"png\":");
                    try std.json.Stringify.encodeJsonString(p, .{}, writer);
                }
                if (req.probes.items.len > 0) {
                    try writer.writeAll(",\"probes\":[");
                    for (req.probes.items, 0..) |pt, pi| {
                        if (pi > 0) try writer.writeByte(',');
                        const px = self.probePixel(pt[0], pt[1]);
                        try writer.print("[{d},{d},{d},{d}]", .{ px[0], px[1], px[2], px[3] });
                    }
                    try writer.writeByte(']');
                }
                try writer.writeAll(",\"nodes\":");
                try self.semantics.writeNodesJson(writer, req.include_hidden);
                try writer.writeAll("}\n");
            },
            .seek => {
                var steps_taken: u64 = 0;
                if (req.time_ms) |ms| {
                    self.clock.seekTimeMs(ms);
                    self.stepOne();
                    steps_taken = 1;
                } else if (req.frames) |n| {
                    self.seekFrames(n);
                    steps_taken = n;
                }
                if (req.do_settle) steps_taken += self.settle(req.max_frames);
                try writer.print("{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"settled\":{},\"steps_taken\":{d}}}\n", .{ self.clock.frame_index, self.clock.timeMs(), self.settled, steps_taken });
            },
            .resize => {
                const nw = req.width orelse return writeErr(writer, "missing_dimensions");
                const nh = req.height orelse return writeErr(writer, "missing_dimensions");
                try self.resize(nw, nh, req.dpr);
                self.stepOne();
                try writer.print("{{\"ok\":true,\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}}}}\n", .{ self.egl.width, self.egl.height, self.dpr });
            },
            .export_frame => {
                const p = req.png_path orelse return writeErr(writer, "missing_png_path");
                if ((req.width != null) != (req.height != null)) return writeErr(writer, "missing_dimensions");
                const prev_w = self.egl.width;
                const prev_h = self.egl.height;
                const prev_dpr = self.dpr;
                const prev_frame = self.clock.frame_index;
                const io = std.Io.Threaded.global_single_threaded.io();
                const start_ts = std.Io.Clock.awake.now(io);

                var restored = false;
                errdefer if (!restored) self.restoreExportState(prev_w, prev_h, prev_dpr, prev_frame, req.time_ms != null) catch {};
                if (req.width != null or req.dpr != prev_dpr) try self.resize(req.width orelse prev_w, req.height orelse prev_h, req.dpr);
                if (req.time_ms) |ms| self.clock.seekTimeMs(ms);
                self.stepOne();
                const exported_frame = self.clock.frame_index;
                try self.capturePng(p);
                const elapsed_ns: u64 = @intCast(@max(0, start_ts.untilNow(io, .awake).toNanoseconds()));
                const render_ms = loop_mod.FrameTelemetry.nsToMs(elapsed_ns);

                restored = true;
                try self.restoreExportState(prev_w, prev_h, prev_dpr, prev_frame, req.time_ms != null);
                try writer.print("{{\"ok\":true,\"frame\":{d},\"png\":", .{exported_frame});
                try std.json.Stringify.encodeJsonString(p, .{}, writer);
                try writer.print(",\"render_ms\":{d:.2}}}\n", .{render_ms});
            },
            .act => {
                if (self.clock.frame_index == 0) self.stepOne();
                switch (std.meta.stringToEnum(enum { click, drag, key }, req.action) orelse return writeErr(writer, "unknown_action")) {
                    .click, .drag => |act_kind| {
                        const tid = req.target orelse return writeErr(writer, "missing_target");
                        const node = switch (self.semantics.resolveTarget(tid)) {
                            .found => |n| n,
                            .not_found => return writeErr(writer, "target_not_found"),
                            .ambiguous => return writeErr(writer, "target_ambiguous"),
                        };
                        if (!node.visible) return writeErr(writer, "target_clipped");
                        if (node.occluded) return writeErr(writer, "target_occluded");
                        if (node.disabled) return writeErr(writer, "target_disabled");

                        const hit_box = node.visible_bounds;
                        const start_x = hit_box.x + hit_box.w * req.from_uv[0];
                        const start_y = hit_box.y + hit_box.h * req.from_uv[1];
                        self.dispatchPointer(.pointer_move, start_x, start_y, .{ 0, 0 }, 0);
                        self.dispatchPointer(.pointer_down, start_x, start_y, .{ 0, 0 }, 1);
                        if (act_kind == .drag) {
                            const fsteps: f32 = @floatFromInt(req.steps);
                            for (1..req.steps + 1) |si| {
                                const frac = @as(f32, @floatFromInt(si)) / fsteps;
                                self.dispatchPointer(.pointer_move, start_x + req.dx * frac, start_y + req.dy * frac, .{ req.dx / fsteps, req.dy / fsteps }, 1);
                                self.stepOne();
                            }
                        }
                        const end_x = if (act_kind == .drag) start_x + req.dx else start_x;
                        const end_y = if (act_kind == .drag) start_y + req.dy else start_y;
                        self.dispatchPointer(.pointer_up, end_x, end_y, .{ 0, 0 }, 1);
                        self.stepOne();
                        try writer.print("{{\"ok\":true,\"frame\":{d},\"hit_pos\":[{d:.1},{d:.1}],\"settled\":{}}}\n", .{ self.clock.frame_index, start_x, start_y, self.settled });
                    },
                    .key => {
                        const kname = req.key_name orelse return writeErr(writer, "missing_key");
                        const parsed_key = host_mod.Key.fromName(kname);
                        if (self.app.on_event) |cb| cb(self.app.ctx, .{ .key_down = .{ .key = parsed_key, .repeat = false, .mods = .{} } });
                        self.stepOne();
                        try writer.print("{{\"ok\":true,\"frame\":{d},\"settled\":{}}}\n", .{ self.clock.frame_index, self.settled });
                    },
                }
            },
        }
    }

    fn dispatchPointer(self: *HeadlessDriver, kind: @FieldType(viewport_mod.ViewportInput, "kind"), x: f32, y: f32, delta: [2]f32, button: u8) void {
        self.layout_ctx.setPointerState(x, y, kind == .pointer_down or (kind == .pointer_move and button != 0));
        if (self.renderer.routeViewportInput(kind, x, y, delta, button, 0)) return;
        const cb = self.app.on_event orelse return;
        const btn: host_mod.MouseButton = @fromBackingInt(@min(button, 2));
        switch (kind) {
            .pointer_move => cb(self.app.ctx, .{ .pointer_move = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1] } }),
            .pointer_down => cb(self.app.ctx, .{ .pointer_down = .{ .x = x, .y = y, .button = btn, .mods = .{} } }),
            .pointer_up => cb(self.app.ctx, .{ .pointer_up = .{ .x = x, .y = y, .button = btn, .mods = .{} } }),
            .wheel => {},
        }
    }

    pub fn runStdioLoop(self: *HeadlessDriver) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var in_buf: [4096]u8 = undefined;
        var out_buf: [4096]u8 = undefined;
        var in_r = std.Io.File.stdin().readerStreaming(io, &in_buf);
        var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
        processNdjsonStream(self.allocator, &in_r.interface, &out_w.interface, self, handleCommandJson) catch |err| return switch (err) {
            error.ReadFailed => in_r.err orelse error.ReadFailed,
            error.WriteFailed => out_w.err orelse error.WriteFailed,
            else => err,
        };
    }
};

fn processNdjsonStream(allocator: std.mem.Allocator, stdin: *std.Io.Reader, stdout: *std.Io.Writer, ctx: anytype, comptime handle: anytype) !void {
    var line_w: std.Io.Writer.Allocating = .init(allocator);
    defer line_w.deinit();
    while (true) {
        line_w.clearRetainingCapacity();
        var eof = false;
        if (stdin.streamDelimiterLimit(&line_w.writer, '\n', .limited(MAX_LINE_BYTES + 1))) |_| {
            _ = stdin.takeByte() catch |err| switch (err) {
                error.EndOfStream => eof = true,
                error.ReadFailed => return error.ReadFailed,
            };
            if (eof and line_w.written().len == 0) break;
            const trimmed = std.mem.trim(u8, line_w.written(), " \t\r\n");
            if (trimmed.len > 0) {
                handle(ctx, trimmed, stdout) catch |err| if (err == error.WriteFailed) return error.WriteFailed else try writeErr(stdout, @errorName(err));
                try stdout.flush();
            }
        } else |err| switch (err) {
            error.StreamTooLong => {
                _ = stdin.discardDelimiterInclusive('\n') catch |de| switch (de) {
                    error.EndOfStream => eof = true,
                    error.ReadFailed => return error.ReadFailed,
                };
                try writeErr(stdout, "line_too_long");
                try stdout.flush();
            },
            error.ReadFailed => return error.ReadFailed,
            error.WriteFailed => return error.OutOfMemory,
        }
        if (eof) break;
    }
}

fn writeErr(writer: *std.Io.Writer, code: []const u8) !void {
    try writer.print("{{\"ok\":false,\"error\":\"{s}\"}}\n", .{code});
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
    try std.testing.expectEqualStrings("ok:262144\n{\"ok\":false,\"error\":\"line_too_long\"}\n{\"ok\":false,\"error\":\"BadReq\"}\nok:5\n", h.w.buffered());
    r = .fixed(in_s[big.len + 1 .. big.len + 1 + MAX_LINE_BYTES + 1]);
    h.w.end = 0;
    try processNdjsonStream(std.testing.allocator, &r, &h.w, &h, H.cb);
    try std.testing.expectEqualStrings("{\"ok\":false,\"error\":\"line_too_long\"}\n", h.w.buffered());
    r = .fixed("x\n");
    h.fail = true;
    try std.testing.expectError(error.WriteFailed, processNdjsonStream(std.testing.allocator, &r, &h.w, &h, H.cb));
}
