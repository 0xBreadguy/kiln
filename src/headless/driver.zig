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

pub const MAX_VIEWPORT_DIM: i32 = 8192;
pub const MAX_VIEWPORT_PIXELS: u64 = 8192 * 4320; // 8K UHD budget
pub const MAX_PROBES_PER_SNAPSHOT: usize = 256;
pub const MAX_SEEK_FRAMES: u64 = 3_600;
pub const MAX_SETTLE_FRAMES: u64 = 600;
pub const MAX_DRAG_STEPS: u32 = 120;
pub const MAX_ACTION_DELTA: f32 = 16_384.0;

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
    output_dir_fd: std.fs.Dir,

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
    pub fn pinOutputDir(output_dir: ?[]const u8) !std.fs.Dir {
        if (output_dir) |d| {
            return if (std.fs.path.isAbsolute(d))
                try std.fs.openDirAbsolute(d, .{ .no_follow = true })
            else
                try std.fs.cwd().openDir(d, .{ .no_follow = true });
        }
        return try std.fs.cwd().openDir(".", .{ .no_follow = true });
    }

    pub fn init(allocator: std.mem.Allocator, cfg: SessionConfig, atlas_blob: ?[]const u8, app: AppCallbacks) !HeadlessDriver {
        const safe_dpr = try validateViewport(cfg.width, cfg.height, cfg.dpr);
        var out_dir_fd = try pinOutputDir(cfg.output_dir);
        errdefer out_dir_fd.close();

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

        const layout_ctx = try clay_mod.LayoutContext.init(
            allocator,
            .{ .width = logical_w, .height = logical_h },
            measure_fn,
            renderer.text_atlas,
        );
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
        self.output_dir_fd.close();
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
    /// walking every directory segment with `no_follow = true` and writing via an exclusive temp file + atomic rename.
    pub fn capturePng(self: *HeadlessDriver, rel_path: []const u8) !void {
        try png_mod.captureFramebufferPngInDir(self.allocator, self.egl.fbo, self.egl.width, self.egl.height, self.output_dir_fd, rel_path);
    }

    pub fn probePixel(self: *const HeadlessDriver, x: i32, y: i32) [4]u8 {
        return png_mod.probePixel(self.egl.fbo, self.egl.width, self.egl.height, x, y);
    }

    /// Executes a single NDJSON request line (`snapshot`, `act`, `seek`, `resize`, `export_frame`)
    /// and writes the single-line JSON response to `writer`.
    pub fn handleCommandJson(self: *HeadlessDriver, line: []const u8, writer: anytype) !void {
        const ReqField = enum { op, png, include_hidden, probe, action, target, key, frames, time_ms, settle, max_frames, width, height, dpr, dx, dy, steps, from };
        var cur = cursor_mod.Cursor{ .a = self.allocator, .rest = line };
        cur.space();
        if (!try cur.begin('{')) return writeErr(writer, "invalid_json");
        var obj = cursor_mod.Object{};
        defer obj.deinit(self.allocator);

        var op_buf: [32]u8 = undefined;
        var op: []const u8 = "";
        var png_path: ?[]u8 = null;
        defer if (png_path) |p| self.allocator.free(p);
        var include_hidden = false;
        var probes = std.ArrayList([2]i32).init(self.allocator);
        defer probes.deinit();
        var action_buf: [32]u8 = undefined;
        var action: []const u8 = "";
        var target: ?[]u8 = null;
        defer if (target) |t| self.allocator.free(t);
        var key_name: ?[]u8 = null;
        defer if (key_name) |k| self.allocator.free(k);
        var frames: ?u64 = null;
        var time_ms: ?f64 = null;
        var do_settle = false;
        var max_frames: u64 = 180;
        var width: ?i32 = null;
        var height: ?i32 = null;
        var dpr: f32 = self.dpr;
        var dx: f32 = 0;
        var dy: f32 = 0;
        var steps: u32 = 1;
        var from_uv: [2]f32 = .{ 0.5, 0.5 };

        while (try cur.field(ReqField, &obj)) |f| switch (f) {
            .op => op = try (try cur.text()).view(&op_buf),
            .png => png_path = try cur.optString(),
            .include_hidden => include_hidden = (try cur.boolean()) orelse false,
            .probe => {
                if (try cur.begin('[')) {
                    var arr = cursor_mod.Array{};
                    while (try cur.nextElement(&arr)) {
                        if (try cur.begin('[')) {
                            var pair = cursor_mod.Array{};
                            var px: i32 = 0;
                            var py: i32 = 0;
                            if (try cur.nextElement(&pair)) px = (try cur.signed(i32)) orelse 0;
                            if (try cur.nextElement(&pair)) py = (try cur.signed(i32)) orelse 0;
                            while (try cur.nextElement(&pair)) try cur.skip();
                            if (probes.items.len >= MAX_PROBES_PER_SNAPSHOT) return error.TooManyProbes;
                            try probes.append(.{ px, py });
                        }
                    }
                }
            },
            .action => action = try (try cur.text()).view(&action_buf),
            .target => target = try cur.optString(),
            .key => key_name = try cur.optString(),
            .frames => frames = try cur.uint(u64, MAX_SEEK_FRAMES),
            .time_ms => time_ms = try cur.real(),
            .settle => do_settle = (try cur.boolean()) orelse false,
            .max_frames => max_frames = (try cur.uint(u64, MAX_SETTLE_FRAMES)) orelse 180,
            .width => width = try cur.signed(i32),
            .height => height = try cur.signed(i32),
            .dpr => dpr = (try cur.real32()) orelse return error.InvalidDimensions,
            .dx => dx = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .dy => dy = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, -MAX_ACTION_DELTA, MAX_ACTION_DELTA),
            .steps => steps = @max(1, (try cur.uint(u32, MAX_DRAG_STEPS)) orelse 1),
            .from => {
                if (try cur.begin('[')) {
                    var pair = cursor_mod.Array{};
                    if (try cur.nextElement(&pair)) from_uv[0] = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, 0.0, 1.0);
                    if (try cur.nextElement(&pair)) from_uv[1] = std.math.clamp((try cur.real32()) orelse return error.InvalidActionParam, 0.0, 1.0);
                    while (try cur.nextElement(&pair)) try cur.skip();
                }
            },
        };

        if (std.mem.eql(u8, op, "snapshot")) {
            if (self.clock.frame_index == 0) self.stepOne();
            if (png_path) |p| try self.capturePng(p);
            try writer.print(
                "{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"settled\":{},\"draws\":{d},\"vram_bytes\":{d},\"focus\":",
                .{
                    self.clock.frame_index,
                    self.clock.timeMs(),
                    self.egl.width,
                    self.egl.height,
                    self.dpr,
                    self.settled,
                    self.renderer.draws,
                    self.renderer.textures.total_vram_bytes,
                },
            );
            if (self.semantics.focus_id) |fid| {
                try std.json.encodeJsonString(fid, .{}, writer);
            } else try writer.writeAll("null");
            if (png_path) |p| {
                try writer.writeAll(",\"png\":");
                try std.json.encodeJsonString(p, .{}, writer);
            }
            if (probes.items.len > 0) {
                try writer.writeAll(",\"probes\":[");
                for (probes.items, 0..) |pt, pi| {
                    if (pi > 0) try writer.writeByte(',');
                    const px = self.probePixel(pt[0], pt[1]);
                    try writer.print("[{d},{d},{d},{d}]", .{ px[0], px[1], px[2], px[3] });
                }
                try writer.writeByte(']');
            }
            try writer.writeAll(",\"nodes\":");
            try self.semantics.writeNodesJson(writer, include_hidden);
            try writer.writeAll("}\n");
            return;
        }

        if (std.mem.eql(u8, op, "seek")) {
            var steps_taken: u64 = 0;
            if (time_ms) |ms| {
                self.clock.seekTimeMs(ms);
                self.stepOne();
                steps_taken = 1;
            } else if (frames) |n| {
                self.seekFrames(n);
                steps_taken = n;
            }
            if (do_settle) steps_taken += self.settle(max_frames);
            try writer.print(
                "{{\"ok\":true,\"frame\":{d},\"time_ms\":{d:.2},\"settled\":{},\"steps_taken\":{d}}}\n",
                .{ self.clock.frame_index, self.clock.timeMs(), self.settled, steps_taken },
            );
            return;
        }

        if (std.mem.eql(u8, op, "resize")) {
            const nw = width orelse return writeErr(writer, "missing_dimensions");
            const nh = height orelse return writeErr(writer, "missing_dimensions");
            try self.resize(nw, nh, dpr);
            self.stepOne();
            try writer.print(
                "{{\"ok\":true,\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}}}}\n",
                .{ self.egl.width, self.egl.height, self.dpr },
            );
            return;
        }

        if (std.mem.eql(u8, op, "export_frame")) {
            const p = png_path orelse return writeErr(writer, "missing_png_path");
            const prev_w = self.egl.width;
            const prev_h = self.egl.height;
            const prev_dpr = self.dpr;
            const prev_frame = self.clock.frame_index;
            var timer = std.time.Timer.start() catch null;

            errdefer {
                const need_resize = self.egl.width != prev_w or self.egl.height != prev_h or self.dpr != prev_dpr;
                if (need_resize) self.resize(prev_w, prev_h, prev_dpr) catch {};
                self.clock.seekFrame(prev_frame);
                if (need_resize or time_ms != null) self.renderCurrent();
            }

            if (width != null and height != null) try self.resize(width.?, height.?, dpr);
            if (time_ms) |ms| self.clock.seekTimeMs(ms);
            self.stepOne();
            const exported_frame = self.clock.frame_index;
            try self.capturePng(p);
            const render_ms = if (timer) |*t| loop_mod.FrameTelemetry.nsToMs(t.read()) else 0.0;

            const resized_back = self.egl.width != prev_w or self.egl.height != prev_h or self.dpr != prev_dpr;
            if (resized_back) {
                try self.resize(prev_w, prev_h, prev_dpr);
            }
            self.clock.seekFrame(prev_frame);
            if (resized_back or time_ms != null) {
                // Re-render restored dimensions/frame so FBO and semantic bounds stay valid for subsequent snapshots.
                self.renderCurrent();
            }

            try writer.print("{{\"ok\":true,\"frame\":{d},\"png\":", .{exported_frame});
            try std.json.encodeJsonString(p, .{}, writer);
            try writer.print(",\"render_ms\":{d:.2}}}\n", .{render_ms});
            return;
        }

        if (std.mem.eql(u8, op, "act")) {
            if (self.clock.frame_index == 0) self.stepOne();
            if (std.mem.eql(u8, action, "click") or std.mem.eql(u8, action, "drag")) {
                const tid = target orelse return writeErr(writer, "missing_target");
                const node = self.semantics.find(tid) orelse return writeErr(writer, "target_not_found");
                if (!node.visible) return writeErr(writer, "target_clipped");
                if (node.disabled) return writeErr(writer, "target_disabled");

                const start_x = node.bounds.x + node.bounds.w * from_uv[0];
                const start_y = node.bounds.y + node.bounds.h * from_uv[1];
                self.dispatchPointer(.pointer_move, start_x, start_y, .{ 0, 0 }, 0);
                self.dispatchPointer(.pointer_down, start_x, start_y, .{ 0, 0 }, 1);
                if (std.mem.eql(u8, action, "drag")) {
                    for (1..steps + 1) |si| {
                        const frac = @as(f32, @floatFromInt(si)) / @as(f32, @floatFromInt(steps));
                        const nx = start_x + dx * frac;
                        const ny = start_y + dy * frac;
                        self.dispatchPointer(.pointer_move, nx, ny, .{ dx / @as(f32, @floatFromInt(steps)), dy / @as(f32, @floatFromInt(steps)) }, 1);
                        self.stepOne();
                    }
                    self.dispatchPointer(.pointer_up, start_x + dx, start_y + dy, .{ 0, 0 }, 1);
                } else {
                    self.dispatchPointer(.pointer_up, start_x, start_y, .{ 0, 0 }, 1);
                }
                self.stepOne();
                try writer.print(
                    "{{\"ok\":true,\"frame\":{d},\"hit_pos\":[{d:.1},{d:.1}],\"settled\":{}}}\n",
                    .{ self.clock.frame_index, start_x, start_y, self.settled },
                );
                return;
            }
            if (std.mem.eql(u8, action, "key")) {
                const kname = key_name orelse return writeErr(writer, "missing_key");
                const parsed_key = host_mod.Key.fromName(kname);
                if (self.app.on_event) |cb| cb(self.app.ctx, .{ .key_down = .{ .key = parsed_key, .repeat = false, .mods = .{} } });
                self.stepOne();
                try writer.print("{{\"ok\":true,\"frame\":{d},\"settled\":{}}}\n", .{ self.clock.frame_index, self.settled });
                return;
            }
            return writeErr(writer, "unknown_action");
        }

        return writeErr(writer, "unknown_op");
    }

    fn dispatchPointer(
        self: *HeadlessDriver,
        kind: enum { pointer_move, pointer_down, pointer_up },
        x: f32,
        y: f32,
        delta: [2]f32,
        button: u8,
    ) void {
        self.layout_ctx.setPointerState(x, y, kind == .pointer_down or (kind == .pointer_move and button != 0));
        const vp_kind: @TypeOf(@as(@import("../gfx/viewport.zig").ViewportInput, undefined).kind) = switch (kind) {
            .pointer_move => .pointer_move,
            .pointer_down => .pointer_down,
            .pointer_up => .pointer_up,
        };
        const handled = self.renderer.routeViewportInput(vp_kind, x, y, delta, button, 0);
        if (!handled) {
            if (self.app.on_event) |cb| {
                const ev: host_mod.Event = switch (kind) {
                    .pointer_move => .{ .pointer_move = .{ .x = x, .y = y, .dx = delta[0], .dy = delta[1] } },
                    .pointer_down => .{ .pointer_down = .{ .x = x, .y = y, .button = @enumFromInt(@min(button, 2)), .mods = .{} } },
                    .pointer_up => .{ .pointer_up = .{ .x = x, .y = y, .button = @enumFromInt(@min(button, 2)), .mods = .{} } },
                };
                cb(self.app.ctx, ev);
            }
        }
    }

    pub fn runStdioLoop(self: *HeadlessDriver) !void {
        var br = std.io.bufferedReader(std.io.getStdIn().reader());
        var bw = std.io.bufferedWriter(std.io.getStdOut().writer());
        const stdin = br.reader();
        const stdout = bw.writer();
        var line_buf = std.ArrayList(u8).init(self.allocator);
        defer line_buf.deinit();

        while (true) {
            line_buf.clearRetainingCapacity();
            stdin.streamUntilDelimiter(line_buf.writer(), '\n', 256 * 1024) catch |err| switch (err) {
                error.EndOfStream => {
                    if (line_buf.items.len == 0) break;
                },
                error.StreamTooLong => {
                    stdin.skipUntilDelimiterOrEof('\n') catch {};
                    try stdout.writeAll("{\"ok\":false,\"error\":\"line_too_long\"}\n");
                    try bw.flush();
                    continue;
                },
                else => return err,
            };
            const trimmed = std.mem.trim(u8, line_buf.items, " \t\r\n");
            if (trimmed.len == 0) continue;
            self.handleCommandJson(trimmed, stdout) catch |err| {
                try stdout.print("{{\"ok\":false,\"error\":\"{s}\"}}\n", .{@errorName(err)});
            };
            try bw.flush();
        }
    }
};

fn writeErr(writer: anytype, code: []const u8) !void {
    try writer.print("{{\"ok\":false,\"error\":\"{s}\"}}\n", .{code});
}

test "pinOutputDir pins null default CWD against subsequent chdir" {
    var orig_cwd = try std.fs.cwd().openDir(".", .{});
    defer {
        orig_cwd.setAsCwd() catch {};
        orig_cwd.close();
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.makeDir("dir_a");
    try tmp.dir.makeDir("dir_b");
    var dir_a = try tmp.dir.openDir("dir_a", .{});
    defer dir_a.close();
    var dir_b = try tmp.dir.openDir("dir_b", .{});
    defer dir_b.close();

    try dir_a.setAsCwd();
    var pinned = try HeadlessDriver.pinOutputDir(null);
    defer pinned.close();

    // Relocate process CWD after pinning; writes must still land inside dir_a, never dir_b.
    try dir_b.setAsCwd();
    try png_mod.writeBytesAtomicInDir(pinned, "captured.png", "PNG");

    const landed = try dir_a.readFileAlloc(std.testing.allocator, "captured.png", 64);
    defer std.testing.allocator.free(landed);
    try std.testing.expectEqualStrings("PNG", landed);
    try std.testing.expectError(error.FileNotFound, dir_b.openFile("captured.png", .{}));
}
