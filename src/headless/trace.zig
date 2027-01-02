//! Versioned privacy-aware KTR1 NDJSON interaction traces, deterministic replay
//! with first-divergence reporting, golden PNG diffs, and a bounded ddmin shrinker.
const std = @import("std");
const cursor_mod = @import("kiln-core").json.cursor;
const session_mod = @import("session.zig");
const png_mod = @import("png.zig");
const semantics_mod = @import("../layout/semantics.zig");
const tmp_name = @import("../tmp_name.zig");

pub const TRACE_VERSION: u32 = 1;
pub const TRACE_FORMAT: []const u8 = "KTR1";
pub const MAX_TRACE_ENTRIES: usize = 8192;
pub const MAX_TRACE_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_TRACE_NODES: usize = 4096;
pub const MAX_SHRINK_ITERS: usize = 4096;
pub const MAX_ATLAS_HASH_BYTES: usize = 128;

pub const TraceHeader = struct {
    seed: u64 = 0,
    fps_num: u64 = 60,
    fps_den: u64 = 1,
    viewport_w: i32 = 0,
    viewport_h: i32 = 0,
    dpr: f32 = 1,
    atlas_hash: []u8 = &.{},
    redacted: bool = true,
};

pub const TraceNode = struct {
    id: []u8,
    role: []u8,
    label: []u8,
    value: []u8,
    bounds: [4]f32 = .{ 0, 0, 0, 0 },
    visible: bool = true,
    occluded: bool = false,
    focused: bool = false,
    disabled: bool = false,
};

pub const Checkpoint = struct {
    seq: u64 = 0,
    sim_index: u64 = 0,
    session_cursor: u64 = 0,
    present_ordinal: u64 = 0,
    record_ordinal: ?u64 = null,
    focus: ?[]u8 = null,
    settled: bool = false,
    draws: u32 = 0,
    node_count: u32 = 0,
    nodes_hash: []u8 = &.{},
    nodes: []TraceNode = &.{},
    png: ?[]u8 = null,
    tolerance: u8 = 0,
    truncated: bool = false,
};

pub const CmdStep = struct {
    seq: u64 = 0,
    cmd: []u8,
};

pub const TraceEntry = union(enum) {
    cmd: CmdStep,
    checkpoint: Checkpoint,
};

pub const Trace = struct {
    allocator: std.mem.Allocator,
    header: TraceHeader,
    entries: []TraceEntry,

    pub fn deinit(self: *Trace) void {
        self.allocator.free(self.header.atlas_hash);
        for (self.entries) |*e| freeEntry(self.allocator, e);
        self.allocator.free(self.entries);
        self.* = undefined;
    }
};

pub const PixelDiffStats = struct {
    max_channel_delta: u8 = 0,
    differing_pixels: u64 = 0,
    rmse: f64 = 0,
    first_diff_pixel: [2]u32 = .{ 0, 0 },
};

pub const DivergenceKind = enum {
    command_error,
    semantic_node,
    bounds,
    batch_break,
    pixel_diff,
    truncated,
};

pub const Divergence = struct {
    step_index: usize,
    sim_index: u64,
    kind: DivergenceKind,
    element_id: []u8 = &.{},
    detail: []u8 = &.{},
    expected_draws: u32 = 0,
    actual_draws: u32 = 0,
    pixel_diff: ?PixelDiffStats = null,
};

pub const ReplayReport = struct {
    allocator: std.mem.Allocator,
    ok: bool = true,
    steps_replayed: usize = 0,
    first_divergence: ?Divergence = null,

    pub fn deinit(self: *ReplayReport) void {
        if (self.first_divergence) |*d| {
            self.allocator.free(d.element_id);
            self.allocator.free(d.detail);
        }
        self.* = undefined;
    }

    pub fn writeJson(self: *const ReplayReport, writer: *std.Io.Writer) !void {
        try writer.print("{{\"ok\":{},\"steps_replayed\":{d}", .{ self.ok, self.steps_replayed });
        if (self.first_divergence) |d| try writeDivergenceJson(writer, d);
        try writer.writeAll("}\n");
    }
};

pub const ReplayOptions = struct {
    capture_dir: ?std.Io.Dir = null,
    output_dir: ?std.Io.Dir = null,
    /// Hash of the replay atlas, required when a trace declares an atlas hash.
    atlas_hash: ?[]const u8 = null,
    /// Explicitly opt out of verifying golden PNGs.
    skip_pixel_diff: bool = false,
    /// Fallback per-channel tolerance when a checkpoint omits `"tolerance"` (or sets `0`).
    pixel_tolerance: u8 = 0,
    /// Cross-GPU per-channel RGBA tolerance floor (`0` = bit-exact; `1` tolerates 1-LSB
    /// rounding/dithering differences across GPU drivers). Applied as
    /// `@max(checkpoint_or_pixel_tolerance, max_channel_delta)`.
    max_channel_delta: u8 = 0,
    write_diff_png: bool = false,
    diff_png_path: []const u8 = "diff.png",
};

pub const ShrinkOracle = *const fn (ctx: *anyopaque, steps: []const TraceEntry) bool;

pub const ShrunkTrace = struct {
    trace: Trace,
    original_steps: usize,
    shrunk_steps: usize,
    oracle_calls: usize,
};

pub const TraceRecorder = struct {
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    session: *session_mod.AgentSession,
    header: TraceHeader,
    seq: u64 = 0,
    wrote_header: bool = false,
    last_png: ?[]const u8 = null,
    last_tolerance: u8 = 0,
    err: ?anyerror = null,
    prev_on_frame_observed: ?*const fn (ctx: *anyopaque, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) void = null,
    prev_observe_ctx: ?*anyopaque = null,

    pub fn start(self: *TraceRecorder) !void {
        if (self.wrote_header) return;
        try writeHeader(self.writer, self.header);
        self.wrote_header = true;
    }

    pub fn recordCommand(self: *TraceRecorder, line: []const u8) !void {
        if (self.err) |err| return err;
        var command: std.Io.Writer.Allocating = .init(self.allocator);
        defer command.deinit();
        try writeRedactedCmd(self.allocator, &command.writer, self.session, line);
        try self.start();
        try self.writer.print("{{\"kind\":\"cmd\",\"seq\":{d},\"cmd\":{s}}}\n", .{ self.seq, command.written() });
    }

    /// Records `line` and dispatches it through `self.session.handleCommandJson` with `attach(hooks)`.
    /// Lines rejected by `recordCommand` (malformed JSON or unknown fields) return an error without
    /// dispatching to `self.session` so accepted commands are never missing from the trace.
    pub fn handleCommandJson(self: *TraceRecorder, hooks: session_mod.BackendHooks, line: []const u8, writer: *std.Io.Writer) !void {
        try self.recordCommand(line);
        try self.session.handleCommandJson(self.attach(hooks), line, writer);
    }

    pub fn finish(self: *TraceRecorder) !void {
        if (self.err) |err| return err;
        try self.start();
        try self.writer.flush();
    }

    pub fn observe(raw: *anyopaque, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) void {
        const self: *TraceRecorder = @ptrCast(@alignCast(raw));
        if (self.prev_on_frame_observed) |prev| prev(self.prev_observe_ctx.?, obs, sem);
        self.writeCheckpoint(obs, sem) catch |err| {
            self.err = err;
        };
    }

    pub fn writeCheckpoint(self: *TraceRecorder, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) !void {
        if (self.err) |err| return err;
        try self.start();
        try writeCheckpointLineFixed(self.allocator, self.writer, self.seq, obs, sem, self.last_png, self.last_tolerance);
        self.seq += 1;
        self.last_png = null;
    }

    /// Wraps `hooks` so observed frames record trace checkpoints while forwarding to any prior
    /// `on_frame_observed` callback already installed on `hooks`. No-ops if `self` is already
    /// anywhere in the observer chain so nested re-attachment cannot cycle.
    pub fn attach(self: *TraceRecorder, hooks: session_mod.BackendHooks) session_mod.BackendHooks {
        if (self.inObserverChain(hooks)) return hooks;
        var out = hooks;
        self.prev_on_frame_observed = hooks.on_frame_observed;
        self.prev_observe_ctx = if (hooks.on_frame_observed != null) (hooks.observe_ctx orelse hooks.ctx) else null;
        out.on_frame_observed = observe;
        out.observe_ctx = self;
        return out;
    }

    fn inObserverChain(self: *const TraceRecorder, hooks: session_mod.BackendHooks) bool {
        var cur_fn = hooks.on_frame_observed;
        var cur_ctx: ?*anyopaque = hooks.observe_ctx orelse hooks.ctx;
        while (cur_fn == &observe) {
            const rec: *const TraceRecorder = @ptrCast(@alignCast(cur_ctx orelse return false));
            if (rec == self) return true;
            cur_fn = rec.prev_on_frame_observed;
            cur_ctx = rec.prev_observe_ctx;
        }
        return false;
    }
};

fn writeHeader(writer: *std.Io.Writer, h: TraceHeader) !void {
    try writer.print(
        "{{\"trace_version\":{d},\"format\":\"{s}\",\"seed\":{d},\"fps_num\":{d},\"fps_den\":{d},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"atlas_hash\":",
        .{ TRACE_VERSION, TRACE_FORMAT, h.seed, h.fps_num, h.fps_den, h.viewport_w, h.viewport_h, h.dpr },
    );
    try std.json.Stringify.encodeJsonString(h.atlas_hash, .{}, writer);
    try writer.print(",\"redacted\":{}}}\n", .{h.redacted});
}

const CommandField = enum {
    op,
    action,
    target,
    ref,
    key,
    text,
    value,
    delta,
    mods,
    dx,
    dy,
    steps,
    from,
    move_to,
    args,
    png,
    include_hidden,
    include_snapshot,
    probe,
    probes,
    frames,
    time_ms,
    settle,
    max_frames,
    width,
    height,
    dpr,
    role,
    id_prefix,
    visible,
    occluded,
    disabled,
    focused,
    limit,
    until,
    exists,
    label,
    x,
    y,
    min_contrast,
    min_body_contrast,
    max_clipped,
};

const CommandFields = std.EnumArray(CommandField, ?[]const u8);
const TargetPrivacy = enum { absent, public, redacted, omit };

fn writeRedactedCmd(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    session: *const session_mod.AgentSession,
    line: []const u8,
) !void {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (trimmed.len > MAX_TRACE_LINE_BYTES or std.mem.findScalar(u8, trimmed, '\n') != null) return error.MalformedTrace;
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = trimmed };
    try writeCommandObject(writer, &cur, session, !session.observed or session.semantics.truncated, 0);
    try cur.finish();
}

fn writeCommandObject(
    writer: *std.Io.Writer,
    cur: *cursor_mod.Cursor,
    session: *const session_mod.AgentSession,
    stale: bool,
    depth: usize,
) anyerror!void {
    if (depth > 32 or !try cur.begin('{')) return error.MalformedTrace;
    var obj = cursor_mod.Object{};
    defer obj.deinit(cur.a);
    var fields = CommandFields.initFill(null);
    while (try cur.field(CommandField, &obj)) |field| fields.set(field, try captureRaw(cur));
    try rejectExtraFields(&obj);

    // The initial act advances simulation before delivering its first step.
    const needs_initial_tick = depth == 0 and session.clock.frame_index == 0 and commandStringIs(cur.a, fields.get(.op), "act");
    const unverified = stale or needs_initial_tick;
    const target = try commandTargetPrivacy(cur.a, session, fields.get(.target));
    const ref = try commandTargetPrivacy(cur.a, session, fields.get(.ref));
    const mask = unverified or commandPayloadPrivate(cur.a, session, fields, target, ref);
    try writer.writeByte('{');
    var first = true;
    for (std.enums.values(CommandField)) |field| {
        const raw = fields.get(field) orelse continue;
        if (field == .target and target == .omit or field == .ref and ref == .omit) continue;
        if (!first) try writer.writeByte(',');
        first = false;
        try writer.print("\"{s}\":", .{@tagName(field)});
        switch (field) {
            .text, .value, .key => try writer.writeAll(if (mask) "\"[redacted]\"" else raw),
            .args => try writer.writeAll(if (mask) "[\"[redacted]\"]" else raw),
            .steps => try writeCommandSteps(writer, cur.a, raw, session, unverified, depth),
            else => try writer.writeAll(raw),
        }
    }
    try writer.writeByte('}');
}

fn writeCommandSteps(
    writer: *std.Io.Writer,
    allocator: std.mem.Allocator,
    raw: []const u8,
    session: *const session_mod.AgentSession,
    stale: bool,
    depth: usize,
) !void {
    if (raw[0] != '[') return switch (raw[0]) {
        '-', '0'...'9', 'n' => writer.writeAll(raw),
        else => error.MalformedTrace,
    };
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = raw[1..] };
    var arr = cursor_mod.Array{};
    try writer.writeByte('[');
    var index: usize = 0;
    while (try cur.nextElement(&arr)) : (index += 1) {
        if (index != 0) try writer.writeByte(',');
        // An earlier step can change privacy or focus before this step runs.
        try writeCommandObject(writer, &cur, session, stale or index != 0, depth + 1);
    }
    try cur.finish();
    try writer.writeByte(']');
}

fn commandTargetPrivacy(
    allocator: std.mem.Allocator,
    session: *const session_mod.AgentSession,
    raw: ?[]const u8,
) !TargetPrivacy {
    const bytes = raw orelse return .absent;
    if (std.mem.eql(u8, bytes, "null")) return .absent;
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = bytes };
    const query = (try cur.optString()) orelse return .omit;
    defer allocator.free(query);
    for (session.semantics.nodes.items) |n| {
        if (n.privacy == .hidden and (std.mem.eql(u8, query, n.id) or std.mem.eql(u8, query, n.label))) return .omit;
    }
    return switch (session.semantics.resolveTarget(query)) {
        .found => |n| if (n.privacy != .public or (!n.visible and session.app.scroll_into_view != null)) .redacted else .public,
        else => if (!session.observed or session.semantics.truncated) .omit else .redacted,
    };
}

fn commandPayloadPrivate(
    allocator: std.mem.Allocator,
    session: *const session_mod.AgentSession,
    fields: CommandFields,
    target: TargetPrivacy,
    ref: TargetPrivacy,
) bool {
    if (target == .redacted or target == .omit or ref == .redacted or ref == .omit) return true;
    if ((target == .public or ref == .public) and !commandStringIs(allocator, fields.get(.action), "key")) return false;
    if (session.semantics.focus_privacy != .public) return true;
    const id = session.semantics.focus_id orelse return false;
    const node = session.semantics.find(id) orelse return true;
    return node.privacy != .public;
}

fn commandStringIs(allocator: std.mem.Allocator, raw: ?[]const u8, comptime expected: []const u8) bool {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = raw orelse return false };
    var buf: [expected.len]u8 = undefined;
    const s = cur.text() catch return false;
    return std.mem.eql(u8, s.view(&buf) catch return false, expected);
}

fn captureRaw(cur: *cursor_mod.Cursor) ![]const u8 {
    cur.space();
    const start = cur.rest;
    try cur.skip();
    const n = start.len - cur.rest.len;
    return start[0..n];
}

fn publicNodeValue(n: semantics_mod.ResolvedNode) []const u8 {
    return if (n.privacy == .secret) semantics_mod.REDACTED_VALUE else n.value;
}

fn writeCheckpointLineFixed(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    seq: u64,
    obs: session_mod.FrameObservation,
    sem: *const semantics_mod.SemanticTree,
    png: ?[]const u8,
    tolerance: u8,
) !void {
    var nodes_json: std.Io.Writer.Allocating = .init(allocator);
    defer nodes_json.deinit();
    var count: u32 = 0;
    var hash = std.hash.Wyhash.init(0x4B54_5231);
    try nodes_json.writer.writeByte('[');
    var first = true;
    for (sem.nodes.items) |n| {
        if (n.privacy == .hidden) continue;
        if (!first) try nodes_json.writer.writeByte(',');
        first = false;
        try writeTraceNodeJson(&nodes_json.writer, n);
        hashNode(&hash, n);
        count += 1;
    }
    try nodes_json.writer.writeByte(']');
    try writer.print("{{\"kind\":\"checkpoint\",\"seq\":{d},\"obs\":{{\"sim_index\":{d},\"session_cursor\":{d},\"present_ordinal\":{d},\"record_ordinal\":", .{
        seq, obs.sim_index, obs.session_cursor, obs.present_ordinal,
    });
    if (obs.record_ordinal) |r| try writer.print("{d}", .{r}) else try writer.writeAll("null");
    try writer.writeAll("},\"focus\":");
    if (sem.publicFocusId()) |fid| try std.json.Stringify.encodeJsonString(fid, .{}, writer) else try writer.writeAll("null");
    try writer.print(",\"settled\":{},\"draws\":{d},\"truncated\":{},\"node_count\":{d},\"nodes_hash\":\"{x:0>16}\",\"nodes\":{s}", .{
        obs.settled, obs.draws, obs.truncated or sem.truncated, count, hash.final(), nodes_json.written(),
    });
    if (png) |p| {
        try writer.writeAll(",\"png\":");
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
        try writer.print(",\"tolerance\":{d}", .{tolerance});
    }
    try writer.writeAll("}\n");
}

fn hashNode(hash: *std.hash.Wyhash, n: semantics_mod.ResolvedNode) void {
    hash.update(n.id);
    hash.update(n.role.name());
    hash.update(n.label);
    hash.update(publicNodeValue(n));
}

fn writeTraceNodeJson(writer: *std.Io.Writer, n: semantics_mod.ResolvedNode) !void {
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.print(",\"role\":\"{s}\",\"label\":", .{n.role.name()});
    try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(publicNodeValue(n), .{}, writer);
    try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}}}", .{
        n.bounds.x, n.bounds.y, n.bounds.w, n.bounds.h, n.visible, n.occluded, n.focused, n.disabled,
    });
}

fn freeEntry(allocator: std.mem.Allocator, e: *TraceEntry) void {
    switch (e.*) {
        .cmd => |c| allocator.free(c.cmd),
        .checkpoint => |*cp| freeCheckpoint(allocator, cp),
    }
}

fn freeCheckpoint(allocator: std.mem.Allocator, cp: *Checkpoint) void {
    if (cp.focus) |f| allocator.free(f);
    allocator.free(cp.nodes_hash);
    if (cp.png) |p| allocator.free(p);
    for (cp.nodes) |n| freeNode(allocator, n);
    allocator.free(cp.nodes);
}

fn freeNode(allocator: std.mem.Allocator, n: TraceNode) void {
    allocator.free(n.id);
    allocator.free(n.role);
    allocator.free(n.label);
    allocator.free(n.value);
}

pub fn parseTrace(allocator: std.mem.Allocator, bytes: []const u8) !Trace {
    var entries: std.ArrayList(TraceEntry) = .empty;
    errdefer {
        for (entries.items) |*e| freeEntry(allocator, e);
        entries.deinit(allocator);
    }
    var header: ?TraceHeader = null;
    errdefer if (header) |*h| allocator.free(h.atlas_hash);
    var it = std.mem.splitScalar(u8, bytes, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (line.len > MAX_TRACE_LINE_BYTES) return error.TraceLineTooLong;
        if (header == null) {
            header = parseHeader(allocator, line) catch |err| return mapParseErr(err);
            continue;
        }
        if (entries.items.len >= MAX_TRACE_ENTRIES) return error.TraceTooLarge;
        try entries.ensureUnusedCapacity(allocator, 1);
        entries.appendAssumeCapacity(parseEntry(allocator, line) catch |err| return mapParseErr(err));
    }
    const h = header orelse return error.MalformedTrace;
    return .{ .allocator = allocator, .header = h, .entries = try entries.toOwnedSlice(allocator) };
}

pub const TraceReader = struct {
    trace: Trace,

    pub fn init(allocator: std.mem.Allocator, bytes: []const u8) !TraceReader {
        return .{ .trace = try parseTrace(allocator, bytes) };
    }

    pub fn deinit(self: *TraceReader) void {
        self.trace.deinit();
    }
};

fn mapParseErr(err: anyerror) anyerror {
    return switch (err) {
        error.OutOfMemory, error.UnsupportedTraceVersion, error.TraceTooLarge, error.TraceLineTooLong, error.MalformedTrace => err,
        else => error.MalformedTrace,
    };
}

fn rejectExtraFields(obj: *const cursor_mod.Object) !void {
    if (obj.extra.len != 0 or obj.extra.map.count() != 0) return error.MalformedTrace;
}

fn fieldBit(field: anytype) u64 {
    return @as(u64, 1) << @as(u6, @intCast(@backingInt(field)));
}

fn parseUnsigned(raw: []const u8, comptime T: type) !T {
    if (raw.len == 0 or raw[0] < '0' or raw[0] > '9') return error.MalformedTrace;
    return std.fmt.parseInt(T, raw, 10) catch error.MalformedTrace;
}

fn parseOptionalString(cur: *cursor_mod.Cursor) !?[]u8 {
    if (std.mem.startsWith(u8, cur.rest, "null")) {
        try cur.skip();
        return null;
    }
    if (cur.rest.len == 0 or cur.rest[0] != '"') return error.MalformedTrace;
    return try (try cur.text()).dupe(cur.a);
}

fn parseHeader(allocator: std.mem.Allocator, line: []const u8) !TraceHeader {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = line };
    cur.space();
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { trace_version, format, seed, fps_num, fps_den, viewport, atlas_hash, redacted };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var h = TraceHeader{ .atlas_hash = try allocator.dupe(u8, "") };
    errdefer allocator.free(h.atlas_hash);
    var version: ?u32 = null;
    var format_ok = false;
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .trace_version => version = try cur.uint(u32, 1_000_000),
        .format => format_ok = try readFormat(&cur),
        .seed => h.seed = (try cur.uint(u64, std.math.maxInt(u64))) orelse 0,
        .fps_num => h.fps_num = try parseUnsigned(try captureRaw(&cur), u64),
        .fps_den => h.fps_den = try parseUnsigned(try captureRaw(&cur), u64),
        .viewport => try parseViewport(&cur, &h),
        .atlas_hash => {
            const next: []u8 = (try parseOptionalString(&cur)) orelse &.{};
            allocator.free(h.atlas_hash);
            h.atlas_hash = next;
        },
        .redacted => h.redacted = (try cur.boolean()) orelse true,
    };
    try rejectExtraFields(&obj);
    try cur.finish();
    if (version == null or version.? != TRACE_VERSION) return error.UnsupportedTraceVersion;
    if (!format_ok) return error.MalformedTrace;
    if (h.atlas_hash.len > MAX_ATLAS_HASH_BYTES) return error.MalformedTrace;
    return h;
}

fn readFormat(cur: *cursor_mod.Cursor) !bool {
    var buf: [8]u8 = undefined;
    const s = try cur.text();
    return std.mem.eql(u8, s.view(&buf) catch "", TRACE_FORMAT);
}

fn parseViewport(cur: *cursor_mod.Cursor, h: *TraceHeader) !void {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { w, h, dpr };
    var obj = cursor_mod.Object{};
    defer obj.deinit(cur.a);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .w => h.viewport_w = try parseUnsigned(try captureRaw(cur), i32),
        .h => h.viewport_h = try parseUnsigned(try captureRaw(cur), i32),
        .dpr => h.dpr = (try cur.real32()) orelse return error.MalformedTrace,
    };
    try rejectExtraFields(&obj);
    const required = fieldBit(Field.w) | fieldBit(Field.h) | fieldBit(Field.dpr);
    if (obj.seen & required != required) return error.MalformedTrace;
}

fn parseEntry(allocator: std.mem.Allocator, line: []const u8) !TraceEntry {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = line };
    cur.space();
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { kind, seq, cmd, obs, focus, settled, draws, truncated, node_count, nodes_hash, nodes, png, tolerance };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var kind: ?std.meta.Tag(TraceEntry) = null;
    var seq: ?u64 = null;
    var cmd: ?[]u8 = null;
    errdefer if (cmd) |c| allocator.free(c);
    var cp = Checkpoint{};
    errdefer freeCheckpoint(allocator, &cp);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .kind => kind = try parseKind(&cur),
        .seq => seq = try parseUnsigned(try captureRaw(&cur), u64),
        .cmd => cmd = try parseCommandRaw(allocator, &cur),
        .obs => try parseObs(&cur, &cp),
        .focus => cp.focus = try parseOptionalString(&cur),
        .settled => cp.settled = (try cur.boolean()) orelse return error.MalformedTrace,
        .draws => cp.draws = (try cur.uint(u32, std.math.maxInt(u32))) orelse return error.MalformedTrace,
        .truncated => cp.truncated = (try cur.boolean()) orelse return error.MalformedTrace,
        .node_count => cp.node_count = try parseUnsigned(try captureRaw(&cur), u32),
        .nodes_hash => cp.nodes_hash = try cur.string(),
        .nodes => cp.nodes = try parseNodes(allocator, &cur),
        .png => cp.png = try parseOptionalString(&cur),
        .tolerance => cp.tolerance = (try cur.uint(u8, 255)) orelse 0,
    };
    try rejectExtraFields(&obj);
    try cur.finish();
    const entry_seq = seq orelse return error.MalformedTrace;
    switch (kind orelse return error.MalformedTrace) {
        .cmd => {
            const required = fieldBit(Field.kind) | fieldBit(Field.seq) | fieldBit(Field.cmd);
            if (obj.seen != required) return error.MalformedTrace;
            return .{ .cmd = .{ .seq = entry_seq, .cmd = cmd.? } };
        },
        .checkpoint => {
            const required = fieldBit(Field.obs) | fieldBit(Field.nodes) | fieldBit(Field.node_count);
            if (obj.seen & required != required or cmd != null or cp.node_count != cp.nodes.len) return error.MalformedTrace;
            cp.seq = entry_seq;
            return .{ .checkpoint = cp };
        },
    }
}

fn parseKind(cur: *cursor_mod.Cursor) !std.meta.Tag(TraceEntry) {
    var buf: [16]u8 = undefined;
    const s = try cur.text();
    const name = s.view(&buf) catch return error.MalformedTrace;
    return std.meta.stringToEnum(std.meta.Tag(TraceEntry), name) orelse error.MalformedTrace;
}

fn parseCommandRaw(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) ![]u8 {
    const raw = try captureRaw(cur);
    if (raw[0] != '{') return error.MalformedTrace;
    return try allocator.dupe(u8, raw);
}

fn parseObs(cur: *cursor_mod.Cursor, cp: *Checkpoint) !void {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { sim_index, session_cursor, present_ordinal, record_ordinal };
    var obj = cursor_mod.Object{};
    defer obj.deinit(cur.a);
    while (try cur.field(Field, &obj)) |f| {
        const raw = try captureRaw(cur);
        if (f == .record_ordinal and std.mem.eql(u8, raw, "null")) continue;
        const count = try parseUnsigned(raw, u64);
        switch (f) {
            .sim_index => cp.sim_index = count,
            .session_cursor => cp.session_cursor = count,
            .present_ordinal => cp.present_ordinal = count,
            .record_ordinal => cp.record_ordinal = count,
        }
    }
    try rejectExtraFields(&obj);
    const required = fieldBit(Field.sim_index) | fieldBit(Field.session_cursor) | fieldBit(Field.present_ordinal);
    if (obj.seen & required != required) return error.MalformedTrace;
}

fn parseNodes(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) ![]TraceNode {
    if (!try cur.begin('[')) return error.MalformedTrace;
    var arr = cursor_mod.Array{};
    var list: std.ArrayList(TraceNode) = .empty;
    errdefer {
        for (list.items) |n| freeNode(allocator, n);
        list.deinit(allocator);
    }
    while (try cur.nextElement(&arr)) {
        if (list.items.len >= MAX_TRACE_NODES) return error.TraceTooLarge;
        try list.ensureUnusedCapacity(allocator, 1);
        list.appendAssumeCapacity(try parseNode(allocator, cur));
    }
    return try list.toOwnedSlice(allocator);
}

fn parseNode(allocator: std.mem.Allocator, cur: *cursor_mod.Cursor) !TraceNode {
    if (!try cur.begin('{')) return error.MalformedTrace;
    const Field = enum { id, role, label, value, bounds, visible, occluded, focused, disabled };
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    var n = TraceNode{ .id = &.{}, .role = &.{}, .label = &.{}, .value = &.{} };
    errdefer freeNode(allocator, n);
    while (try cur.field(Field, &obj)) |f| switch (f) {
        .id => n.id = try cur.string(),
        .role => n.role = try cur.string(),
        .label => n.label = try cur.string(),
        .value => n.value = try cur.string(),
        .bounds => n.bounds = try parseBounds(cur),
        .visible => n.visible = (try cur.boolean()) orelse return error.MalformedTrace,
        .occluded => n.occluded = (try cur.boolean()) orelse return error.MalformedTrace,
        .focused => n.focused = (try cur.boolean()) orelse return error.MalformedTrace,
        .disabled => n.disabled = (try cur.boolean()) orelse return error.MalformedTrace,
    };
    try rejectExtraFields(&obj);
    const required = fieldBit(Field.id) | fieldBit(Field.role) | fieldBit(Field.bounds);
    if (obj.seen & required != required) return error.MalformedTrace;
    return n;
}

fn parseBounds(cur: *cursor_mod.Cursor) ![4]f32 {
    if (!try cur.begin('[')) return error.MalformedTrace;
    var arr = cursor_mod.Array{};
    var out: [4]f32 = undefined;
    for (&out) |*v| {
        if (!try cur.nextElement(&arr)) return error.MalformedTrace;
        v.* = (try cur.real32()) orelse return error.MalformedTrace;
    }
    if (try cur.nextElement(&arr)) return error.MalformedTrace;
    return out;
}

pub fn replayTrace(
    allocator: std.mem.Allocator,
    session: *session_mod.AgentSession,
    backend: session_mod.BackendHooks,
    trace_bytes: []const u8,
    opts: ReplayOptions,
) !ReplayReport {
    var trace = try parseTrace(allocator, trace_bytes);
    defer trace.deinit();
    var replay = Replay{ .backend = backend, .opts = opts, .report = .{ .allocator = allocator } };
    errdefer replay.report.deinit();

    if (headerMismatch(trace.header, session, backend, opts)) |detail| {
        try replay.diverge(session.clock.frame_index, .command_error, detail);
        return replay.report;
    }

    var hooks = backend;
    hooks.on_frame_observed = Replay.observe;
    hooks.observe_ctx = &replay;
    var entries: []const TraceEntry = trace.entries;
    while (entries.len != 0 and replay.report.ok) {
        if (entries[0] == .checkpoint) {
            try replay.diverge(entries[0].checkpoint.sim_index, .semantic_node, "missing_checkpoint");
            break;
        }
        var end: usize = 1;
        while (end < entries.len and entries[end] == .checkpoint) : (end += 1) {}
        replay.pending = entries[1..end];
        try replay.command(session, hooks, entries[0].cmd);
        entries = entries[end..];
    }
    return replay.report;
}

fn headerMismatch(h: TraceHeader, session: *const session_mod.AgentSession, backend: session_mod.BackendHooks, opts: ReplayOptions) ?[]const u8 {
    const vp = backend.viewport_info(backend.ctx);
    // KTR1 records DPR rounded to two decimal places.
    if (h.viewport_w != vp.width or h.viewport_h != vp.height or h.dpr <= 0 or vp.dpr <= 0 or
        !std.math.isFinite(vp.dpr) or @abs(h.dpr - vp.dpr) > 0.00501) return "header_viewport";
    if (h.fps_num != session.clock.fps_num or h.fps_den != session.clock.fps_den) return "header_fps";
    if (h.atlas_hash.len != 0 and !std.mem.eql(u8, h.atlas_hash, opts.atlas_hash orelse "")) return "header_atlas_hash";
    return null;
}

const Replay = struct {
    backend: session_mod.BackendHooks,
    opts: ReplayOptions,
    report: ReplayReport,
    pending: []const TraceEntry = &.{},
    err: ?anyerror = null,

    fn observe(raw: *anyopaque, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) void {
        const self: *Replay = @ptrCast(@alignCast(raw));
        self.matchFrame(obs, sem) catch |err| {
            self.err = err;
        };
        if (self.backend.on_frame_observed) |cb| {
            cb(self.backend.observe_ctx orelse self.backend.ctx, obs, sem);
        }
    }

    fn matchFrame(self: *Replay, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) !void {
        if (self.err != null or !self.report.ok) return;
        if (self.pending.len == 0) return self.diverge(obs.sim_index, .semantic_node, "extra_checkpoint");
        const cp = self.pending[0].checkpoint;
        self.pending = self.pending[1..];
        try self.compareCheckpoint(cp, obs, sem);
    }

    fn command(self: *Replay, session: *session_mod.AgentSession, hooks: session_mod.BackendHooks, cmd: CmdStep) !void {
        const allocator = self.report.allocator;
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const handled = session.handleCommandJson(hooks, cmd.cmd, &out.writer);
        if (self.err) |err| return err;
        if (!self.report.ok) return;
        handled catch |err| return self.diverge(session.clock.frame_index, .command_error, @errorName(err));
        if (!try replyOk(allocator, out.written())) {
            return self.diverge(session.clock.frame_index, .command_error, std.mem.trim(u8, out.written(), "\n"));
        }
        if (self.pending.len != 0) {
            return self.diverge(self.pending[0].checkpoint.sim_index, .semantic_node, "missing_checkpoint");
        }
        self.report.steps_replayed += 1;
    }

    fn diverge(self: *Replay, sim_index: u64, kind: DivergenceKind, detail: []const u8) !void {
        try setDivergence(self.report.allocator, &self.report, self.report.steps_replayed, sim_index, kind, "", detail, 0, 0, null);
    }

    fn compareCheckpoint(self: *Replay, cp: Checkpoint, obs: session_mod.FrameObservation, sem: *const semantics_mod.SemanticTree) !void {
        const report = &self.report;
        const a = report.allocator;
        const step = report.steps_replayed;
        if (sem.truncated or obs.truncated or cp.truncated) {
            return setDivergence(a, report, step, obs.sim_index, .truncated, "", "semantic_tree_truncated", cp.draws, obs.draws, null);
        }
        if (obs.draws > cp.draws) {
            return setDivergence(a, report, step, obs.sim_index, .batch_break, "", "draw_count_increased", cp.draws, obs.draws, null);
        }
        if (checkpointStateMismatch(cp, obs, sem.publicFocusId())) |detail| {
            return setDivergence(a, report, step, obs.sim_index, .semantic_node, "", detail, cp.draws, obs.draws, null);
        }
        if (try compareNodes(a, sem, cp, obs, step, report)) return;
        if (!self.opts.skip_pixel_diff) if (cp.png) |png_path| {
            try compareGoldenPng(a, sem, self.backend, png_path, cp.tolerance, self.opts, step, obs, report);
        };
    }
};

fn replyOk(allocator: std.mem.Allocator, bytes: []const u8) !bool {
    var cur = cursor_mod.Cursor{ .a = allocator, .rest = bytes };
    if (!try cur.begin('{')) return false;
    var obj = cursor_mod.Object{};
    defer obj.deinit(allocator);
    // AgentSession writes the envelope status before any nested payloads.
    if (try cur.field(enum { ok }, &obj) == null) return false;
    return (try cur.boolean()) orelse false;
}

fn equalFocus(expected: ?[]const u8, actual: ?[]const u8) bool {
    if (expected) |id| return if (actual) |other| std.mem.eql(u8, id, other) else false;
    return actual == null;
}

fn checkpointStateMismatch(cp: Checkpoint, obs: session_mod.FrameObservation, focus: ?[]const u8) ?[]const u8 {
    if (cp.sim_index != obs.sim_index) return "sim_index";
    if (cp.session_cursor != obs.session_cursor) return "session_cursor";
    if (cp.settled != obs.settled) return "settled";
    if (!equalFocus(cp.focus, focus)) return "focus";
    return null;
}

fn compareNodes(
    allocator: std.mem.Allocator,
    sem: *const semantics_mod.SemanticTree,
    cp: Checkpoint,
    obs: session_mod.FrameObservation,
    step_index: usize,
    report: *ReplayReport,
) !bool {
    for (cp.nodes) |want| {
        const got = sem.find(want.id);
        if (got == null or got.?.privacy == .hidden) {
            try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "exists", cp.draws, obs.draws, null);
            return true;
        }
        if (try compareOneNode(allocator, want, got.?, obs, step_index, cp.draws, report)) return true;
    }
    for (sem.nodes.items) |n| {
        if (n.privacy == .hidden) continue;
        if (findTraceNode(cp.nodes, n.id) == null) {
            try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, n.id, "unexpected_node", cp.draws, obs.draws, null);
            return true;
        }
    }
    return false;
}

fn findTraceNode(nodes: []const TraceNode, id: []const u8) ?*const TraceNode {
    for (nodes) |*n| if (std.mem.eql(u8, n.id, id)) return n;
    return null;
}

fn compareOneNode(
    allocator: std.mem.Allocator,
    want: TraceNode,
    got: *const semantics_mod.ResolvedNode,
    obs: session_mod.FrameObservation,
    step_index: usize,
    expected_draws: u32,
    report: *ReplayReport,
) !bool {
    if (!std.mem.eql(u8, want.role, got.role.name())) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "role", expected_draws, obs.draws, null);
        return true;
    }
    if (!std.mem.eql(u8, want.label, got.label)) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "label", expected_draws, obs.draws, null);
        return true;
    }
    if (!std.mem.eql(u8, want.value, publicNodeValue(got.*))) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, "value", expected_draws, obs.draws, null);
        return true;
    }
    if (boundsDiffer(want.bounds, got.bounds)) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .bounds, want.id, "bounds", expected_draws, obs.draws, null);
        return true;
    }
    if (want.visible != got.visible or want.occluded != got.occluded or want.focused != got.focused or want.disabled != got.disabled) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .semantic_node, want.id, flagField(want, got.*), expected_draws, obs.draws, null);
        return true;
    }
    return false;
}

fn flagField(want: TraceNode, got: semantics_mod.ResolvedNode) []const u8 {
    if (want.visible != got.visible) return "visible";
    if (want.occluded != got.occluded) return "occluded";
    if (want.focused != got.focused) return "focused";
    return "disabled";
}

fn boundsDiffer(a: [4]f32, b: semantics_mod.Bounds) bool {
    return @abs(a[0] - b.x) > 0.051 or @abs(a[1] - b.y) > 0.051 or @abs(a[2] - b.w) > 0.051 or @abs(a[3] - b.h) > 0.051;
}

fn compareGoldenPng(
    allocator: std.mem.Allocator,
    sem: *const semantics_mod.SemanticTree,
    backend: session_mod.BackendHooks,
    png_path: []const u8,
    tolerance: u8,
    opts: ReplayOptions,
    step_index: usize,
    obs: session_mod.FrameObservation,
    report: *ReplayReport,
) !void {
    const stats = verifyGoldenPng(allocator, sem, backend, png_path, tolerance, opts) catch |err| {
        if (err == error.OutOfMemory) return err;
        const detail = if (err == error.PngSizeMismatch) "golden_png_size_mismatch" else "golden_png_unverified";
        return setDivergence(allocator, report, step_index, obs.sim_index, .pixel_diff, "", detail, 0, obs.draws, null);
    };
    if (stats.differing_pixels != 0) {
        try setDivergence(allocator, report, step_index, obs.sim_index, .pixel_diff, "", "golden_png_mismatch", 0, obs.draws, stats);
    }
}

fn verifyGoldenPng(
    allocator: std.mem.Allocator,
    sem: *const semantics_mod.SemanticTree,
    backend: session_mod.BackendHooks,
    png_path: []const u8,
    tolerance: u8,
    opts: ReplayOptions,
) !PixelDiffStats {
    const cap_dir = opts.capture_dir orelse return error.CaptureUnavailable;
    const cap = backend.capture_png orelse return error.CaptureUnavailable;
    const golden_bytes = try png_mod.readBytesStrictInDir(allocator, cap_dir, png_path, 16 * 1024 * 1024);
    defer allocator.free(golden_bytes);
    const suffix = tmp_name.next();
    var name_buf: [96]u8 = undefined;
    const actual_name = try std.fmt.bufPrint(&name_buf, ".replay-{x}-{x}-{x}.png", .{ suffix.pid, suffix.seq, suffix.ns });
    const out_dir = opts.output_dir orelse cap_dir;
    const io = std.Io.Threaded.global_single_threaded.io();
    defer out_dir.deleteFile(io, actual_name) catch {};
    try cap(backend.ctx, actual_name, sem);
    const actual_bytes = try png_mod.readBytesStrictInDir(allocator, out_dir, actual_name, 16 * 1024 * 1024);
    defer allocator.free(actual_bytes);
    var golden = try png_mod.decodePng(allocator, golden_bytes);
    defer golden.deinit(allocator);
    var actual = try png_mod.decodePng(allocator, actual_bytes);
    defer actual.deinit(allocator);
    const base_tol = if (tolerance != 0) tolerance else opts.pixel_tolerance;
    return diffRgba(allocator, golden, actual, @max(base_tol, opts.max_channel_delta), opts);
}

fn diffRgba(
    allocator: std.mem.Allocator,
    golden: png_mod.DecodedPng,
    actual: png_mod.DecodedPng,
    tolerance: u8,
    opts: ReplayOptions,
) !PixelDiffStats {
    if (golden.width != actual.width or golden.height != actual.height) return error.PngSizeMismatch;
    var stats = PixelDiffStats{};
    var sum_sq: f64 = 0;
    const pixels = @as(usize, golden.width) * @as(usize, golden.height);
    var diff_rgba: ?[]u8 = null;
    defer if (diff_rgba) |d| allocator.free(d);
    if (opts.write_diff_png) diff_rgba = try allocator.alloc(u8, pixels * 4);
    var i: usize = 0;
    while (i < pixels) : (i += 1) {
        const d = pixelDelta(golden.rgba[i * 4 ..][0..4], actual.rgba[i * 4 ..][0..4]);
        sum_sq += d.sum_sq;
        if (d.max > stats.max_channel_delta) stats.max_channel_delta = d.max;
        const differs = d.max > tolerance;
        if (differs) {
            if (stats.differing_pixels == 0) stats.first_diff_pixel = .{ @intCast(i % golden.width), @intCast(i / golden.width) };
            stats.differing_pixels += 1;
        }
        if (diff_rgba) |buf| writeDiffPixel(buf[i * 4 ..][0..4], actual.rgba[i * 4 ..][0..4], differs);
    }
    const denom = @as(f64, @floatFromInt(@max(pixels * 4, 1)));
    stats.rmse = @sqrt(sum_sq / denom);
    if (diff_rgba) |buf| try writeDiffPng(allocator, golden.width, golden.height, buf, opts);
    return stats;
}

const ChannelDelta = struct { max: u8, sum_sq: f64 };

fn pixelDelta(a: *const [4]u8, b: *const [4]u8) ChannelDelta {
    var max: u8 = 0;
    var sum_sq: f64 = 0;
    inline for (0..4) |c| {
        const da = if (a[c] > b[c]) a[c] - b[c] else b[c] - a[c];
        if (da > max) max = da;
        const df: f64 = @floatFromInt(da);
        sum_sq += df * df;
    }
    return .{ .max = max, .sum_sq = sum_sq };
}

fn writeDiffPixel(out: *[4]u8, actual: *const [4]u8, differs: bool) void {
    if (differs) {
        out.* = .{ 255, 0, 255, 255 };
        return;
    }
    out.* = .{ actual[0] / 3, actual[1] / 3, actual[2] / 3, 255 };
}

fn writeDiffPng(allocator: std.mem.Allocator, w: u32, h: u32, rgba: []const u8, opts: ReplayOptions) !void {
    const dir = opts.output_dir orelse return;
    const png = try png_mod.encodePng(allocator, @intCast(w), @intCast(h), rgba);
    defer allocator.free(png);
    try png_mod.writeBytesAtomicInDir(dir, opts.diff_png_path, png);
}

fn setDivergence(
    allocator: std.mem.Allocator,
    report: *ReplayReport,
    step_index: usize,
    sim_index: u64,
    kind: DivergenceKind,
    element_id: []const u8,
    detail: []const u8,
    expected_draws: u32,
    actual_draws: u32,
    pixel_diff: ?PixelDiffStats,
) !void {
    const owned_id = try allocator.dupe(u8, element_id);
    errdefer allocator.free(owned_id);
    const owned_detail = try allocator.dupe(u8, detail);
    report.ok = false;
    report.first_divergence = .{
        .step_index = step_index,
        .sim_index = sim_index,
        .kind = kind,
        .element_id = owned_id,
        .detail = owned_detail,
        .expected_draws = expected_draws,
        .actual_draws = actual_draws,
        .pixel_diff = pixel_diff,
    };
}

fn writeDivergenceJson(writer: *std.Io.Writer, d: Divergence) !void {
    try writer.writeAll(",\"first_divergence\":{\"step_index\":");
    try writer.print("{d},\"sim_index\":{d},\"kind\":\"{s}\",\"element_id\":", .{ d.step_index, d.sim_index, @tagName(d.kind) });
    try std.json.Stringify.encodeJsonString(d.element_id, .{}, writer);
    try writer.writeAll(",\"detail\":");
    try std.json.Stringify.encodeJsonString(d.detail, .{}, writer);
    try writer.print(",\"expected_draws\":{d},\"actual_draws\":{d}", .{ d.expected_draws, d.actual_draws });
    if (d.pixel_diff) |p| {
        try writer.print(",\"pixel_diff\":{{\"max_channel_delta\":{d},\"differing_pixels\":{d},\"rmse\":{d:.6},\"first_diff_pixel\":[{d},{d}]}}", .{
            p.max_channel_delta, p.differing_pixels, p.rmse, p.first_diff_pixel[0], p.first_diff_pixel[1],
        });
    }
    try writer.writeByte('}');
}

pub fn shrinkTrace(allocator: std.mem.Allocator, trace: Trace, oracle_ctx: *anyopaque, oracle_fn: ShrinkOracle) !ShrunkTrace {
    const cmds = try collectCmds(allocator, trace.entries);
    defer allocator.free(cmds);
    const original = cmds.len;
    var calls: usize = 0;
    if (!oracle_fn(oracle_ctx, cmds)) return error.OracleDidNotFail;
    calls += 1;
    var current = try cloneEntries(allocator, cmds);
    errdefer freeEntries(allocator, current);
    try trimSuffix(allocator, &current, oracle_ctx, oracle_fn, &calls);
    try ddmin(allocator, &current, oracle_ctx, oracle_fn, &calls);
    try dropSingles(allocator, &current, oracle_ctx, oracle_fn, &calls);
    const shrunk = current.len;
    const header = try cloneHeader(allocator, trace.header);
    return .{
        .trace = .{ .allocator = allocator, .header = header, .entries = current },
        .original_steps = original,
        .shrunk_steps = shrunk,
        .oracle_calls = calls,
    };
}

fn collectCmds(allocator: std.mem.Allocator, entries: []const TraceEntry) ![]TraceEntry {
    var list: std.ArrayList(TraceEntry) = .empty;
    errdefer list.deinit(allocator);
    for (entries) |e| {
        if (e == .cmd) try list.append(allocator, e);
    }
    return try list.toOwnedSlice(allocator);
}

fn cloneHeader(allocator: std.mem.Allocator, h: TraceHeader) !TraceHeader {
    var out = h;
    out.atlas_hash = try allocator.dupe(u8, h.atlas_hash);
    return out;
}

fn cloneEntries(allocator: std.mem.Allocator, entries: []const TraceEntry) ![]TraceEntry {
    const out = try allocator.alloc(TraceEntry, entries.len);
    errdefer allocator.free(out);
    var i: usize = 0;
    errdefer for (out[0..i]) |*e| freeEntry(allocator, e);
    while (i < entries.len) : (i += 1) {
        const cmd = entries[i].cmd;
        out[i] = .{ .cmd = .{ .seq = cmd.seq, .cmd = try allocator.dupe(u8, cmd.cmd) } };
    }
    return out;
}

fn freeEntries(allocator: std.mem.Allocator, entries: []TraceEntry) void {
    for (entries) |*e| freeEntry(allocator, e);
    allocator.free(entries);
}

fn oracleHit(oracle_fn: ShrinkOracle, ctx: *anyopaque, steps: []const TraceEntry, calls: *usize) bool {
    if (calls.* >= MAX_SHRINK_ITERS) return false;
    calls.* += 1;
    return oracle_fn(ctx, steps);
}

fn trimSuffix(
    allocator: std.mem.Allocator,
    current: *[]TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) !void {
    // The full prefix reproduces the failure. Only move the upper bound to tested failures.
    var lo: usize = 1;
    var hi = current.len;
    while (lo < hi and calls.* < MAX_SHRINK_ITERS) {
        const mid = lo + (hi - lo) / 2;
        if (oracleHit(oracle_fn, ctx, current.*[0..mid], calls)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (hi < current.len) try replaceEntries(allocator, current, current.*[0..hi]);
}

fn replaceEntries(allocator: std.mem.Allocator, current: *[]TraceEntry, candidate: []const TraceEntry) !void {
    const next = try cloneEntries(allocator, candidate);
    const old = current.*;
    current.* = next;
    freeEntries(allocator, old);
}

fn ddmin(
    allocator: std.mem.Allocator,
    current: *[]TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) !void {
    var n: usize = 2;
    while (current.len >= 2 and calls.* < MAX_SHRINK_ITERS) {
        const chunk = (current.len + n - 1) / n;
        var reduced = false;
        var i: usize = 0;
        while (i < n and calls.* < MAX_SHRINK_ITERS) : (i += 1) {
            const start = i * chunk;
            if (start >= current.len) break;
            const end = @min(current.len, start + chunk);
            const cand = try complement(allocator, current.*, start, end);
            defer allocator.free(cand);
            if (cand.len > 0 and oracleHit(oracle_fn, ctx, cand, calls)) {
                try replaceEntries(allocator, current, cand);
                n = @max(n - 1, 2);
                reduced = true;
                break;
            }
        }
        if (reduced) continue;
        if (n >= current.len) break;
        n = @min(n * 2, current.len);
    }
}

fn complement(allocator: std.mem.Allocator, entries: []const TraceEntry, start: usize, end: usize) ![]TraceEntry {
    const out_len = entries.len - (end - start);
    const out = try allocator.alloc(TraceEntry, out_len);
    var w: usize = 0;
    for (entries, 0..) |e, i| {
        if (i >= start and i < end) continue;
        out[w] = e;
        w += 1;
    }
    return out;
}

fn dropSingles(
    allocator: std.mem.Allocator,
    current: *[]TraceEntry,
    ctx: *anyopaque,
    oracle_fn: ShrinkOracle,
    calls: *usize,
) !void {
    var i: usize = 0;
    while (i < current.len and current.len > 1 and calls.* < MAX_SHRINK_ITERS) {
        const cand = try complement(allocator, current.*, i, i + 1);
        defer allocator.free(cand);
        if (oracleHit(oracle_fn, ctx, cand, calls)) {
            try replaceEntries(allocator, current, cand);
            continue;
        }
        i += 1;
    }
}

pub fn writeTrace(writer: *std.Io.Writer, trace: Trace) !void {
    try writeHeader(writer, trace.header);
    for (trace.entries) |e| switch (e) {
        .cmd => |c| {
            try writer.print("{{\"kind\":\"cmd\",\"seq\":{d},\"cmd\":{s}}}\n", .{ c.seq, c.cmd });
        },
        .checkpoint => |cp| try writeStoredCheckpoint(writer, cp),
    };
}

fn writeStoredCheckpoint(writer: *std.Io.Writer, cp: Checkpoint) !void {
    try writer.print("{{\"kind\":\"checkpoint\",\"seq\":{d},\"obs\":{{\"sim_index\":{d},\"session_cursor\":{d},\"present_ordinal\":{d},\"record_ordinal\":", .{
        cp.seq, cp.sim_index, cp.session_cursor, cp.present_ordinal,
    });
    if (cp.record_ordinal) |r| try writer.print("{d}", .{r}) else try writer.writeAll("null");
    try writer.writeAll("},\"focus\":");
    if (cp.focus) |f| try std.json.Stringify.encodeJsonString(f, .{}, writer) else try writer.writeAll("null");
    try writer.print(",\"settled\":{},\"draws\":{d},\"truncated\":{},\"node_count\":{d},\"nodes_hash\":", .{
        cp.settled, cp.draws, cp.truncated, cp.node_count,
    });
    try std.json.Stringify.encodeJsonString(cp.nodes_hash, .{}, writer);
    try writer.writeAll(",\"nodes\":[");
    for (cp.nodes, 0..) |n, i| {
        if (i > 0) try writer.writeByte(',');
        try writeStoredNode(writer, n);
    }
    try writer.writeByte(']');
    if (cp.png) |p| {
        try writer.writeAll(",\"png\":");
        try std.json.Stringify.encodeJsonString(p, .{}, writer);
        try writer.print(",\"tolerance\":{d}", .{cp.tolerance});
    }
    try writer.writeAll("}\n");
}

fn writeStoredNode(writer: *std.Io.Writer, n: TraceNode) !void {
    try writer.writeAll("{\"id\":");
    try std.json.Stringify.encodeJsonString(n.id, .{}, writer);
    try writer.writeAll(",\"role\":");
    try std.json.Stringify.encodeJsonString(n.role, .{}, writer);
    try writer.writeAll(",\"label\":");
    try std.json.Stringify.encodeJsonString(n.label, .{}, writer);
    try writer.writeAll(",\"value\":");
    try std.json.Stringify.encodeJsonString(n.value, .{}, writer);
    try writer.print(",\"bounds\":[{d:.1},{d:.1},{d:.1},{d:.1}],\"visible\":{},\"occluded\":{},\"focused\":{},\"disabled\":{}}}", .{
        n.bounds[0], n.bounds[1], n.bounds[2], n.bounds[3], n.visible, n.occluded, n.focused, n.disabled,
    });
}

pub fn summarize(trace: Trace) TraceSummary {
    var cmds: usize = 0;
    var cps: usize = 0;
    var high: u32 = 0;
    var last = session_mod.FrameObservation{
        .sim_index = 0,
        .session_cursor = 0,
        .present_ordinal = 0,
        .record_ordinal = null,
        .time_secs = 0,
        .settled = false,
        .draws = 0,
        .truncated = false,
    };
    for (trace.entries) |e| switch (e) {
        .cmd => cmds += 1,
        .checkpoint => |cp| {
            cps += 1;
            if (cp.draws > high) high = cp.draws;
            last = .{
                .sim_index = cp.sim_index,
                .session_cursor = cp.session_cursor,
                .present_ordinal = cp.present_ordinal,
                .record_ordinal = cp.record_ordinal,
                .time_secs = 0,
                .settled = cp.settled,
                .draws = cp.draws,
                .truncated = cp.truncated,
            };
        },
    };
    return .{
        .cmd_count = cmds,
        .checkpoint_count = cps,
        .draws_high_water = high,
        .redacted = trace.header.redacted,
        .last = last,
        .header = trace.header,
    };
}

pub const TraceSummary = struct {
    cmd_count: usize,
    checkpoint_count: usize,
    draws_high_water: u32,
    redacted: bool,
    last: session_mod.FrameObservation,
    header: TraceHeader,
};

pub fn diffTraces(expected: Trace, actual: Trace) ?TraceDiff {
    const n = @min(expected.entries.len, actual.entries.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (diffEntry(expected.entries[i], actual.entries[i])) |d| {
            var out = d;
            out.step_index = i;
            return out;
        }
    }
    if (expected.entries.len != actual.entries.len) {
        return .{ .step_index = n, .kind = .semantic_node, .detail = "length", .element_id = "" };
    }
    return null;
}

pub const TraceDiff = struct {
    step_index: usize,
    kind: DivergenceKind,
    detail: []const u8,
    element_id: []const u8,
    expected_draws: u32 = 0,
    actual_draws: u32 = 0,
};

fn diffEntry(a: TraceEntry, b: TraceEntry) ?TraceDiff {
    if (@backingInt(a) != @backingInt(b)) return .{ .step_index = 0, .kind = .command_error, .detail = "kind", .element_id = "" };
    return switch (a) {
        .cmd => |c| if (b.cmd.cmd.len == c.cmd.len and std.mem.eql(u8, c.cmd, b.cmd.cmd)) null else .{ .step_index = 0, .kind = .command_error, .detail = "cmd", .element_id = "" },
        .checkpoint => |cp| diffCheckpoint(cp, b.checkpoint),
    };
}

fn diffCheckpoint(a: Checkpoint, b: Checkpoint) ?TraceDiff {
    if (b.draws > a.draws) return .{ .step_index = 0, .kind = .batch_break, .detail = "draws", .element_id = "", .expected_draws = a.draws, .actual_draws = b.draws };
    if (a.truncated != b.truncated) return .{ .step_index = 0, .kind = .truncated, .detail = "truncated", .element_id = "" };
    if (checkpointDiffField(a, b)) |field| {
        return .{ .step_index = 0, .kind = .semantic_node, .detail = field, .element_id = "" };
    }
    for (a.nodes) |want| {
        const got = findTraceNode(b.nodes, want.id) orelse return .{ .step_index = 0, .kind = .semantic_node, .detail = "exists", .element_id = want.id };
        if (!std.mem.eql(u8, want.role, got.role)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "role", .element_id = want.id };
        if (!std.mem.eql(u8, want.label, got.label)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "label", .element_id = want.id };
        if (!std.mem.eql(u8, want.value, got.value)) return .{ .step_index = 0, .kind = .semantic_node, .detail = "value", .element_id = want.id };
        if (boundsDifferNodes(want.bounds, got.bounds)) return .{ .step_index = 0, .kind = .bounds, .detail = "bounds", .element_id = want.id };
        if (want.visible != got.visible) return .{ .step_index = 0, .kind = .semantic_node, .detail = "visible", .element_id = want.id };
        if (want.occluded != got.occluded) return .{ .step_index = 0, .kind = .semantic_node, .detail = "occluded", .element_id = want.id };
        if (want.focused != got.focused) return .{ .step_index = 0, .kind = .semantic_node, .detail = "focused", .element_id = want.id };
        if (want.disabled != got.disabled) return .{ .step_index = 0, .kind = .semantic_node, .detail = "disabled", .element_id = want.id };
    }
    for (b.nodes) |got| {
        if (findTraceNode(a.nodes, got.id) == null) return .{ .step_index = 0, .kind = .semantic_node, .detail = "unexpected_node", .element_id = got.id };
    }
    return null;
}

fn checkpointDiffField(a: Checkpoint, b: Checkpoint) ?[]const u8 {
    inline for (.{ "sim_index", "session_cursor", "present_ordinal", "record_ordinal", "settled" }) |field| {
        if (@field(a, field) != @field(b, field)) return field;
    }
    if (!equalFocus(a.focus, b.focus)) return "focus";
    return null;
}

fn boundsDifferNodes(a: [4]f32, b: [4]f32) bool {
    return @abs(a[0] - b[0]) > 0.05 or @abs(a[1] - b[1]) > 0.05 or @abs(a[2] - b[2]) > 0.05 or @abs(a[3] - b[3]) > 0.05;
}

test "KTR1 parser rejects unsupported versions, unknown fields, and malformed entries" {
    const bad_ver =
        \\{"trace_version":2,"format":"KTR1","seed":1,"fps_num":60,"fps_den":1,"viewport":{"w":8,"h":8,"dpr":1},"atlas_hash":"ab","redacted":true}
        \\
    ;
    try std.testing.expectError(error.UnsupportedTraceVersion, parseTrace(std.testing.allocator, bad_ver));
    try std.testing.expectError(error.MalformedTrace, parseTrace(std.testing.allocator, "not-json\n"));
    const header = "{\"trace_version\":1,\"format\":\"KTR1\"}\n";
    for ([_][]const u8{
        "{\"kind\":\"cmd\",\"cmd\":{}}",
        "{\"kind\":\"cmd\",\"seq\":0}",
        "{\"kind\":\"cmd\",\"seq\":0.5,\"cmd\":{}}",
        "{\"kind\":\"cmd\",\"seq\":0,\"cmd\":null}",
        "{\"kind\":\"cmd\",\"seq\":0,\"cmd\":{},\"extra\":0}",
        "{\"kind\":\"checkpoint\",\"obs\":{},\"nodes\":[],\"node_count\":0}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"nodes\":[],\"node_count\":0}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"node_count\":0}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"nodes\":[]}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"nodes\":[],\"node_count\":1}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{\"extra\":0},\"nodes\":[],\"node_count\":0}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"nodes\":[{\"bounds\":[0,0,0,0],\"extra\":0}],\"node_count\":1}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"nodes\":[{\"bounds\":[0,0,0]}],\"node_count\":1}",
        "{\"kind\":\"checkpoint\",\"seq\":0,\"obs\":{},\"nodes\":[{\"bounds\":[0,0,0,0,0]}],\"node_count\":1}",
    }) |line| {
        const bytes = try std.mem.concat(std.testing.allocator, u8, &.{ header, line });
        defer std.testing.allocator.free(bytes);
        try std.testing.expectError(error.MalformedTrace, parseTrace(std.testing.allocator, bytes));
    }
}

test "shrinkTrace reduces a 20-step failure to the two triggering steps" {
    const allocator = std.testing.allocator;
    var entries: [20]TraceEntry = undefined;
    var bufs: [20][48]u8 = undefined;
    for (0..20) |i| {
        const cmd = try std.fmt.bufPrint(&bufs[i], "{{\"op\":\"seek\",\"frames\":1,\"n\":{d}}}", .{i + 1});
        entries[i] = .{ .cmd = .{ .seq = i, .cmd = cmd } };
    }
    const header = TraceHeader{ .atlas_hash = @constCast("deadbeef"), .viewport_w = 8, .viewport_h = 8 };
    const trace = Trace{ .allocator = allocator, .header = header, .entries = &entries };
    const Oracle = struct {
        fn fail(_: *anyopaque, steps: []const TraceEntry) bool {
            var saw4 = false;
            var saw13 = false;
            for (steps) |s| {
                if (s != .cmd) continue;
                if (std.mem.find(u8, s.cmd.cmd, "\"n\":4}") != null) saw4 = true;
                if (std.mem.find(u8, s.cmd.cmd, "\"n\":13}") != null) saw13 = true;
            }
            return saw4 and saw13;
        }
        fn shrink(test_allocator: std.mem.Allocator, input: Trace) !void {
            var dummy: u8 = 0;
            var shrunk = try shrinkTrace(test_allocator, input, &dummy, fail);
            defer shrunk.trace.deinit();
            try std.testing.expectEqual(@as(usize, 20), shrunk.original_steps);
            try std.testing.expectEqual(@as(usize, 2), shrunk.shrunk_steps);
            try std.testing.expect(fail(&dummy, shrunk.trace.entries));
        }
    };
    try std.testing.checkAllAllocationFailures(allocator, Oracle.shrink, .{trace});
}

test "shrinkTrace reserves oracle calls for reduction after trimming a long suffix" {
    const allocator = std.testing.allocator;
    const entries = try allocator.alloc(TraceEntry, MAX_TRACE_ENTRIES);
    defer allocator.free(entries);
    for (entries, 0..) |*e, i| e.* = .{ .cmd = .{ .seq = i, .cmd = @constCast("{\"op\":\"snapshot\"}") } };
    const Oracle = struct {
        fn fail(_: *anyopaque, steps: []const TraceEntry) bool {
            var triggers: usize = 0;
            for (steps) |step| {
                if (step.cmd.seq == 1 or step.cmd.seq == 4) triggers += 1;
            }
            return triggers == 2;
        }
    };
    var dummy: u8 = 0;
    var shrunk = try shrinkTrace(allocator, .{ .allocator = allocator, .header = .{}, .entries = entries }, &dummy, Oracle.fail);
    defer shrunk.trace.deinit();
    try std.testing.expectEqual(@as(usize, 2), shrunk.shrunk_steps);
    try std.testing.expect(shrunk.oracle_calls < 40);
}

test "diffTraces reports added and removed nodes and all observation counters" {
    var nodes = [_]TraceNode{.{ .id = @constCast("added"), .role = &.{}, .label = &.{}, .value = &.{} }};
    var entries = [_]TraceEntry{.{ .checkpoint = .{} }};
    var other_entries = [_]TraceEntry{.{ .checkpoint = .{ .nodes = &nodes, .node_count = 1 } }};
    const expected = Trace{ .allocator = std.testing.allocator, .header = .{}, .entries = &entries };
    const actual = Trace{ .allocator = std.testing.allocator, .header = .{}, .entries = &other_entries };
    try std.testing.expectEqualStrings("unexpected_node", diffTraces(expected, actual).?.detail);
    try std.testing.expectEqualStrings("added", diffTraces(expected, actual).?.element_id);
    try std.testing.expectEqualStrings("exists", diffTraces(actual, expected).?.detail);
    inline for (.{ "sim_index", "session_cursor", "present_ordinal", "record_ordinal" }) |field| {
        other_entries[0] = .{ .checkpoint = .{} };
        @field(other_entries[0].checkpoint, field) = 1;
        try std.testing.expectEqualStrings(field, diffTraces(expected, actual).?.detail);
    }
}

test "TraceRecorder redacts private command payloads recursively even with redacted disabled" {
    const clay_mod = @import("../layout/clay.zig");
    const App = struct {
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(_: *anyopaque, _: *clay_mod.LayoutContext, sem: *semantics_mod.SemanticTree) void {
            clay_mod.openElement(.{ .id = clay_mod.id("root"), .layout = .{ .sizing = .{ .width = clay_mod.sizingGrow(), .height = clay_mod.sizingGrow() } } });
            const fields: []const semantics_mod.Annotation = &.{
                .{ .id = "pin", .role = .input, .label = "Pin code", .value = "s3cr3t-value", .privacy = .secret, .focused = true },
                .{ .id = "shared", .role = .input, .label = "Shared note" },
                .{ .id = "note", .role = .input, .label = "Shared note" },
                .{ .id = "private.id", .role = .input, .label = "Private label", .privacy = .hidden },
            };
            for (fields) |field| {
                const id = clay_mod.id(field.id);
                clay_mod.openElement(.{ .id = id, .layout = .{ .sizing = .{ .width = clay_mod.sizingFixed(20), .height = clay_mod.sizingFixed(16) } } });
                sem.annotate(id, field);
                clay_mod.closeElement();
            }
            clay_mod.closeElement();
        }
        fn render(_: *anyopaque, _: clay_mod.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
        fn vp(_: *anyopaque) session_mod.ViewportInfo {
            return .{ .width = 80, .height = 40, .dpr = 1 };
        }
        fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    };
    const layout_ctx = try clay_mod.LayoutContext.init(std.testing.allocator, .{ .width = 80, .height = 40 }, struct {
        fn measure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay_mod.c.Clay_Dimensions {
            return .{ .width = 16, .height = @floatFromInt(sz) };
        }
    }.measure, null);
    defer layout_ctx.deinit();
    var dummy: u8 = 0;
    var sess = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 7), .{
        .ctx = &dummy,
        .update = App.update,
        .layout = App.layout,
    });
    defer sess.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var rec = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &out.writer,
        .session = &sess,
        .header = .{ .seed = 7, .viewport_w = 80, .viewport_h = 40, .atlas_hash = @constCast("abc"), .redacted = false },
    };
    const backend = rec.attach(.{ .ctx = &dummy, .render_frame = App.render, .viewport_info = App.vp, .resize = App.resize });
    try rec.recordCommand("{\"op\":\"act\",\"action\":\"text\",\"target\":\"shared\",\"text\":\"before-observed\"}");
    sess.stepOne(backend);
    try std.testing.expectEqualStrings("pin", sess.semantics.focus_id.?);
    for ([_][]const u8{
        \\{ "op": "act", "action": "text", "target": "pin", "text": "leak-spaced" }
        ,
        \\{"op":"act","action":"text","target":"Pin code","value":"leak-label","args":["leak-args"]}
        ,
        \\{"op":"act","steps":[{"action":"text","target":"shared","text":"public-text"},{"action":"text","target":"pin","text":"leak-second"}]}
        ,
        \\{"op":"act","steps":[{"action":"text","ref":"pin","text":"leak-first"},{"action":"click","target":"shared"}]}
        ,
        \\{"op":"act","action":"key","key":"4"}
        ,
        \\{"op":"act","steps":[{"steps":[{"action":"text","text":"leak-nested","targ\u0065t":"p\u0069n"}]}]}
        ,
        \\{"op":"act","action":"text","ref":"Private label","text":"leak-hidden-label"}
        ,
        \\{"op":"act","action":"text","target":"private.id","value":"leak-hidden-id"}
        ,
        \\{"op":"act","action":"text","target":"missing","text":"leak-unknown"}
        ,
        \\{"op":"act","action":"text","target":"Shared note","text":"leak-ambiguous"}
        ,
    }) |line| try rec.recordCommand(line);
    sess.clock.seekFrame(0);
    try rec.recordCommand("{\"op\":\"act\",\"action\":\"text\",\"target\":\"shared\",\"text\":\"leak-before-initial-tick\"}");
    sess.clock.seekFrame(1);
    sess.semantics.truncated = true;
    try rec.recordCommand("{\"op\":\"act\",\"target\":\"shared\",\"text\":\"leak-truncated\"}");
    try rec.finish();
    for ([_][]const u8{ "s3cr3t-value", "before-observed", "leak-", "\"key\":\"4\"", "private.id", "Private label" }) |private| {
        try std.testing.expect(std.mem.find(u8, out.written(), private) == null);
    }
    for ([_][]const u8{ "\"format\":\"KTR1\"", "\"text\":\"public-text\"", "\"text\":\"[redacted]\"", "\"key\":\"[redacted]\"", "\"args\":[\"[redacted]\"]" }) |field| {
        try std.testing.expect(std.mem.find(u8, out.written(), field) != null);
    }
    var parsed = try parseTrace(std.testing.allocator, out.written());
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 14), parsed.entries.len);

    const len = out.written().len;
    try std.testing.expectError(error.MalformedTrace, rec.recordCommand("{\"op\":\"act\",\"extra\":\"leak-extra\"}"));
    try std.testing.expectEqual(len, out.written().len);

    var failed_writer: std.Io.Writer = .fixed(&.{});
    var failed = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &failed_writer,
        .session = &sess,
        .header = rec.header,
    };
    sess.stepOne(failed.attach(backend));
    try std.testing.expectError(error.WriteFailed, failed.recordCommand("{\"op\":\"snapshot\"}"));
    try std.testing.expectError(error.WriteFailed, failed.finish());
}

const ReplayTestApp = struct {
    const clay = @import("../layout/clay.zig");
    const allocator = std.testing.allocator;

    clicks: u32 = 0,
    sim: u64 = 0,
    perturb_frame: ?u64 = null,
    capture_dir: ?std.Io.Dir = null,
    pixel_offset: u8 = 0,

    fn update(raw: *anyopaque, _: f32, _: f64, sim: u64) bool {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.sim = sim;
        return sim == 1;
    }

    fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics_mod.SemanticTree) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const btn = clay.id("btn");
        clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
        clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(40), .height = clay.sizingFixed(16) } } });
        sem.annotate(btn, .{
            .id = "btn",
            .role = .button,
            .value = if (self.perturb_frame == self.sim) "wrong" else l.fmt("{d}:{d}", .{ self.sim, self.clicks }),
            .focused = self.sim == 1,
            .actions = .{ .click = true },
        });
        clay.closeElement();
        clay.closeElement();
    }

    fn onEvent(raw: *anyopaque, ev: @import("../host/host.zig").Event) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        if (ev == .pointer_down) self.clicks += 1;
    }

    fn render(_: *anyopaque, _: clay.c.Clay_RenderCommandArray, _: *semantics_mod.SemanticTree) void {}
    fn vp(_: *anyopaque) session_mod.ViewportInfo {
        return .{ .width = 80, .height = 40, .dpr = 1, .draws = 2 };
    }
    fn resize(_: *anyopaque, _: i32, _: i32, _: f32) anyerror!void {}
    fn measure(_: []const u8, _: u16, sz: u16, _: u16, _: ?*anyopaque) clay.c.Clay_Dimensions {
        return .{ .width = 16, .height = @floatFromInt(sz) };
    }

    fn initLayout() !*clay.LayoutContext {
        return clay.LayoutContext.init(allocator, .{ .width = 80, .height = 40 }, measure, null);
    }

    fn initSession(self: *@This(), layout_ctx: *clay.LayoutContext) session_mod.AgentSession {
        return session_mod.AgentSession.init(allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 1), .{
            .ctx = self,
            .update = update,
            .layout = layout,
            .on_event = onEvent,
        });
    }

    fn backend(self: *@This()) session_mod.BackendHooks {
        return .{
            .ctx = self,
            .render_frame = render,
            .viewport_info = vp,
            .resize = resize,
            .capture_png = if (self.capture_dir != null) capture else null,
        };
    }

    fn capture(raw: *anyopaque, path: []const u8, _: *const semantics_mod.SemanticTree) anyerror!void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        const pixel: u8 = @as(u8, @intCast(self.sim)) + self.pixel_offset;
        const png = try png_mod.encodePng(allocator, 1, 1, &.{ pixel, 0, 0, 255 });
        defer allocator.free(png);
        try png_mod.writeBytesAtomicInDir(self.capture_dir.?, path, png);
    }

    fn replay(self: *@This(), layout_ctx: *clay.LayoutContext, bytes: []const u8, opts: ReplayOptions) !ReplayReport {
        var session = self.initSession(layout_ctx);
        defer session.deinit();
        return replayTrace(allocator, &session, self.backend(), bytes, opts);
    }
};

test "replayTrace verifies changing checkpoint state on each seek and click frame" {
    const allocator = std.testing.allocator;
    const layout_ctx = try ReplayTestApp.initLayout();
    defer layout_ctx.deinit();
    var app = ReplayTestApp{};
    var sess = app.initSession(layout_ctx);
    defer sess.deinit();
    var rec_out: std.Io.Writer.Allocating = .init(allocator);
    defer rec_out.deinit();
    var rec = TraceRecorder{
        .allocator = allocator,
        .writer = &rec_out.writer,
        .session = &sess,
        .header = .{ .seed = 1, .viewport_w = 80, .viewport_h = 40, .atlas_hash = @constCast("h") },
    };
    const backend = rec.attach(app.backend());
    var cmd_out: std.Io.Writer.Allocating = .init(allocator);
    defer cmd_out.deinit();
    for ([_][]const u8{ "{\"op\":\"seek\",\"frames\":4}", "{\"op\":\"act\",\"action\":\"click\",\"target\":\"btn\"}" }) |command| {
        try rec.recordCommand(command);
        cmd_out.clearRetainingCapacity();
        try sess.handleCommandJson(backend, command, &cmd_out.writer);
        try std.testing.expect(try replyOk(allocator, cmd_out.written()));
    }
    try rec.finish();

    var parsed = try parseTrace(allocator, rec_out.written());
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 6), summarize(parsed).checkpoint_count);
    try std.testing.expectEqualStrings("2:0", parsed.entries[3].checkpoint.nodes[0].value);
    try std.testing.expectEqualStrings("5:1", parsed.entries[7].checkpoint.nodes[0].value);

    var same = ReplayTestApp{};
    var passed = try same.replay(layout_ctx, rec_out.written(), .{ .atlas_hash = "h" });
    defer passed.deinit();
    try std.testing.expect(passed.ok);
    try std.testing.expectEqual(@as(usize, 2), passed.steps_replayed);
    try std.testing.expectEqual(@as(?Divergence, null), passed.first_divergence);

    var changed = ReplayTestApp{ .perturb_frame = 2 };
    var failed = try changed.replay(layout_ctx, rec_out.written(), .{ .atlas_hash = "h" });
    defer failed.deinit();
    try std.testing.expect(!failed.ok);
    try std.testing.expectEqual(DivergenceKind.semantic_node, failed.first_divergence.?.kind);
    try std.testing.expectEqual(@as(u64, 2), failed.first_divergence.?.sim_index);
    try std.testing.expectEqualStrings("value", failed.first_divergence.?.detail);

    const cases = .{
        .{ "\"frames\":4", "\"frames\":3", "missing_checkpoint", 3 },
        .{ "\"frames\":4", "\"frames\":5", "extra_checkpoint", 4 },
        .{ "\"w\":80", "\"w\":79", "header_viewport", 0 },
        .{ "\"fps_num\":60", "\"fps_num\":30", "header_fps", 0 },
        .{ "\"atlas_hash\":\"h\"", "\"atlas_hash\":\"other\"", "header_atlas_hash", 0 },
        .{ "\"sim_index\":2", "\"sim_index\":8", "sim_index", 2 },
        .{ "\"session_cursor\":3", "\"session_cursor\":9", "session_cursor", 2 },
        .{ "\"focus\":\"btn\"", "\"focus\":null", "focus", 1 },
        .{ "\"settled\":false", "\"settled\":true", "settled", 1 },
    };
    inline for (cases) |case| {
        const bytes = try std.mem.replaceOwned(u8, allocator, rec_out.written(), case[0], case[1]);
        defer allocator.free(bytes);
        var fresh = ReplayTestApp{};
        var report = try fresh.replay(layout_ctx, bytes, .{ .atlas_hash = "h" });
        defer report.deinit();
        try std.testing.expect(!report.ok);
        try std.testing.expectEqualStrings(case[2], report.first_divergence.?.detail);
        try std.testing.expectEqual(@as(u64, case[3]), report.first_divergence.?.sim_index);
    }
}

test "replayTrace requires verification for golden PNG checkpoints unless explicitly skipped" {
    const bytes =
        \\{"trace_version":1,"format":"KTR1","viewport":{"w":80,"h":40,"dpr":1}}
        \\{"kind":"cmd","seq":0,"cmd":{"op":"seek","frames":1}}
        \\{"kind":"checkpoint","seq":0,"obs":{"sim_index":0,"session_cursor":1,"present_ordinal":1},"settled":true,"draws":2,"node_count":1,"nodes":[{"id":"btn","role":"button","value":"0:0","bounds":[0,0,40,16]}],"png":"golden.png"}
    ;
    const layout_ctx = try ReplayTestApp.initLayout();
    defer layout_ctx.deinit();
    for ([_]ReplayOptions{ .{}, .{ .capture_dir = std.Io.Dir.cwd() }, .{ .skip_pixel_diff = true } }) |opts| {
        var app = ReplayTestApp{};
        var report = try app.replay(layout_ctx, bytes, opts);
        defer report.deinit();
        try std.testing.expectEqual(opts.skip_pixel_diff, report.ok);
        if (!opts.skip_pixel_diff) {
            const d = report.first_divergence.?;
            try std.testing.expectEqual(DivergenceKind.pixel_diff, d.kind);
            try std.testing.expectEqualStrings("golden_png_unverified", d.detail);
        }
    }
}

test "replayTrace compares golden pixels from each observed frame" {
    const bytes =
        \\{"trace_version":1,"format":"KTR1","viewport":{"w":80,"h":40,"dpr":1}}
        \\{"kind":"cmd","seq":0,"cmd":{"op":"seek","frames":2}}
        \\{"kind":"checkpoint","seq":0,"obs":{"sim_index":0,"session_cursor":1,"present_ordinal":1},"settled":true,"draws":2,"node_count":1,"nodes":[{"id":"btn","role":"button","value":"0:0","bounds":[0,0,40,16]}],"png":"frame0.png"}
        \\{"kind":"checkpoint","seq":1,"obs":{"sim_index":1,"session_cursor":2,"present_ordinal":2},"focus":"btn","draws":2,"node_count":1,"nodes":[{"id":"btn","role":"button","value":"1:0","bounds":[0,0,40,16],"focused":true}],"png":"frame1.png"}
    ;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const layout_ctx = try ReplayTestApp.initLayout();
    defer layout_ctx.deinit();
    const opts = ReplayOptions{ .capture_dir = tmp.dir };
    var app = ReplayTestApp{ .capture_dir = tmp.dir };
    var sem = semantics_mod.SemanticTree.init(std.testing.allocator);
    defer sem.deinit();
    try ReplayTestApp.capture(&app, "frame0.png", &sem);
    app.sim = 1;
    try ReplayTestApp.capture(&app, "frame1.png", &sem);
    var good = try app.replay(layout_ctx, bytes, opts);
    defer good.deinit();
    try std.testing.expect(good.ok);

    app.pixel_offset = 1;
    var bad = try app.replay(layout_ctx, bytes, opts);
    defer bad.deinit();
    const d = bad.first_divergence.?;
    try std.testing.expectEqual(DivergenceKind.pixel_diff, d.kind);
    try std.testing.expectEqual(@as(u64, 0), d.sim_index);
    try std.testing.expectEqual(@as(u64, 1), d.pixel_diff.?.differing_pixels);

    var cross_gpu_ok = try app.replay(layout_ctx, bytes, .{ .capture_dir = tmp.dir, .max_channel_delta = 1 });
    defer cross_gpu_ok.deinit();
    try std.testing.expect(cross_gpu_ok.ok);

    app.pixel_offset = 2;
    var cross_gpu_bad = try app.replay(layout_ctx, bytes, .{ .capture_dir = tmp.dir, .max_channel_delta = 1 });
    defer cross_gpu_bad.deinit();
    try std.testing.expect(!cross_gpu_bad.ok);
    try std.testing.expectEqual(@as(u8, 2), cross_gpu_bad.first_divergence.?.pixel_diff.?.max_channel_delta);

    // Explicit checkpoint tolerance (1) still beats fallback pixel_tolerance (10) when max_channel_delta=0.
    const with_cp_tol =
        \\{"trace_version":1,"format":"KTR1","viewport":{"w":80,"h":40,"dpr":1}}
        \\{"kind":"cmd","seq":0,"cmd":{"op":"seek","frames":1}}
        \\{"kind":"checkpoint","seq":0,"obs":{"sim_index":0,"session_cursor":1,"present_ordinal":1},"settled":true,"draws":2,"node_count":1,"nodes":[{"id":"btn","role":"button","value":"0:0","bounds":[0,0,40,16]}],"png":"frame0.png","tolerance":1}
    ;
    var cp_tol_bad = try app.replay(layout_ctx, with_cp_tol, .{ .capture_dir = tmp.dir, .pixel_tolerance = 10 });
    defer cp_tol_bad.deinit();
    try std.testing.expect(!cp_tol_bad.ok);
    var floor_ok = try app.replay(layout_ctx, with_cp_tol, .{ .capture_dir = tmp.dir, .max_channel_delta = 2 });
    defer floor_ok.deinit();
    try std.testing.expect(floor_ok.ok);
}

test "TraceRecorder composes existing on_frame_observed hooks and records via handleCommandJson" {
    const layout_ctx = try ReplayTestApp.initLayout();
    defer layout_ctx.deinit();
    var app = ReplayTestApp{};
    var sess = session_mod.AgentSession.init(std.testing.allocator, layout_ctx, @import("kiln-core").headless.clock.VirtualClock.init(60, 1, 1), .{
        .ctx = &app,
        .update = ReplayTestApp.update,
        .layout = ReplayTestApp.layout,
    });
    defer sess.deinit();

    const PriorObs = struct {
        calls: u32 = 0,
        last_sim: u64 = 999,
        fn on(raw: *anyopaque, obs: session_mod.FrameObservation, _: *const semantics_mod.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            self.last_sim = obs.sim_index;
        }
    };
    var prior = PriorObs{};
    const base_hooks = session_mod.BackendHooks{
        .ctx = &app,
        .render_frame = ReplayTestApp.render,
        .viewport_info = ReplayTestApp.vp,
        .resize = ReplayTestApp.resize,
        .on_frame_observed = PriorObs.on,
        .observe_ctx = &prior,
    };

    var trace_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer trace_buf.deinit();
    var rec = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &trace_buf.writer,
        .session = &sess,
        .header = .{ .viewport_w = 80, .viewport_h = 40, .dpr = 1 },
    };
    var trace_buf_b: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer trace_buf_b.deinit();
    var rec_b = TraceRecorder{
        .allocator = std.testing.allocator,
        .writer = &trace_buf_b.writer,
        .session = &sess,
        .header = .{ .viewport_w = 80, .viewport_h = 40, .dpr = 1 },
    };
    var reply: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer reply.deinit();

    // Re-attaching across two recorders (`a -> b -> a`) must not cycle or drop the prior observer.
    const chained = rec.attach(rec_b.attach(rec.attach(base_hooks)));
    try rec.handleCommandJson(chained, "{\"op\":\"seek\",\"frames\":2}", &reply.writer);
    try rec.finish();
    try rec_b.finish();

    try std.testing.expectEqual(@as(u32, 2), prior.calls);
    try std.testing.expectEqual(@as(u64, 1), prior.last_sim);
    var parsed = try parseTrace(std.testing.allocator, trace_buf.written());
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 3), parsed.entries.len); // 1 cmd + 2 checkpoints
    var parsed_b = try parseTrace(std.testing.allocator, trace_buf_b.written());
    defer parsed_b.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed_b.entries.len); // 2 observed checkpoints
}
