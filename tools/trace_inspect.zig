//! Standalone KTR1 trace inspector: `--summary`, `--diff`, optional PNG tolerance compare, and `--json`.
const std = @import("std");
const kiln = @import("kiln");
// Coordinator re-exports `kiln.headless.trace` at merge; this worktree reaches the engine through session.
const trace_mod = kiln.headless.session.interaction_trace;
const png_mod = kiln.headless.png;

const USAGE =
    \\kiln-trace-inspect --summary <trace.ktr.ndjson> [--json]
    \\kiln-trace-inspect --diff <expected.ktr.ndjson> <actual.ktr.ndjson> [--json]
    \\    [--png-a <a.png> --png-b <b.png> [--max-channel-delta N | --tolerance N] [--diff-png out.png]]
    \\
;

pub fn main(init: std.process.Init.Minimal) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    const args = try init.args.toSlice(allocator);

    var json = false;
    var summary_path: ?[]const u8 = null;
    var diff_a: ?[]const u8 = null;
    var diff_b: ?[]const u8 = null;
    var png_a: ?[]const u8 = null;
    var png_b: ?[]const u8 = null;
    var diff_png: ?[]const u8 = null;
    var tolerance: u8 = 0;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try writeStdout(io, USAGE, .{});
            return;
        } else if (std.mem.eql(u8, a, "--json")) {
            json = true;
        } else if (std.mem.eql(u8, a, "--summary")) {
            summary_path = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--diff")) {
            diff_a = try nextArg(args, &i);
            diff_b = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--png-a")) {
            png_a = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--png-b")) {
            png_b = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--diff-png")) {
            diff_png = try nextArg(args, &i);
        } else if (std.mem.eql(u8, a, "--tolerance") or std.mem.eql(u8, a, "--max-channel-delta")) {
            tolerance = @max(tolerance, try std.fmt.parseInt(u8, try nextArg(args, &i), 10));
        } else {
            try writeStderr(io, "unknown argument: {s}\n{s}", .{ a, USAGE });
            std.process.exit(2);
        }
    }

    if (summary_path) |path| {
        try runSummary(allocator, io, path, json);
        return;
    }
    if (diff_a) |a_path| {
        try runDiff(allocator, io, a_path, diff_b.?, json, png_a, png_b, tolerance, diff_png);
        return;
    }
    try writeStderr(io, "{s}", .{USAGE});
    std.process.exit(2);
}

fn nextArg(args: []const []const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len) return error.MissingArgument;
    return args[i.*];
}

fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
}

fn runSummary(allocator: std.mem.Allocator, io: std.Io, path: []const u8, json: bool) !void {
    const bytes = try readFile(allocator, io, path);
    var trace = try trace_mod.parseTrace(allocator, bytes);
    defer trace.deinit();
    const sum = trace_mod.summarize(trace);
    if (json) {
        var buf: [4096]u8 = undefined;
        var out = std.Io.File.stdout().writerStreaming(io, &buf);
        try writeSummaryJson(&out.interface, sum);
        return out.interface.flush();
    }
    try writeStdout(io, "KTR1 seed={d} fps={d}/{d} viewport={d}x{d}@{d:.2} atlas={s} redacted={}\n", .{
        sum.header.seed, sum.header.fps_num, sum.header.fps_den, sum.header.viewport_w, sum.header.viewport_h, sum.header.dpr, sum.header.atlas_hash, sum.redacted,
    });
    try writeStdout(io, "cmds={d} checkpoints={d} draws_high_water={d}\n", .{ sum.cmd_count, sum.checkpoint_count, sum.draws_high_water });
    try writeStdout(io, "timeline last sim={d} cursor={d} present={d} record={?d} draws={d}\n", .{
        sum.last.sim_index, sum.last.session_cursor, sum.last.present_ordinal, sum.last.record_ordinal, sum.last.draws,
    });
    for (trace.entries, 0..) |e, idx| {
        if (e != .checkpoint) continue;
        const cp = e.checkpoint;
        try writeStdout(io, "  [{d}] sim={d} cursor={d} present={d} record={?d} draws={d} settled={}\n", .{
            idx, cp.sim_index, cp.session_cursor, cp.present_ordinal, cp.record_ordinal, cp.draws, cp.settled,
        });
    }
}

fn writeSummaryJson(writer: *std.Io.Writer, sum: trace_mod.TraceSummary) !void {
    const h = sum.header;
    try writer.print("{{\"trace_version\":{d},\"format\":", .{trace_mod.TRACE_VERSION});
    try std.json.Stringify.encodeJsonString(trace_mod.TRACE_FORMAT, .{}, writer);
    try writer.print(",\"seed\":{d},\"fps_num\":{d},\"fps_den\":{d},\"viewport\":{{\"w\":{d},\"h\":{d},\"dpr\":{d:.2}}},\"atlas_hash\":", .{
        h.seed, h.fps_num, h.fps_den, h.viewport_w, h.viewport_h, h.dpr,
    });
    try std.json.Stringify.encodeJsonString(h.atlas_hash, .{}, writer);
    try writer.print(",\"redacted\":{},\"cmds\":{d},\"checkpoints\":{d},\"draws_high_water\":{d},\"last\":{{\"sim_index\":{d},\"session_cursor\":{d},\"present_ordinal\":{d},\"record_ordinal\":{?d}}}}}\n", .{
        sum.redacted, sum.cmd_count, sum.checkpoint_count, sum.draws_high_water, sum.last.sim_index, sum.last.session_cursor, sum.last.present_ordinal, sum.last.record_ordinal,
    });
}

fn runDiff(
    allocator: std.mem.Allocator,
    io: std.Io,
    a_path: []const u8,
    b_path: []const u8,
    json: bool,
    png_a: ?[]const u8,
    png_b: ?[]const u8,
    tolerance: u8,
    diff_png: ?[]const u8,
) !void {
    const a_bytes = try readFile(allocator, io, a_path);
    const b_bytes = try readFile(allocator, io, b_path);
    var expected = try trace_mod.parseTrace(allocator, a_bytes);
    defer expected.deinit();
    var actual = try trace_mod.parseTrace(allocator, b_bytes);
    defer actual.deinit();
    if (trace_mod.diffTraces(expected, actual)) |d| {
        if (json) {
            try writeTraceDiffJson(io, d);
        } else {
            try writeStdout(io, "first divergence step={d} kind={s} element={s} detail={s} draws {d}->{d}\n", .{
                d.step_index, @tagName(d.kind), d.element_id, d.detail, d.expected_draws, d.actual_draws,
            });
        }
        std.process.exit(1);
    }
    if (png_a != null or png_b != null) {
        try diffPngs(allocator, io, png_a orelse return error.MissingArgument, png_b orelse return error.MissingArgument, tolerance, diff_png, json);
        return;
    }
    if (json) try writeStdout(io, "{{\"ok\":true}}\n", .{}) else try writeStdout(io, "traces match\n", .{});
}

fn writeTraceDiffJson(io: std.Io, d: trace_mod.TraceDiff) !void {
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    const writer = &out.interface;
    try writer.print("{{\"ok\":false,\"step_index\":{d},\"kind\":", .{d.step_index});
    try std.json.Stringify.encodeJsonString(@tagName(d.kind), .{}, writer);
    try writer.writeAll(",\"element_id\":");
    try std.json.Stringify.encodeJsonString(d.element_id, .{}, writer);
    try writer.writeAll(",\"detail\":");
    try std.json.Stringify.encodeJsonString(d.detail, .{}, writer);
    try writer.print(",\"expected_draws\":{d},\"actual_draws\":{d}}}\n", .{ d.expected_draws, d.actual_draws });
    try writer.flush();
}

fn diffPngs(
    allocator: std.mem.Allocator,
    io: std.Io,
    path_a: []const u8,
    path_b: []const u8,
    tolerance: u8,
    diff_png: ?[]const u8,
    json: bool,
) !void {
    const a_bytes = try readFile(allocator, io, path_a);
    const b_bytes = try readFile(allocator, io, path_b);
    var a = try png_mod.decodePng(allocator, a_bytes);
    defer a.deinit(allocator);
    var b = try png_mod.decodePng(allocator, b_bytes);
    defer b.deinit(allocator);
    if (a.width != b.width or a.height != b.height) {
        if (json) {
            try writeStdout(io, "{{\"ok\":false,\"kind\":\"pixel_diff\",\"detail\":\"png_size_mismatch\",\"expected_size\":[{d},{d}],\"actual_size\":[{d},{d}]}}\n", .{ a.width, a.height, b.width, b.height });
        } else {
            try writeStdout(io, "png size mismatch {d}x{d} vs {d}x{d}\n", .{ a.width, a.height, b.width, b.height });
        }
        std.process.exit(1);
    }
    var max_delta: u8 = 0;
    var differing: u64 = 0;
    var first: [2]u32 = .{ 0, 0 };
    var sum_sq: f64 = 0;
    const pixels = @as(usize, a.width) * @as(usize, a.height);
    var i: usize = 0;
    while (i < pixels) : (i += 1) {
        var local_max: u8 = 0;
        inline for (0..4) |c| {
            const da = absDiff(a.rgba[i * 4 + c], b.rgba[i * 4 + c]);
            if (da > local_max) local_max = da;
            const df: f64 = @floatFromInt(da);
            sum_sq += df * df;
        }
        if (local_max > max_delta) max_delta = local_max;
        if (local_max > tolerance) {
            if (differing == 0) first = .{ @intCast(i % a.width), @intCast(i / a.width) };
            differing += 1;
        }
    }
    const rmse = @sqrt(sum_sq / @as(f64, @floatFromInt(@max(pixels * 4, 1))));
    if (diff_png) |out_path| try writeDiffPng(allocator, io, a, b, tolerance, out_path);
    if (differing == 0) {
        if (json) try writeStdout(io, "{{\"ok\":true,\"pixel_diff\":{{\"max_channel_delta\":{d},\"differing_pixels\":0,\"rmse\":{d:.6}}}}}\n", .{ max_delta, rmse }) else try writeStdout(io, "png match max_delta={d} rmse={d:.6}\n", .{ max_delta, rmse });
        return;
    }
    if (json) {
        try writeStdout(io, "{{\"ok\":false,\"kind\":\"pixel_diff\",\"pixel_diff\":{{\"max_channel_delta\":{d},\"differing_pixels\":{d},\"rmse\":{d:.6},\"first_diff_pixel\":[{d},{d}]}}}}\n", .{
            max_delta, differing, rmse, first[0], first[1],
        });
    } else {
        try writeStdout(io, "pixel diff max_delta={d} differing={d} rmse={d:.6} first=({d},{d})\n", .{ max_delta, differing, rmse, first[0], first[1] });
    }
    std.process.exit(1);
}

fn absDiff(a: u8, b: u8) u8 {
    return if (a > b) a - b else b - a;
}

fn writeDiffPng(allocator: std.mem.Allocator, io: std.Io, a: png_mod.DecodedPng, b: png_mod.DecodedPng, tolerance: u8, out_path: []const u8) !void {
    const pixels = @as(usize, a.width) * @as(usize, a.height);
    const rgba = try allocator.alloc(u8, pixels * 4);
    defer allocator.free(rgba);
    var i: usize = 0;
    while (i < pixels) : (i += 1) {
        var local_max: u8 = 0;
        inline for (0..4) |c| local_max = @max(local_max, absDiff(a.rgba[i * 4 + c], b.rgba[i * 4 + c]));
        if (local_max > tolerance) {
            rgba[i * 4 ..][0..4].* = .{ 255, 0, 255, 255 };
        } else {
            rgba[i * 4 + 0] = b.rgba[i * 4 + 0] / 3;
            rgba[i * 4 + 1] = b.rgba[i * 4 + 1] / 3;
            rgba[i * 4 + 2] = b.rgba[i * 4 + 2] / 3;
            rgba[i * 4 + 3] = 255;
        }
    }
    const png = try png_mod.encodePng(allocator, @intCast(a.width), @intCast(a.height), rgba);
    defer allocator.free(png);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = png });
}

fn writeStdout(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}

fn writeStderr(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [1024]u8 = undefined;
    var w = std.Io.File.stderr().writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}
