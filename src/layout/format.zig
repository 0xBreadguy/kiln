//! Small label formatter: parse literal templates at comptime, then share the
//! allocation, number formatting, and copy loops across all screen builders.
const std = @import("std");

const max_args = 6;
const Arg = union(enum) {
    str: []const u8,
    unsigned: u64,
    signed: i64,
    float32: f32,
    float64: f64,
    float32_2: f32,
    float64_2: f64,
};

pub fn allocPrint(allocator: std.mem.Allocator, comptime format: []const u8, args: anytype) []const u8 {
    const n = args.len;
    if (n > max_args) @compileError("too many label format arguments");
    const template = comptime blk: {
        var literal: [n + 1][]const u8 = undefined;
        var spec: [n][]const u8 = undefined;
        var pos: usize = 0;
        for (0..n) |i| {
            const open = std.mem.findScalarPos(u8, format, pos, '{') orelse @compileError("missing label format field");
            const close = std.mem.findScalarPos(u8, format, open + 1, '}') orelse @compileError("unclosed label format field");
            literal[i] = format[pos..open];
            spec[i] = format[open + 1 .. close];
            pos = close + 1;
        }
        literal[n] = format[pos..];
        for (literal) |s| if (std.mem.findAny(u8, s, "{}") != null) @compileError("unexpected brace in label template");
        break :blk .{ .literal = literal, .spec = spec };
    };
    const Static = struct {
        const literal = template.literal;
    };
    var values: [n]Arg = undefined;
    inline for (args, template.spec, 0..) |arg, spec, i| {
        if (comptime std.mem.eql(u8, spec, "s")) {
            values[i] = .{ .str = arg };
        } else if (comptime std.mem.eql(u8, spec, "d")) {
            values[i] = switch (@typeInfo(@TypeOf(arg))) {
                .int => |int| if (int.signedness == .signed) .{ .signed = arg } else .{ .unsigned = arg },
                .comptime_int => if (arg < 0) .{ .signed = arg } else .{ .unsigned = arg },
                else => @compileError("expected integer label field"),
            };
        } else if (comptime std.mem.eql(u8, spec, "d:.1")) {
            values[i] = switch (@TypeOf(arg)) {
                f32 => .{ .float32 = arg },
                f64 => .{ .float64 = arg },
                else => @compileError("expected float label field"),
            };
        } else if (comptime std.mem.eql(u8, spec, "d:.2")) {
            values[i] = switch (@TypeOf(arg)) {
                f32 => .{ .float32_2 = arg },
                f64 => .{ .float64_2 = arg },
                else => @compileError("expected float label field"),
            };
        } else @compileError("unsupported label format field");
    }
    return join(allocator, &Static.literal, &values);
}

fn formatIntFast(buf: *[24]u8, mag: u64, neg: bool) []const u8 {
    var x = mag;
    var pos: usize = 24;
    while (true) {
        pos -= 1;
        buf[pos] = @intCast('0' + (x % 10));
        x /= 10;
        if (x == 0) break;
    }
    if (neg) {
        pos -= 1;
        buf[pos] = '-';
    }
    return buf[pos..24];
}

fn formatArgFast(buf: *[64]u8, int_buf: *[24]u8, arg: Arg) ?[]const u8 {
    return switch (arg) {
        .str => |s| s,
        .unsigned => |v| formatIntFast(int_buf, v, false),
        .signed => |v| formatIntFast(int_buf, if (v < 0) @as(u64, 0) -% @as(u64, @bitCast(v)) else @intCast(v), v < 0),
        inline .float32, .float64 => |v| std.fmt.bufPrint(buf, "{d:.1}", .{v}) catch null,
        inline .float32_2, .float64_2 => |v| std.fmt.bufPrint(buf, "{d:.2}", .{v}) catch null,
    };
}

noinline fn join(allocator: std.mem.Allocator, literal: []const []const u8, args: []const Arg) []const u8 {
    var fast_buf: [256]u8 = undefined;
    var fpos: usize = 0;
    const fits_fast = blk: {
        for (args, 0..) |arg, i| {
            const lit = literal[i];
            if (fpos + lit.len > fast_buf.len) break :blk false;
            @memcpy(fast_buf[fpos..][0..lit.len], lit);
            fpos += lit.len;
            var int_buf: [24]u8 = undefined;
            var flt_buf: [64]u8 = undefined;
            const piece = formatArgFast(&flt_buf, &int_buf, arg) orelse break :blk false;
            if (fpos + piece.len > fast_buf.len) break :blk false;
            @memcpy(fast_buf[fpos..][0..piece.len], piece);
            fpos += piece.len;
        }
        const tail = literal[args.len];
        if (fpos + tail.len > fast_buf.len) break :blk false;
        @memcpy(fast_buf[fpos..][0..tail.len], tail);
        fpos += tail.len;
        break :blk true;
    };
    if (fits_fast) return allocator.dupe(u8, fast_buf[0..fpos]) catch "";

    // Fallback for unusually long formatted labels (> 256 bytes)
    var int_scratch: [max_args][24]u8 = undefined;
    var flt_scratch: [max_args][64]u8 = undefined;
    var parts: [2 * max_args + 1][]const u8 = undefined;
    for (args, 0..) |arg, i| {
        parts[i * 2] = literal[i];
        parts[i * 2 + 1] = formatArgFast(&flt_scratch[i], &int_scratch[i], arg) orelse return "";
    }
    parts[args.len * 2] = literal[args.len];
    return std.mem.concat(allocator, u8, parts[0 .. args.len * 2 + 1]) catch "";
}

test "label formatting matches std.fmt for strings, integers and decimal floats" {
    var buf: [128]u8 = undefined;
    var arena = std.heap.FixedBufferAllocator.init(&buf);
    const args = .{ "example", @as(i64, -19), @as(u64, std.math.maxInt(u64)), @as(f32, -0.0), @as(f64, 1.25), @as(f32, 2.39) };
    const spec = "{s} {d} {d} {d:.1} {d:.1} {d:.2}!";
    var expected: [128]u8 = undefined;
    try std.testing.expectEqualStrings(try std.mem.print(&expected, spec, args), allocPrint(arena.allocator(), spec, args));

    var long_buf: [600]u8 = undefined;
    var long_arena = std.heap.FixedBufferAllocator.init(&long_buf);
    const long_str: [260]u8 = @splat('x');
    const long_got = allocPrint(long_arena.allocator(), "{s}:{d}", .{ @as([]const u8, &long_str), @as(i32, -42) });
    try std.testing.expectEqual(@as(usize, 264), long_got.len);
    try std.testing.expect(std.mem.endsWith(u8, long_got, ":-42"));
}
