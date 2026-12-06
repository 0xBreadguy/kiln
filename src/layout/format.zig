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
            const open = std.mem.indexOfScalarPos(u8, format, pos, '{') orelse @compileError("missing label format field");
            const close = std.mem.indexOfScalarPos(u8, format, open + 1, '}') orelse @compileError("unclosed label format field");
            literal[i] = format[pos..open];
            spec[i] = format[open + 1 .. close];
            pos = close + 1;
        }
        literal[n] = format[pos..];
        for (literal) |s| if (std.mem.indexOfAny(u8, s, "{}") != null) @compileError("unexpected brace in label template");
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

fn formatUnsignedFast(buf: *[24]u8, v: u64) []const u8 {
    var x = v;
    var pos: usize = 24;
    if (x == 0) {
        buf[23] = '0';
        return buf[23..24];
    }
    while (x > 0) {
        pos -= 1;
        buf[pos] = @intCast('0' + (x % 10));
        x /= 10;
    }
    return buf[pos..24];
}

noinline fn join(allocator: std.mem.Allocator, literal: []const []const u8, args: []const Arg) []const u8 {
    var fast_buf: [256]u8 = undefined;
    var fpos: usize = 0;
    var fits_fast = true;

    for (args, 0..) |arg, i| {
        const lit = literal[i];
        if (fpos + lit.len > fast_buf.len) {
            fits_fast = false;
            break;
        }
        @memcpy(fast_buf[fpos..][0..lit.len], lit);
        fpos += lit.len;

        var num_buf: [24]u8 = undefined;
        var flt_buf: [64]u8 = undefined;
        const piece: []const u8 = switch (arg) {
            .str => |s| s,
            .unsigned => |v| formatUnsignedFast(&num_buf, v),
            .signed => |v| if (v >= 0)
                formatUnsignedFast(&num_buf, @intCast(v))
            else
                num_buf[0..std.fmt.formatIntBuf(&num_buf, v, 10, .lower, .{})],
            .float32 => |v| std.fmt.bufPrint(&flt_buf, "{d:.1}", .{v}) catch {
                fits_fast = false;
                break;
            },
            .float64 => |v| std.fmt.bufPrint(&flt_buf, "{d:.1}", .{v}) catch {
                fits_fast = false;
                break;
            },
            .float32_2 => |v| std.fmt.bufPrint(&flt_buf, "{d:.2}", .{v}) catch {
                fits_fast = false;
                break;
            },
            .float64_2 => |v| std.fmt.bufPrint(&flt_buf, "{d:.2}", .{v}) catch {
                fits_fast = false;
                break;
            },
        };
        if (fpos + piece.len > fast_buf.len) {
            fits_fast = false;
            break;
        }
        @memcpy(fast_buf[fpos..][0..piece.len], piece);
        fpos += piece.len;
    }

    if (fits_fast) {
        const tail = literal[args.len];
        if (fpos + tail.len <= fast_buf.len) {
            @memcpy(fast_buf[fpos..][0..tail.len], tail);
            fpos += tail.len;
            return allocator.dupe(u8, fast_buf[0..fpos]) catch "";
        }
    }

    // Fallback for unusually long formatted labels (> 256 bytes)
    var scratch: [max_args][320]u8 = undefined;
    var parts: [2 * max_args + 1][]const u8 = undefined;
    for (args, 0..) |arg, i| {
        const buf = &scratch[i];
        parts[i * 2] = literal[i];
        parts[i * 2 + 1] = switch (arg) {
            .str => |s| s,
            .unsigned => |v| buf[0..std.fmt.formatIntBuf(buf, v, 10, .lower, .{})],
            .signed => |v| buf[0..std.fmt.formatIntBuf(buf, v, 10, .lower, .{})],
            .float32 => |v| std.fmt.bufPrint(buf, "{d:.1}", .{v}) catch return "",
            .float64 => |v| std.fmt.bufPrint(buf, "{d:.1}", .{v}) catch return "",
            .float32_2 => |v| std.fmt.bufPrint(buf, "{d:.2}", .{v}) catch return "",
            .float64_2 => |v| std.fmt.bufPrint(buf, "{d:.2}", .{v}) catch return "",
        };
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
    try std.testing.expectEqualStrings(try std.fmt.bufPrint(&expected, spec, args), allocPrint(arena.allocator(), spec, args));
}
