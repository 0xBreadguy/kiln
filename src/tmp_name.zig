//! TLS-free unique suffixes and monotonic timestamps for atomic writes and GPU uploads.
//!
//! `std.Thread.getCurrentId()` and `std.Io.Threaded` hold Zig `threadlocal` globals, which Zig
//! `0.17.1` lowers to native ELF TLS on Android. Bionic only supports ELF TLS from API 29, so any
//! code reachable from an Android runtime path must avoid them. Process id + an atomic u32 sequence
//! + POSIX clock timestamps stay unique across threads and processes without touching TLS.
const std = @import("std");
const builtin = @import("builtin");

var g_seq: std.atomic.Value(u32) = .init(0);

pub const Suffix = struct {
    pid: u64,
    seq: u32,
    ns: u64,
};

pub fn next() Suffix {
    return .{
        .pid = processId(),
        .seq = g_seq.fetchAdd(1, .monotonic),
        .ns = clockNs(.realtime),
    };
}

pub fn monotonicNs() u64 {
    return clockNs(.monotonic);
}

fn clockNs(comptime clk: enum { realtime, monotonic }) u64 {
    const Sys = if (builtin.link_libc) std.c else if (builtin.os.tag == .linux) std.os.linux else return 0;
    var ts: Sys.timespec = undefined;
    const id: Sys.CLOCK = if (clk == .realtime) .REALTIME else .MONOTONIC;
    if (Sys.clock_gettime(id, &ts) == 0) {
        return @as(u64, @intCast(@max(ts.sec, 0))) * std.time.ns_per_s + @as(u64, @intCast(@max(ts.nsec, 0)));
    }
    return 0;
}

fn processId() u64 {
    const Sys = if (builtin.link_libc) std.c else if (builtin.os.tag == .linux) std.os.linux else return 0;
    return @intCast(Sys.getpid());
}

test "tmp_name.next yields distinct suffixes on one thread" {
    const t0 = monotonicNs();
    const a = next();
    const b = next();
    const t1 = monotonicNs();
    try std.testing.expectEqual(a.pid, b.pid);
    try std.testing.expect(a.seq != b.seq);
    try std.testing.expect(t1 >= t0);
}

test "tmp_name.next stays unique across threads" {
    const N = 4;
    const PER = 256;
    var out: [N * PER]u32 = undefined;
    const Worker = struct {
        fn run(dst: []u32) void {
            for (dst) |*d| d.* = next().seq;
        }
    };
    var threads: [N]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Worker.run, .{out[i * PER .. (i + 1) * PER]});
    for (threads) |t| t.join();
    std.mem.sortUnstable(u32, &out, {}, std.sort.asc(u32));
    for (out[1..], out[0 .. out.len - 1]) |b, a| try std.testing.expect(a != b);
}
