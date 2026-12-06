//! Shared persistent worker pool for CPU-bound Kiln subsystems (PNG, Readback, EAC, LZ4).
//! Eliminates per-call `std.Thread.spawn`/`join` overhead while remaining safe on 1-core hosts.
const std = @import("std");

var g_pool: std.Thread.Pool = undefined;
var g_pool_ready: bool = false;
var g_pool_once = std.once(initPool);
threadlocal var tl_in_worker: bool = false;

fn initPool() void {
    const cpus = std.Thread.getCpuCount() catch 1;
    if (cpus <= 1) return;
    const n_workers = @min(cpus - 1, 15);
    g_pool.init(.{
        .allocator = std.heap.c_allocator,
        .n_jobs = n_workers,
    }) catch return;
    g_pool_ready = true;
}

pub fn workerCount() usize {
    g_pool_once.call();
    if (!g_pool_ready) return 0;
    return g_pool.threads.len;
}

/// Runs `worker_fn(ctx)` concurrently on the calling thread plus up to `max_helpers` pool threads,
/// blocking until all helpers have finished. Nested calls from inside a pool worker execute inline
/// to prevent pool-starvation deadlocks.
pub fn dispatch(max_helpers: usize, ctx: anytype, comptime worker_fn: fn (@TypeOf(ctx)) void) void {
    g_pool_once.call();
    if (!g_pool_ready or max_helpers == 0 or tl_in_worker) {
        worker_fn(ctx);
        return;
    }
    const helpers = @min(g_pool.threads.len, max_helpers);
    if (helpers == 0) {
        worker_fn(ctx);
        return;
    }
    const Runner = struct {
        fn run(c: @TypeOf(ctx)) void {
            const prev = tl_in_worker;
            tl_in_worker = true;
            defer tl_in_worker = prev;
            worker_fn(c);
        }
    };
    var wg: std.Thread.WaitGroup = .{};
    for (0..helpers) |_| {
        g_pool.spawnWg(&wg, Runner.run, .{ctx});
    }
    Runner.run(ctx);
    wg.wait();
}

test "re-entrant pool.dispatch completes without deadlock" {
    const Ctx = struct {
        outer: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        inner: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        fn innerFn(self: *@This()) void {
            _ = self.inner.fetchAdd(1, .monotonic);
        }
        fn outerFn(self: *@This()) void {
            const idx = self.outer.fetchAdd(1, .monotonic);
            if (idx < 4) dispatch(4, self, innerFn);
        }
    };
    var ctx = Ctx{};
    dispatch(4, &ctx, Ctx.outerFn);
    try std.testing.expect(ctx.outer.load(.monotonic) >= 1);
    try std.testing.expect(ctx.inner.load(.monotonic) >= 1);
}
