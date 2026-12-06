//! Shared persistent worker pool for CPU-bound Kiln subsystems (PNG, Readback, EAC, LZ4).
//! Eliminates per-call `std.Thread.spawn`/`join` overhead while remaining safe on 1-core hosts.
const std = @import("std");

var g_pool: std.Thread.Pool = undefined;
var g_pool_ready: bool = false;
var g_pool_once = std.once(initPool);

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
/// blocking until all helpers have finished.
pub fn dispatch(max_helpers: usize, ctx: anytype, comptime worker_fn: fn (@TypeOf(ctx)) void) void {
    g_pool_once.call();
    if (!g_pool_ready or max_helpers == 0) {
        worker_fn(ctx);
        return;
    }
    const helpers = @min(g_pool.threads.len, max_helpers);
    if (helpers == 0) {
        worker_fn(ctx);
        return;
    }
    var wg: std.Thread.WaitGroup = .{};
    for (0..helpers) |_| {
        g_pool.spawnWg(&wg, worker_fn, .{ctx});
    }
    worker_fn(ctx);
    wg.wait();
}
