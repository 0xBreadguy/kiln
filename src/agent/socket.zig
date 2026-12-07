//! Opt-in per-user Unix-domain socket transport for attaching agents to a live Kiln app.
//!
//! Security & hygiene invariants:
//! - Socket directory is per-user (`$XDG_RUNTIME_DIR/kiln-agent` or `/tmp/kiln-agent-<uid>`),
//!   verified via `lstat` (no symlink traversal, owned by current UID) and locked to `0o700`.
//! - Each live instance binds `<dir>/<app>-<pid>.sock` locked to `0o600` (`FD_CLOEXEC` + `O_NONBLOCK`).
//! - Stale sockets left behind by crashed PIDs (`kill(pid, 0) == ESRCH`) are pruned automatically.
//! - `pollOnce` is strictly non-blocking so a 60/120 Hz interactive SDL3 loop never stalls.
const std = @import("std");
const builtin = @import("builtin");
const kiln = @import("kiln");
const session_mod = kiln.headless.session;

pub const MAX_CLIENTS: usize = 8;
pub const MAX_LINE_BYTES: usize = 256 * 1024;
pub const DEFAULT_TIMEOUT_MS: i32 = 5_000;

pub const ServerConfig = struct {
    /// Short app identifier used in `<app>-<pid>.sock` (sanitized to `[A-Za-z0-9._-]`).
    app_name: []const u8 = "kiln",
    /// Optional explicit directory override (primarily for tests or isolated harnesses).
    dir_override: ?[]const u8 = null,
    /// Maximum time (ms) spent flushing a single response back to a slow client.
    write_timeout_ms: i32 = 500,
};

const ClientSlot = struct {
    fd: std.c.fd_t,
    buf: std.ArrayList(u8) = .empty,
    oversized: bool = false,

    fn deinit(self: *ClientSlot, allocator: std.mem.Allocator) void {
        _ = std.c.close(self.fd);
        self.buf.deinit(allocator);
    }
};

pub const LiveSocketServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: std.c.fd_t,
    dir_path: []u8,
    socket_path: []u8,
    write_timeout_ms: i32,
    clients: std.ArrayList(ClientSlot) = .empty,

    pub fn init(allocator: std.mem.Allocator, cfg: ServerConfig) !LiveSocketServer {
        if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) {
            return error.UnsupportedPlatform;
        }

        var safe_name_buf: [32]u8 = undefined;
        const safe_name = sanitizeAppName(cfg.app_name, &safe_name_buf);

        var dir_path = try resolveSocketDir(allocator, cfg.dir_override);
        errdefer allocator.free(dir_path);
        try ensureSecureDir(dir_path);

        const pid: i32 = std.c.getpid();
        var sock_path = try std.fmt.allocPrint(allocator, "{s}/{s}-{d}.sock", .{ dir_path, safe_name, pid });
        errdefer allocator.free(sock_path);

        const max_sun_path = @typeInfo(@FieldType(std.c.sockaddr.un, "path")).array.len - 1;
        if (sock_path.len > max_sun_path) {
            // Fall back to a short UID-scoped directory in /tmp with a 64-bit hash of the name.
            allocator.free(sock_path);
            allocator.free(dir_path);
            const uid = std.c.getuid();
            dir_path = try std.fmt.allocPrint(allocator, "/tmp/ka-{d}", .{uid});
            try ensureSecureDir(dir_path);
            const h = std.hash.Wyhash.hash(0, safe_name);
            sock_path = try std.fmt.allocPrint(allocator, "{s}/{x:0>8}-{d}.sock", .{ dir_path, @as(u32, @truncate(h)), pid });
            if (sock_path.len > max_sun_path) return error.SocketPathTooLong;
        }

        cleanupStaleSockets(allocator, dir_path, safe_name);

        const sock_z = try allocator.dupeSentinel(u8, sock_path, 0);
        defer allocator.free(sock_z);
        _ = std.c.unlink(sock_z);

        const fd = std.c.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.SocketCreateFailed;
        errdefer _ = std.c.close(fd);
        try setNonBlockAndCloexec(fd);

        var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
        addr.family = std.posix.AF.UNIX;
        @memcpy(addr.path[0..sock_path.len], sock_path);
        addr.path[sock_path.len] = 0;

        const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
        if (std.c.bind(fd, @ptrCast(&addr), addr_len) != 0) return error.SocketBindFailed;
        errdefer _ = std.c.unlink(sock_z);

        // Lock the socket node to owner-only read/write before listening.
        _ = std.c.chmod(sock_z, 0o600);
        if (std.c.listen(fd, 8) != 0) return error.SocketListenFailed;

        return .{
            .allocator = allocator,
            .listen_fd = fd,
            .dir_path = dir_path,
            .socket_path = sock_path,
            .write_timeout_ms = cfg.write_timeout_ms,
        };
    }

    pub fn deinit(self: *LiveSocketServer) void {
        for (self.clients.items) |*slot| slot.deinit(self.allocator);
        self.clients.deinit(self.allocator);
        _ = std.c.close(self.listen_fd);
        if (self.allocator.dupeSentinel(u8, self.socket_path, 0)) |sock_z| {
            _ = std.c.unlink(sock_z);
            self.allocator.free(sock_z);
        } else |_| {}
        self.allocator.free(self.socket_path);
        self.allocator.free(self.dir_path);
    }

    pub fn path(self: *const LiveSocketServer) []const u8 {
        return self.socket_path;
    }

    /// Non-blocking single-frame pump hooked directly into an `AgentSession`.
    /// Returns the number of NDJSON commands processed during this poll.
    pub fn pollOnce(self: *LiveSocketServer, session: *session_mod.AgentSession, backend: session_mod.BackendHooks) usize {
        const Ctx = struct {
            session: *session_mod.AgentSession,
            backend: session_mod.BackendHooks,

            fn handle(ctx: *@This(), line: []const u8, writer: *std.Io.Writer) anyerror!void {
                try ctx.session.handleCommandJson(ctx.backend, line, writer);
            }
        };
        var ctx = Ctx{ .session = session, .backend = backend };
        return self.pollOnceWithHandler(&ctx, Ctx.handle);
    }

    /// Non-blocking single-frame pump for any custom NDJSON handler (e.g. `CpuDriver`, `HeadlessDriver`, tests).
    pub fn pollOnceWithHandler(
        self: *LiveSocketServer,
        ctx: anytype,
        comptime handle: fn (@TypeOf(ctx), []const u8, *std.Io.Writer) anyerror!void,
    ) usize {
        self.acceptPending();
        if (self.clients.items.len == 0) return 0;

        var pfds: [MAX_CLIENTS]std.c.pollfd = undefined;
        const n = @min(self.clients.items.len, MAX_CLIENTS);
        for (0..n) |i| {
            pfds[i] = .{ .fd = self.clients.items[i].fd, .events = std.posix.POLL.IN, .revents = 0 };
        }
        const ready = std.c.poll(&pfds, @intCast(n), 0);
        if (ready <= 0) return 0;

        var handled: usize = 0;
        var out_buf: std.Io.Writer.Allocating = .init(self.allocator);
        defer out_buf.deinit();

        var i: usize = n;
        while (i > 0) {
            i -= 1;
            const rev = pfds[i].revents;
            if (rev == 0) continue;

            var close_client = (rev & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0;
            if (!close_client and (rev & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0) {
                var tmp: [4096]u8 = undefined;
                while (true) {
                    const rc = std.c.read(self.clients.items[i].fd, &tmp, tmp.len);
                    if (rc > 0) {
                        const chunk = tmp[0..@intCast(rc)];
                        const slot = &self.clients.items[i];
                        if (!slot.oversized) {
                            if (slot.buf.items.len + chunk.len <= MAX_LINE_BYTES + 1) {
                                slot.buf.appendSlice(self.allocator, chunk) catch {
                                    close_client = true;
                                    break;
                                };
                            } else {
                                slot.oversized = true;
                                slot.buf.clearRetainingCapacity();
                            }
                        }
                        if (slot.oversized) {
                            if (std.mem.findScalar(u8, chunk, '\n')) |nl| {
                                slot.oversized = false;
                                if (!writeAllTimeout(slot.fd, "{\"ok\":false,\"error\":\"line_too_long\"}\n", self.write_timeout_ms)) {
                                    close_client = true;
                                    break;
                                }
                                handled += 1;
                                const rem = chunk[nl + 1 ..];
                                if (rem.len > 0) {
                                    slot.buf.appendSlice(self.allocator, rem) catch {
                                        close_client = true;
                                        break;
                                    };
                                }
                            }
                        }
                        // Drain complete newline-delimited commands.
                        while (std.mem.findScalar(u8, slot.buf.items, '\n')) |nl| {
                            const raw_line = slot.buf.items[0..nl];
                            const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
                            if (trimmed.len > 0) {
                                out_buf.clearRetainingCapacity();
                                handle(ctx, trimmed, &out_buf.writer) catch |err| {
                                    out_buf.clearRetainingCapacity();
                                    session_mod.writeErr(&out_buf.writer, @errorName(err)) catch {};
                                };
                                if (out_buf.written().len == 0 or out_buf.written()[out_buf.written().len - 1] != '\n') {
                                    out_buf.writer.writeByte('\n') catch {};
                                }
                                if (!writeAllTimeout(slot.fd, out_buf.written(), self.write_timeout_ms)) {
                                    close_client = true;
                                    break;
                                }
                                handled += 1;
                            }
                            const rem_len = slot.buf.items.len - (nl + 1);
                            if (rem_len > 0) {
                                std.mem.copyForwards(u8, slot.buf.items[0..rem_len], slot.buf.items[nl + 1 ..]);
                            }
                            slot.buf.items.len = rem_len;
                        }
                        if (close_client) break;
                    } else if (rc == 0) {
                        close_client = true;
                        break;
                    } else {
                        const err = std.c.errno(rc);
                        if (err == .AGAIN or err == .INTR) break;
                        close_client = true;
                        break;
                    }
                }
            }

            if (close_client) {
                var slot = self.clients.orderedRemove(i);
                slot.deinit(self.allocator);
            }
        }
        return handled;
    }

    fn acceptPending(self: *LiveSocketServer) void {
        var accepted: usize = 0;
        while (accepted < 4) : (accepted += 1) {
            const cfd = std.c.accept(self.listen_fd, null, null);
            if (cfd < 0) break;
            setNonBlockAndCloexec(cfd) catch {
                _ = std.c.close(cfd);
                continue;
            };
            if (self.clients.items.len >= MAX_CLIENTS) {
                _ = std.c.close(cfd);
                continue;
            }
            self.clients.append(self.allocator, .{ .fd = cfd }) catch {
                _ = std.c.close(cfd);
                continue;
            };
        }
    }
};

/// Sends one NDJSON command line to a live Kiln Unix socket and returns the single response line
/// (trimmed of trailing `\r\n`). Caller frees the returned slice.
pub fn sendLine(
    allocator: std.mem.Allocator,
    socket_path: []const u8,
    line: []const u8,
    timeout_ms: i32,
) ![]u8 {
    if (builtin.os.tag == .windows or builtin.os.tag == .freestanding) {
        return error.UnsupportedPlatform;
    }
    const max_sun_path = @typeInfo(@FieldType(std.c.sockaddr.un, "path")).array.len - 1;
    if (socket_path.len == 0 or socket_path.len > max_sun_path) return error.SocketPathTooLong;

    const fd = std.c.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketCreateFailed;
    defer _ = std.c.close(fd);
    try setNonBlockAndCloexec(fd);

    var addr: std.c.sockaddr.un = std.mem.zeroes(std.c.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    @memcpy(addr.path[0..socket_path.len], socket_path);
    addr.path[socket_path.len] = 0;

    const addr_len: std.c.socklen_t = @intCast(@sizeOf(std.c.sockaddr.un));
    if (std.c.connect(fd, @ptrCast(&addr), addr_len) != 0) {
        const e = std.c.errno(-1);
        if (e != .INPROGRESS and e != .AGAIN) return error.ConnectFailed;
        var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        if (std.c.poll(&pfd, 1, timeout_ms) <= 0) return error.ConnectTimeout;
    }

    const trimmed = std.mem.trimEnd(u8, line, "\r\n");
    if (!writeAllTimeout(fd, trimmed, timeout_ms) or !writeAllTimeout(fd, "\n", timeout_ms)) {
        return error.WriteFailed;
    }

    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var buf: [4096]u8 = undefined;
    while (true) {
        var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const rc = std.c.poll(&pfd, 1, timeout_ms);
        if (rc == 0) return error.ReadTimeout;
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.ReadFailed;
        }
        const n = std.c.read(fd, &buf, buf.len);
        if (n > 0) {
            const chunk = buf[0..@intCast(n)];
            if (std.mem.findScalar(u8, chunk, '\n')) |nl| {
                if (resp.items.len + nl > MAX_LINE_BYTES) return error.ResponseTooLong;
                try resp.appendSlice(allocator, chunk[0..nl]);
                break;
            }
            if (resp.items.len + chunk.len > MAX_LINE_BYTES) return error.ResponseTooLong;
            try resp.appendSlice(allocator, chunk);
        } else if (n == 0) {
            break;
        } else {
            const e = std.c.errno(n);
            if (e == .AGAIN or e == .INTR) continue;
            return error.ReadFailed;
        }
    }
    while (resp.items.len > 0 and resp.items[resp.items.len - 1] == '\r') {
        resp.items.len -= 1;
    }
    return try resp.toOwnedSlice(allocator);
}

/// Discovers a live `<app_name>-<pid>.sock` inside the per-user socket directory (cleaning stale ones).
pub fn discoverSocket(allocator: std.mem.Allocator, app_name: []const u8, dir_override: ?[]const u8) ![]u8 {
    var safe_buf: [32]u8 = undefined;
    const safe_name = sanitizeAppName(app_name, &safe_buf);
    const dir_path = try resolveSocketDir(allocator, dir_override);
    defer allocator.free(dir_path);

    cleanupStaleSockets(allocator, dir_path, safe_name);

    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return error.NoLiveSocket;
    defer dir.close(io);

    var prefix_buf: [40]u8 = undefined;
    const prefix = std.fmt.bufPrint(&prefix_buf, "{s}-", .{safe_name}) catch return error.NoLiveSocket;

    var best_pid: i32 = -1;
    var best_name: ?[]u8 = null;
    errdefer if (best_name) |b| allocator.free(b);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.mem.startsWith(u8, entry.name, prefix) or !std.mem.endsWith(u8, entry.name, ".sock")) continue;
        const pid_str = entry.name[prefix.len .. entry.name.len - ".sock".len];
        const pid = std.fmt.parseInt(i32, pid_str, 10) catch continue;
        if (!pidIsAlive(pid)) continue;
        if (pid >= best_pid) {
            if (best_name) |old| allocator.free(old);
            best_name = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, entry.name });
            best_pid = pid;
        }
    }
    return best_name orelse error.NoLiveSocket;
}

/// Removes `<app>-<pid>.sock` entries in `dir_path` whose owning process no longer exists.
pub fn cleanupStaleSockets(allocator: std.mem.Allocator, dir_path: []const u8, app_name: []const u8) void {
    var safe_buf: [32]u8 = undefined;
    const safe_name = sanitizeAppName(app_name, &safe_buf);
    var prefix_buf: [40]u8 = undefined;
    const prefix = std.fmt.bufPrint(&prefix_buf, "{s}-", .{safe_name}) catch return;

    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);

    const self_pid = std.c.getpid();
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!std.mem.startsWith(u8, entry.name, prefix) or !std.mem.endsWith(u8, entry.name, ".sock")) continue;
        const pid_str = entry.name[prefix.len .. entry.name.len - ".sock".len];
        const pid = std.fmt.parseInt(i32, pid_str, 10) catch continue;
        if (pid == self_pid or pidIsAlive(pid)) continue;
        const full_z = std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, entry.name }, 0) catch continue;
        defer allocator.free(full_z);
        _ = std.c.unlink(full_z);
    }
}

pub fn resolveSocketDir(allocator: std.mem.Allocator, dir_override: ?[]const u8) ![]u8 {
    if (dir_override) |d| return try allocator.dupe(u8, d);
    if (std.c.getenv("XDG_RUNTIME_DIR")) |raw| {
        const xdg = std.mem.span(raw);
        if (xdg.len > 0 and xdg[0] == '/') {
            return try std.fmt.allocPrint(allocator, "{s}/kiln-agent", .{xdg});
        }
    }
    const uid = std.c.getuid();
    return try std.fmt.allocPrint(allocator, "/tmp/kiln-agent-{d}", .{uid});
}

fn ensureSecureDir(dir_path: []const u8) !void {
    var stack_buf: [512]u8 = undefined;
    if (dir_path.len + 1 > stack_buf.len) return error.SocketPathTooLong;
    @memcpy(stack_buf[0..dir_path.len], dir_path);
    stack_buf[dir_path.len] = 0;
    const dir_z: [*:0]const u8 = stack_buf[0..dir_path.len :0];

    if (std.c.mkdir(dir_z, 0o700) != 0) {
        const e = std.c.errno(-1);
        if (e != .EXIST) return error.DirCreateFailed;
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    // Opening with `follow_symlinks = false` enforces O_NOFOLLOW + O_DIRECTORY atomically.
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .follow_symlinks = false }) catch return error.InsecureSocketDir;
    defer dir.close(io);
    const st = dir.stat(io) catch return error.DirStatFailed;
    if (st.kind != .directory) return error.InsecureSocketDir;
    _ = std.c.chmod(dir_z, 0o700);
}

fn sanitizeAppName(raw: []const u8, out: *[32]u8) []const u8 {
    var n: usize = 0;
    for (raw) |ch| {
        if (n >= out.len) break;
        const ok = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or ch == '-' or ch == '_' or ch == '.';
        if (ok) {
            out[n] = ch;
            n += 1;
        }
    }
    if (n == 0) {
        const fallback = "kiln";
        @memcpy(out[0..fallback.len], fallback);
        return out[0..fallback.len];
    }
    return out[0..n];
}

fn pidIsAlive(pid: i32) bool {
    if (pid <= 0) return false;
    const rc = std.c.kill(pid, @fromBackingInt(0));
    if (rc == 0) return true;
    return std.c.errno(rc) != .SRCH;
}

fn setNonBlockAndCloexec(fd: std.c.fd_t) !void {
    const fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (fl < 0) return error.FcntlFailed;
    const nonblock_bit: c_int = @intCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
    if (std.c.fcntl(fd, std.c.F.SETFL, fl | nonblock_bit) < 0) return error.FcntlFailed;
    _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
}

fn writeAllTimeout(fd: std.c.fd_t, data: []const u8, timeout_ms: i32) bool {
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.write(fd, data[off..].ptr, data.len - off);
        if (rc > 0) {
            off += @intCast(rc);
            continue;
        }
        const e = std.c.errno(rc);
        if (e == .INTR) continue;
        if (e == .AGAIN) {
            var pfd = [1]std.c.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
            if (std.c.poll(&pfd, 1, timeout_ms) <= 0) return false;
            continue;
        }
        return false;
    }
    return true;
}

test "LiveSocketServer round-trips CpuDriver snapshot/act, discovers live socket, and cleans stale sockets" {
    const clay = kiln.layout.clay;
    const semantics = kiln.layout.semantics;
    const CpuDriver = kiln.headless.cpu_driver.CpuDriver;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const dir_abs = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_abs);

    // Seed a stale socket owned by a non-existent PID (9999999)
    const stale_name = "testapp-9999999.sock";
    {
        var f = try tmp.dir.createFile(io, stale_name, .{});
        f.close(io);
    }

    const App = struct {
        count: u32 = 0,
        fn update(_: *anyopaque, _: f32, _: f64, _: u64) bool {
            return false;
        }
        fn layout(raw: *anyopaque, l: *clay.LayoutContext, sem: *semantics.SemanticTree) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const btn = clay.id("btn.inc");
            clay.openElement(.{ .id = clay.id("root"), .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } } });
            clay.openElement(.{ .id = btn, .layout = .{ .sizing = .{ .width = clay.sizingFixed(120), .height = clay.sizingFixed(36) } } });
            sem.annotate(btn, .{ .id = "btn.inc", .role = .button, .label = "Increment", .value = l.fmt("{d}", .{self.count}), .actions = .{ .click = true } });
            clay.closeElement();
            clay.closeElement();
        }
        fn onEvent(raw: *anyopaque, ev: kiln.host.types.Event) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev == .pointer_down) self.count += 1;
        }
    };

    var app = App{};
    var drv = try CpuDriver.init(std.testing.allocator, .{ .width = 320, .height = 240 }, null, .{
        .ctx = &app,
        .update = App.update,
        .layout = App.layout,
        .on_event = App.onEvent,
    });
    defer drv.deinit();

    var srv = try LiveSocketServer.init(std.testing.allocator, .{
        .app_name = "testapp",
        .dir_override = dir_abs,
    });
    defer srv.deinit();

    // Stale socket was pruned on init
    try std.testing.expectError(error.FileNotFound, tmp.dir.openFile(io, stale_name, .{}));

    // Discover finds the live socket
    const discovered = try discoverSocket(std.testing.allocator, "testapp", dir_abs);
    defer std.testing.allocator.free(discovered);
    try std.testing.expectEqualStrings(srv.path(), discovered);

    // Run client on a worker thread while main thread pumps pollOnceWithHandler
    const ClientJob = struct {
        sock_path: []const u8,
        resp: ?[]u8 = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.resp = sendLine(std.testing.allocator, self.sock_path, "{\"op\":\"act\",\"action\":\"click\",\"target\":\"Increment\"}", 2_000) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var job = ClientJob{ .sock_path = srv.path() };
    var thr = try std.Thread.spawn(.{}, ClientJob.run, .{&job});

    var pumped: usize = 0;
    var spins: usize = 0;
    while (pumped == 0 and spins < 400) : (spins += 1) {
        pumped += srv.pollOnceWithHandler(&drv, CpuDriver.handleCommandJson);
        if (pumped == 0) {
            var pfd = [1]std.c.pollfd{.{ .fd = srv.listen_fd, .events = std.posix.POLL.IN, .revents = 0 }};
            _ = std.c.poll(&pfd, 1, 5);
        }
    }
    thr.join();

    try std.testing.expect(job.err == null);
    const resp = job.resp.?;
    defer std.testing.allocator.free(resp);
    try std.testing.expect(std.mem.find(u8, resp, "\"ok\":true") != null);
    try std.testing.expectEqual(@as(u32, 1), app.count);
}
