//! `zig build smoke-android`: PIC static library that an Android NDK clang driver links into a
//! shared object (`-shared -Wl,-z,defs`). Exercises the Zig <-> C Clay measure-text trampoline,
//! Clay's emulated-TLS `Clay__currentContext`, `SemanticTree`, and `kiln.motion.Spring` float math.
//! The exported `kiln_android_smoke_render` keeps the GPU renderer, `TextureCache`, and `text.wrap`
//! paths in the archive for CI's TLS & `-lGLESv3` link gate.
//!
//! `kiln_android_smoke_probe()` returns `ALL_OK` (0xF) when every check passes.
const std = @import("std");
const kiln = @import("kiln");
const clay = kiln.layout.clay;

pub const ALL_OK: u32 = 0xF;

/// TLS-free panic handler. Zig lowers Zig `threadlocal`s to native ELF TLS on Android
/// (no emutls), and the default panic handler touches `std.debug.panic_stage`; bionic before
/// API 29 cannot load a shared object with a PT_TLS segment. Aborting gives a SIGABRT tombstone.
pub const panic = std.debug.FullPanic(androidPanic);

/// The default `std.log` sink takes `std.Progress`'s recursive stderr mutex, which reads the
/// thread-local `Thread.getCurrentId()`; stderr also goes nowhere on Android. Real apps route
/// this to logcat (`__android_log_write`); the smoke probe drops log lines.
pub const std_options: std.Options = .{ .logFn = androidLog };

fn androidLog(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    _ = level;
    _ = scope;
    _ = format;
    _ = args;
}

fn androidPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    _ = msg;
    _ = first_trace_addr;
    std.c.abort();
}

var measure_calls: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

fn measure(
    text: []const u8,
    font_id: u16,
    font_size: u16,
    letter_spacing: u16,
    user_data: ?*anyopaque,
) clay.c.Clay_Dimensions {
    _ = font_id;
    _ = letter_spacing;
    _ = user_data;
    _ = measure_calls.fetchAdd(1, .monotonic);
    const size: f32 = @floatFromInt(font_size);
    return .{ .width = @as(f32, @floatFromInt(text.len)) * size * 0.5, .height = size };
}

pub export fn kiln_android_smoke_probe() u32 {
    var mask: u32 = 0;
    const a = std.heap.c_allocator;

    if (clay.LayoutContext.init(a, .{ .width = 320, .height = 200, .max_elements = 64 }, measure, null)) |ctx| {
        defer ctx.deinit();
        var sem = kiln.layout.semantics.SemanticTree.init(a);
        defer sem.deinit();
        const root_id = clay.id("root");
        ctx.beginLayout();
        clay.openElement(.{
            .id = root_id,
            .layout = .{ .sizing = .{ .width = clay.sizingGrow(), .height = clay.sizingGrow() } },
        });
        sem.annotate(root_id, .{
            .id = "root",
            .role = .button,
            .label = "root",
            .actions = .{ .click = true },
        });
        clay.text("kiln on android", .{ .fontSize = 16, .textColor = clay.rgba(255, 255, 255, 255) });
        clay.closeElement();
        const cmds = ctx.endLayout();
        sem.resolve(ctx);
        if (cmds.length > 0) mask |= 1 << 0;
        if (ctx.elementCount() >= 2 and measure_calls.load(.monotonic) > 0) mask |= 1 << 1;
        if (sem.hitTest(10.0, 10.0) != null) mask |= 1 << 3;
    } else |_| {}

    var spring = kiln.motion.Spring.init(0.0);
    spring.setTarget(1.0, false);
    spring.advance(4.0, false);
    if (spring.isSettled() and @abs(spring.value - 1.0) < 0.01) mask |= 1 << 2;
    return mask;
}

/// Link-reachability probe for the GPU path real Android apps ship: renderer init (including
/// the `glProgramBinary` disk cache), KLA1 atlas load, and a frame render. Never called by the
/// smoke test; exporting it pulls that code into the archive so CI's TLS gate inspects it.
/// Requires a current GLES 3 context. Returns 1 on success, 0 on failure.
pub export fn kiln_android_smoke_render(atlas_ptr: ?[*]const u8, atlas_len: usize, fb_w: i32, fb_h: i32) u32 {
    const a = std.heap.c_allocator;
    const blob: ?[]const u8 = if (atlas_ptr) |p| p[0..atlas_len] else null;
    const w: f32 = @floatFromInt(@max(fb_w, 1));
    const h: f32 = @floatFromInt(@max(fb_h, 1));
    const r = kiln.gfx.renderer.Renderer.init(a, .{
        .fb_width = fb_w,
        .fb_height = fb_h,
        .logical_width = w,
        .logical_height = h,
    }, blob) catch return 0;
    defer r.deinit();
    r.render(.{ .length = 0, .capacity = 0, .internalArray = null }, .{
        .logical_w = w,
        .logical_h = h,
        .fb_w = fb_w,
        .fb_h = fb_h,
    });
    // Keep `TextureCache` (RGBA8 + compressed ETC2) in the Android API 28 TLS & `-Wl,-z,defs -lGLESv3` link gate.
    const rgba: [64]u8 = @splat(255);
    if (r.textures.uploadRgba("smoke_rgba", 4, 4, &rgba, .{})) |ref| {
        if (ref.tex_id == 0) return 0;
    } else |_| {}
    const etc2: [8]u8 = @splat(0);
    if (r.textures.uploadCompressedEtc2("smoke_etc2", 4, 4, 1, &etc2, false)) |ref| {
        if (ref.tex_id == 0) return 0;
    } else |_| {}
    // Keep `kiln.text.wrap` (`wrapWords` + `fitText`) in the Android API 28 TLS gate.
    if (r.text_atlas) |atlas| {
        var wrap_arena = std.heap.ArenaAllocator.init(a);
        defer wrap_arena.deinit();
        var lines: [4][]const u8 = undefined;
        const wrapped = kiln.text.wrap.wrapWords(atlas, "kiln android smoke wrap", 0, 16, w, &lines);
        const fitted = kiln.text.wrap.fitText(wrap_arena.allocator(), atlas, "kiln android smoke fit", 0, 16, 10, w);
        if (wrapped.count == 0 and fitted.text.len == 0) return 0;
    }
    // Keep GLES 3.0 tile-discard and depth-clear entry points in the Android API 28 `-Wl,-z,defs -lGLESv3` link gate.
    // `clearDepth(1.0)` sets the default GL clear depth solely to force `-lGLESv3` symbol resolution (`glClearDepthf`, not `glClearDepth`).
    const gl = kiln.gfx.gl.c;
    comptime std.debug.assert(!@hasDecl(gl, "glClearDepth"));
    kiln.gfx.gl.clearDepth(1.0);
    if (comptime @hasDecl(gl, "glInvalidateFramebuffer")) {
        const discard = [_]gl.GLenum{ gl.GL_DEPTH, gl.GL_STENCIL };
        gl.glInvalidateSubFramebuffer(gl.GL_FRAMEBUFFER, discard.len, &discard, 0, 0, @max(fb_w, 1), @max(fb_h, 1));
        gl.glInvalidateFramebuffer(gl.GL_FRAMEBUFFER, discard.len, &discard);
    }
    return 1;
}
