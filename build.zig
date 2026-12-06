const std = @import("std");

pub const FontSubset = struct {
    sizes: []const u8,
    chars: []const u8,
};

pub const FontBakeEntry = struct {
    path: std.Build.LazyPath,
    /// Comma-separated pixel sizes to bake (e.g. "16,20,24,36").
    sizes: []const u8,
    /// Optional UTF-8 glyph subset for all base sizes.
    subset: ?[]const u8 = null,
    /// Size-specific subsets override or extend the base sizes under this font ID.
    subset_sizes: []const FontSubset = &.{},
};

pub const BakeAtlasOptions = struct {
    output_name: []const u8 = "kiln_atlas.bin",
    width: u32 = 2048,
    max_height: u32 = 2048,
    /// Minimum word-space (`U+0020`/`U+00A0`) advance in ems for proportional fonts
    /// (`0.27` matches Inter/SF Pro and prevents small-px word-space collapse; `0` disables).
    min_space_em: f32 = 0.27,
    fonts: []const FontBakeEntry,
};

/// Build helper for Kiln consumers (Dolly, Velvet, etc.): runs `kiln-bake-atlas` on the host
/// and returns a `LazyPath` to the pre-baked `KLA1` (EAC R11 + LZ4) atlas binary.
pub fn addBakeAtlasStep(
    b: *std.Build,
    baker: *std.Build.Step.Compile,
    opts: BakeAtlasOptions,
) std.Build.LazyPath {
    const run = b.addRunArtifact(baker);
    run.addArg("--out");
    const out_file = run.addOutputFileArg(opts.output_name);
    run.addArg("--width");
    run.addArg(b.fmt("{d}", .{opts.width}));
    run.addArg("--max-height");
    run.addArg(b.fmt("{d}", .{opts.max_height}));
    run.addArg("--min-space-em");
    run.addArg(b.fmt("{d:.4}", .{opts.min_space_em}));
    for (opts.fonts) |font| {
        run.addArg("--font-file");
        run.addFileArg(font.path);
        run.addArg("--sizes");
        run.addArg(font.sizes);
        if (font.subset) |chars| {
            run.addArg("--subset");
            run.addArg(chars);
        }
        for (font.subset_sizes) |sub| {
            run.addArg("--subset-sizes");
            run.addArg(sub.sizes);
            run.addArg(sub.chars);
        }
    }
    return out_file;
}

pub fn build(b: *std.Build) void {
    const requested_android_api = b.option(u32, "android_api_level", "Minimum Android API level for Android targets (default: 28)");
    const android_ndk = b.option([]const u8, "android_ndk", "Android NDK root; generates a Zig libc file for Android `smoke-android` builds (otherwise pass --libc)");
    const target = withAndroidApiLevel(b, b.standardTargetOptions(.{}), requested_android_api);
    const optimize = b.standardOptimizeOption(.{});

    // -------------------------------------------------------------------------
    // 0. Exported `kiln-core` module: libc-free, thread-free pure Zig.
    //    `.target`/`.optimize`/`.link_libc` stay unset so the module inherits its
    //    importer's settings: freestanding wasm consumers set `.link_libc = false`
    //    while native consumers link libc, without conflicting module options.
    // -------------------------------------------------------------------------
    const kiln_core_mod = b.addModule("kiln-core", .{
        .root_source_file = b.path("src/core.zig"),
    });
    const core_import: std.Build.Module.Import = .{ .name = "kiln-core", .module = kiln_core_mod };

    // -------------------------------------------------------------------------
    // 1. Exported `kiln` Zig module (consumable via `build.zig.zon` path dep)
    // -------------------------------------------------------------------------
    const kiln_mod = b.addModule("kiln", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{core_import},
    });
    kiln_mod.addIncludePath(b.path("deps"));
    const clay_opt_flag: []const u8 = if (optimize == .ReleaseFast) "-O3" else "-O2";
    addClayCSource(b, kiln_mod, target, clay_opt_flag, requested_android_api);

    // -------------------------------------------------------------------------
    // 2. Host build-time font baker: `kiln-bake-atlas`
    // -------------------------------------------------------------------------
    const kiln_host_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &.{core_import},
    });
    kiln_host_mod.addIncludePath(b.path("deps"));

    const baker = b.addExecutable(.{
        .name = "kiln-bake-atlas",
        .root_source_file = b.path("tools/bake_atlas.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    baker.root_module.addImport("kiln", kiln_host_mod);
    baker.addIncludePath(b.path("deps"));
    baker.addCSourceFiles(.{
        .files = &.{"deps/stb_truetype_impl.c"},
        .flags = &.{ "-std=c99", "-O2", "-fno-sanitize=undefined" },
    });
    baker.linkLibC();
    b.installArtifact(baker);

    // Default demo atlas baked from Kiln's bundled OFL fonts
    const run_demo_bake = b.addRunArtifact(baker);
    run_demo_bake.addArg("--out");
    const demo_atlas = run_demo_bake.addOutputFileArg("kiln_demo_atlas.bin");
    run_demo_bake.addArg("--font-file");
    run_demo_bake.addFileArg(b.path("assets/fonts/PlusJakartaSans-Regular.ttf"));
    run_demo_bake.addArg("--sizes");
    run_demo_bake.addArg("14,16,18,22,28");
    run_demo_bake.addArg("--font-file");
    run_demo_bake.addFileArg(b.path("assets/fonts/PlusJakartaSans-Bold.ttf"));
    run_demo_bake.addArg("--sizes");
    run_demo_bake.addArg("14,16,20,28,36");
    run_demo_bake.addArg("--font-file");
    run_demo_bake.addFileArg(b.path("assets/fonts/JetBrainsMono-Medium.ttf"));
    run_demo_bake.addArg("--sizes");
    run_demo_bake.addArg("14,16,18");

    const bake_step = b.step("bake-atlas", "Bake Kiln's default demo KLA1 font atlas");
    bake_step.dependOn(&b.addInstallFile(demo_atlas, "kiln_demo_atlas.bin").step);

    // -------------------------------------------------------------------------
    // 3. `zig build test` — Pure CPU unit tests + KLA1 baked-atlas tests
    // -------------------------------------------------------------------------
    const unit_tests = b.addTest(.{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    unit_tests.root_module.addImport("kiln-core", kiln_core_mod);
    unit_tests.addIncludePath(b.path("deps"));
    addClayCSource(b, unit_tests.root_module, b.graph.host, clay_opt_flag, requested_android_api);
    unit_tests.linkLibC();
    unit_tests.linkSystemLibrary("m");
    const run_unit_tests = b.addRunArtifact(unit_tests);

    // Every test moved into `kiln-core` runs from the core root, which is never
    // linked against libc here (proves the core tests need neither libc nor Clay).
    const core_tests = b.addTest(.{
        .root_source_file = b.path("src/core.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run_core_tests = b.addRunArtifact(core_tests);

    const atlas_kiln_mod = if (target.query.isNative()) kiln_mod else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{core_import},
        });
        m.addIncludePath(b.path("deps"));
        addClayCSource(b, m, b.graph.host, clay_opt_flag, requested_android_api);
        break :blk m;
    };

    const atlas_tests = b.addTest(.{
        .root_source_file = b.path("src/text/atlas_tests.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    atlas_tests.root_module.addImport("kiln", atlas_kiln_mod);
    atlas_tests.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    const brand = b.path("assets/fonts/PlusJakartaSans-Regular.ttf");
    const mono = b.path("assets/fonts/JetBrainsMono-Medium.ttf");
    const subset_atlas = addBakeAtlasStep(b, baker, .{ .width = 512, .fonts = &.{
        .{ .path = brand, .sizes = "36", .subset = "velt?" },
        .{ .path = mono, .sizes = "16,64", .subset_sizes = &.{.{ .sizes = "64,32", .chars = "0123456789 -?" }} },
    } });
    const full_atlas = addBakeAtlasStep(b, baker, .{ .width = 512, .fonts = &.{
        .{ .path = brand, .sizes = "36" },
        .{ .path = mono, .sizes = "16,64,32" },
    } });
    const mono16_atlas = addBakeAtlasStep(b, baker, .{ .width = 512, .fonts = &.{
        .{ .path = mono, .sizes = "16" },
    } });
    atlas_tests.root_module.addAnonymousImport("mono16_atlas", .{ .root_source_file = mono16_atlas });
    atlas_tests.root_module.addAnonymousImport("subset_atlas", .{ .root_source_file = subset_atlas });
    atlas_tests.root_module.addAnonymousImport("full_atlas", .{ .root_source_file = full_atlas });
    atlas_tests.linkLibC();
    atlas_tests.linkSystemLibrary("m");
    const run_atlas_tests = b.addRunArtifact(atlas_tests);

    const test_step = b.step("test", "Run Kiln unit tests and KLA1 baked-atlas round-trip tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_core_tests.step);
    test_step.dependOn(&run_atlas_tests.step);

    // -------------------------------------------------------------------------
    // 4. `kiln-headless-verify` — Pure headless EGL/CGL verification binary (zero SDL3 dep)
    // -------------------------------------------------------------------------
    const headless_opts = b.addOptions();
    headless_opts.addOption(bool, "enable_sdl3", false);

    const headless_verify = b.addExecutable(.{
        .name = "kiln-headless-verify",
        .root_source_file = b.path("examples/demo_viewport.zig"),
        .target = target,
        .optimize = optimize,
    });
    headless_verify.root_module.addImport("kiln", kiln_mod);
    headless_verify.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    headless_verify.root_module.addOptions("build_options", headless_opts);
    linkHeadless(headless_verify, target);
    b.installArtifact(headless_verify);

    const run_verify = b.addRunArtifact(headless_verify);
    run_verify.addArg("--verify-headless");
    const verify_step = b.step("test-headless", "Run end-to-end headless EGL/CGL GPU, multi-pass viewport, semantic act/seek, and 4K PBO checks");
    verify_step.dependOn(&run_verify.step);

    // -------------------------------------------------------------------------
    // 5. `kiln-demo` — Interactive SDL3 + Headless Multi-Pass RGBA16F Viewport Demo
    // -------------------------------------------------------------------------
    const desktop_opts = b.addOptions();
    desktop_opts.addOption(bool, "enable_sdl3", true);

    const demo = b.addExecutable(.{
        .name = "kiln-demo",
        .root_source_file = b.path("examples/demo_viewport.zig"),
        .target = target,
        .optimize = optimize,
    });
    demo.root_module.addImport("kiln", kiln_mod);
    demo.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    demo.root_module.addOptions("build_options", desktop_opts);
    linkDesktop(demo, target);

    const install_demo = b.addInstallArtifact(demo, .{});
    const build_demo_step = b.step("build-demo", "Build interactive SDL3 kiln-demo binary");
    build_demo_step.dependOn(&install_demo.step);

    const run_demo = b.addRunArtifact(demo);
    run_demo.step.dependOn(&install_demo.step);
    if (b.args) |args| run_demo.addArgs(args);
    const demo_step = b.step("demo", "Run kiln-demo (interactive SDL3, --verify-headless, or --ndjson)");
    demo_step.dependOn(&run_demo.step);

    // -------------------------------------------------------------------------
    // 6. `zig build bench` — ReleaseFast Auto-Research Benchmark & Correctness Harness
    // -------------------------------------------------------------------------
    const kiln_bench_mod = if (optimize == .ReleaseFast) kiln_mod else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .link_libc = true,
            .imports = &.{core_import},
        });
        m.addIncludePath(b.path("deps"));
        addClayCSource(b, m, target, "-O3", requested_android_api);
        break :blk m;
    };

    const bench_exe = b.addExecutable(.{
        .name = "kiln-bench",
        .root_source_file = b.path("tools/bench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    bench_exe.root_module.addImport("kiln", kiln_bench_mod);
    bench_exe.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    linkHeadless(bench_exe, target);

    const run_bench = b.addRunArtifact(bench_exe);
    if (b.args) |args| run_bench.addArgs(args);
    const bench_step = b.step("bench", "Run ReleaseFast Auto-Research benchmark & correctness suite");
    bench_step.dependOn(&run_bench.step);

    // -------------------------------------------------------------------------
    // 7. `zig build smoke-core` — `kiln-core` on wasm32-freestanding, no libc, no imports.
    //    With a wasm `-Dtarget` (e.g. `-Dtarget=wasm32-freestanding -Dcpu=mvp`) builds that
    //    exact target as `kiln_core_smoke.wasm`; otherwise builds both the `mvp` and
    //    `generic+simd128` variants into `zig-out/wasm/`.
    // -------------------------------------------------------------------------
    const smoke_core_step = b.step("smoke-core", "Build kiln-core for wasm32-freestanding (mvp + simd128, link_libc=false)");
    const smoke_optimize: std.builtin.OptimizeMode = if (optimize == .Debug) .ReleaseSmall else optimize;
    if (target.result.cpu.arch.isWasm()) {
        addCoreWasmSmoke(b, smoke_core_step, kiln_core_mod, target, smoke_optimize, "kiln_core_smoke");
    } else {
        const variants = [_]struct { cpu: []const u8, name: []const u8 }{
            .{ .cpu = "mvp", .name = "kiln_core_smoke_mvp" },
            .{ .cpu = "generic+simd128", .name = "kiln_core_smoke_simd128" },
        };
        for (variants) |v| {
            const query = std.Target.Query.parse(.{ .arch_os_abi = "wasm32-freestanding", .cpu_features = v.cpu }) catch
                @panic("invalid built-in wasm smoke target");
            addCoreWasmSmoke(b, smoke_core_step, kiln_core_mod, b.resolveTargetQuery(query), smoke_optimize, v.name);
        }
    }

    // -------------------------------------------------------------------------
    // 8. `zig build smoke-android` — PIC static lib for NDK `-shared -Wl,-z,defs` linking.
    //    Bionic headers come from `-Dandroid_ndk=<ndk root>` (generated libc file) or a
    //    caller-supplied `--libc <file>`.
    //
    //    Zig 0.14.1 caveat: Zig-side `threadlocal`s (std's Debug-mode `Mutex` owner id,
    //    default panic/log handlers, `kiln.pool`) are emitted as native local-exec ELF TLS
    //    on Android (no emutls; Zig forces PIE there), which cannot link into `-shared`
    //    and which bionic < API 29 cannot load. The probe installs TLS-free panic/log
    //    handlers, and `-Doptimize=Debug` (the default) maps to ReleaseSafe here so the
    //    std mutex uses its TLS-free release implementation while keeping safety checks.
    // -------------------------------------------------------------------------
    const smoke_android_step = b.step("smoke-android", "Build the Android NDK smoke static library (requires an Android -Dtarget; Debug builds as ReleaseSafe)");
    if (!target.result.abi.isAndroid()) {
        smoke_android_step.dependOn(&b.addFail("smoke-android requires an Android -Dtarget (e.g. aarch64-linux-android.28 or arm-linux-androideabi.28 -Dcpu=baseline+v7a)").step);
    } else {
        const android_smoke_opt: std.builtin.OptimizeMode = if (optimize == .Debug) .ReleaseSafe else optimize;
        const android_kiln_mod = if (android_smoke_opt == optimize) kiln_mod else blk: {
            const m = b.createModule(.{
                .root_source_file = b.path("src/root.zig"),
                .target = target,
                .optimize = android_smoke_opt,
                .link_libc = true,
                .imports = &.{core_import},
            });
            m.addIncludePath(b.path("deps"));
            addClayCSource(b, m, target, "-O2", requested_android_api);
            break :blk m;
        };
        const android_smoke = b.addStaticLibrary(.{
            .name = "kiln_android_smoke",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/android_smoke.zig"),
                .target = target,
                .optimize = android_smoke_opt,
                .link_libc = true,
                .pic = true,
                .imports = &.{.{ .name = "kiln", .module = android_kiln_mod }},
            }),
        });
        android_smoke.linkLibC();
        if (android_ndk) |ndk| {
            if (androidLibcFile(b, ndk, target, effectiveAndroidApi(target, requested_android_api))) |libc_file| {
                android_smoke.setLibCFile(libc_file);
                smoke_android_step.dependOn(&b.addInstallArtifact(android_smoke, .{}).step);
            } else |err| {
                smoke_android_step.dependOn(&b.addFail(b.fmt("-Dandroid_ndk={s}: {s} (expected <ndk>/toolchains/llvm/prebuilt/<host>/sysroot)", .{ ndk, @errorName(err) })).step);
            }
        } else {
            smoke_android_step.dependOn(&b.addInstallArtifact(android_smoke, .{}).step);
        }
    }
}

/// Resolves the Android API level for `t`: `-Dandroid_api_level`, else the level in the
/// `-Dtarget` triple (`...-android.N`), else 28. Panics if both are given and disagree.
fn effectiveAndroidApi(t: std.Build.ResolvedTarget, requested: ?u32) u32 {
    const from_triple = t.query.android_api_level;
    if (requested) |api| {
        if (from_triple) |lvl| if (lvl != api)
            std.debug.panic("-Dandroid_api_level={d} conflicts with the Android API level {d} in -Dtarget; pass only one", .{ api, lvl });
        return api;
    }
    return from_triple orelse 28;
}

/// Pins Android targets to `effectiveAndroidApi` so Zig code, Clay, and the emitted triple
/// all agree (Zig 0.14's own Android default is API 14). Non-Android targets pass through.
fn withAndroidApiLevel(b: *std.Build, t: std.Build.ResolvedTarget, requested: ?u32) std.Build.ResolvedTarget {
    if (!t.result.abi.isAndroid()) return t;
    const api = effectiveAndroidApi(t, requested);
    if (t.query.android_api_level == api) return t;
    var query = t.query;
    query.android_api_level = api;
    return b.resolveTargetQuery(query);
}

/// Single source of truth for Clay's C flags (every module that compiles `src/root.zig`).
fn addClayCSource(
    b: *std.Build,
    mod: *std.Build.Module,
    mod_target: std.Build.ResolvedTarget,
    opt_flag: []const u8,
    android_api: ?u32,
) void {
    var flags = std.ArrayList([]const u8).init(b.allocator);
    // Mandatory Velvet/Kiln guardrail: -DCLAY_DISABLE_SIMD avoids ARM64 NEON hash collisions.
    // C11 enables `_Thread_local` Clay__currentContext for cross-thread LayoutContext safety.
    flags.appendSlice(&.{ "-std=c11", opt_flag, "-fno-sanitize=undefined", "-DCLAY_DISABLE_SIMD" }) catch @panic("OOM");
    if (mod_target.result.abi.isAndroid()) {
        const api = effectiveAndroidApi(mod_target, android_api);
        flags.appendSlice(&.{
            // Bionic only supports ELF TLS from API 29; emutls keeps `_Thread_local` portable.
            "-femulated-tls",
            // -U first so -D never trips -Wmacro-redefined under -Werror.
            "-U__ANDROID_API__",
            b.fmt("-D__ANDROID_API__={d}", .{api}),
        }) catch @panic("OOM");
        // armeabi-v7a: soft-float calling convention but hardware VFP instructions, instead of
        // Zig's `androideabi` soft-float default that turns Clay layout math into __aeabi_f* calls.
        switch (mod_target.result.cpu.arch) {
            .arm, .thumb => flags.append("-mfloat-abi=softfp") catch @panic("OOM"),
            else => {},
        }
    }
    mod.addCSourceFiles(.{ .files = &.{"deps/clay_impl.c"}, .flags = flags.items });
}

fn addCoreWasmSmoke(
    b: *std.Build,
    step: *std.Build.Step,
    core_mod: *std.Build.Module,
    wasm_target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    name: []const u8,
) void {
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/core_wasm_smoke.zig"),
            .target = wasm_target,
            .optimize = optimize,
            .link_libc = false,
            .imports = &.{.{ .name = "kiln-core", .module = core_mod }},
        }),
    });
    exe.entry = .disabled;
    // Export only `probe` (+ memory); `rdynamic` would also leak ReleaseSafe's ubsan runtime.
    exe.root_module.export_symbol_names = &.{"probe"};
    step.dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "wasm" } } }).step);
}

/// Generates a Zig `--libc` descriptor pointing at the NDK's bionic sysroot for `t`.
fn androidLibcFile(b: *std.Build, ndk: []const u8, t: std.Build.ResolvedTarget, api: u32) !std.Build.LazyPath {
    const host_tag = switch (b.graph.host.result.os.tag) {
        .linux => "linux-x86_64",
        .macos => "darwin-x86_64",
        .windows => "windows-x86_64",
        else => return error.UnsupportedNdkHost,
    };
    const triple = switch (t.result.cpu.arch) {
        .aarch64 => "aarch64-linux-android",
        .arm, .thumb => "arm-linux-androideabi",
        .x86 => "i686-linux-android",
        .x86_64 => "x86_64-linux-android",
        else => return error.UnsupportedAndroidArch,
    };
    const ndk_abs = std.fs.path.resolve(b.allocator, &.{ndk}) catch @panic("OOM");
    const sysroot = b.pathJoin(&.{ ndk_abs, "toolchains", "llvm", "prebuilt", host_tag, "sysroot" });
    const crt_dir = b.pathJoin(&.{ sysroot, "usr", "lib", triple, b.fmt("{d}", .{api}) });
    if (!dirExists(sysroot)) return error.NdkSysrootNotFound;
    if (!dirExists(crt_dir)) return error.NdkApiLevelNotFound;
    const contents = b.fmt(
        \\include_dir={s}
        \\sys_include_dir={s}
        \\crt_dir={s}
        \\msvc_lib_dir=
        \\kernel32_lib_dir=
        \\gcc_dir=
        \\
    , .{ b.pathJoin(&.{ sysroot, "usr", "include" }), b.pathJoin(&.{ sysroot, "usr", "include", triple }), crt_dir });
    const wf = b.addWriteFiles();
    return wf.add(b.fmt("android-{s}{d}.libc.txt", .{ triple, api }), contents);
}

fn dirExists(path: []const u8) bool {
    var d = std.fs.openDirAbsolute(path, .{}) catch return false;
    d.close();
    return true;
}

pub fn linkHeadless(step: *std.Build.Step.Compile, target: std.Build.ResolvedTarget) void {
    step.linkLibC();
    if (target.result.os.tag == .macos) {
        step.linkFramework("OpenGL");
    } else {
        step.linkSystemLibrary("EGL");
        step.linkSystemLibrary("GLESv2");
        step.linkSystemLibrary("m");
    }
}

pub fn linkDesktop(step: *std.Build.Step.Compile, target: std.Build.ResolvedTarget) void {
    step.linkLibC();
    if (target.result.os.tag == .macos) {
        if (dirExists("/opt/homebrew/include")) step.addSystemIncludePath(.{ .cwd_relative = "/opt/homebrew/include" });
        if (dirExists("/opt/homebrew/lib")) step.addLibraryPath(.{ .cwd_relative = "/opt/homebrew/lib" });
        if (dirExists("/usr/local/include")) step.addSystemIncludePath(.{ .cwd_relative = "/usr/local/include" });
        if (dirExists("/usr/local/lib")) step.addLibraryPath(.{ .cwd_relative = "/usr/local/lib" });
        step.linkSystemLibrary("SDL3");
        step.linkFramework("OpenGL");
    } else {
        step.linkSystemLibrary("SDL3");
        step.linkSystemLibrary("EGL");
        step.linkSystemLibrary("GLESv2");
        step.linkSystemLibrary("m");
    }
}
