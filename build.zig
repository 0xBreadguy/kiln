const std = @import("std");

pub const FontBakeEntry = struct {
    path: std.Build.LazyPath,
    /// Comma-separated pixel sizes to bake (e.g. "16,20,24,36").
    sizes: []const u8,
};

pub const BakeAtlasOptions = struct {
    output_name: []const u8 = "kiln_atlas.bin",
    width: u32 = 2048,
    max_height: u32 = 2048,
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
    for (opts.fonts) |font| {
        run.addArg("--font-file");
        run.addFileArg(font.path);
        run.addArg("--sizes");
        run.addArg(font.sizes);
    }
    return out_file;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // -------------------------------------------------------------------------
    // 1. Exported `kiln` Zig module (consumable via `build.zig.zon` path dep)
    // -------------------------------------------------------------------------
    const kiln_mod = b.addModule("kiln", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    kiln_mod.addIncludePath(b.path("deps"));
    kiln_mod.addCSourceFiles(.{
        .files = &.{ "deps/clay_impl.c", "deps/stb_write_impl.c" },
        // Mandatory Velvet/Kiln guardrail: -DCLAY_DISABLE_SIMD avoids ARM64 NEON hash collisions.
        .flags = &.{ "-std=c99", "-O2", "-fno-sanitize=undefined", "-DCLAY_DISABLE_SIMD" },
    });

    // -------------------------------------------------------------------------
    // 2. Host build-time font baker: `kiln-bake-atlas`
    // -------------------------------------------------------------------------
    const kiln_host_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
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
    unit_tests.addIncludePath(b.path("deps"));
    unit_tests.addCSourceFiles(.{
        .files = &.{ "deps/clay_impl.c", "deps/stb_write_impl.c" },
        .flags = &.{ "-std=c99", "-O2", "-fno-sanitize=undefined", "-DCLAY_DISABLE_SIMD" },
    });
    unit_tests.linkLibC();
    unit_tests.linkSystemLibrary("m");
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const atlas_tests = b.addTest(.{
        .root_source_file = b.path("src/text/atlas_tests.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    atlas_tests.root_module.addImport("kiln", kiln_mod);
    atlas_tests.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    atlas_tests.linkLibC();
    atlas_tests.linkSystemLibrary("m");
    const run_atlas_tests = b.addRunArtifact(atlas_tests);

    const test_step = b.step("test", "Run Kiln unit tests and KLA1 baked-atlas round-trip tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_atlas_tests.step);

    // -------------------------------------------------------------------------
    // 4. `kiln-demo` — Interactive SDL3 + Headless EGL + Multi-Pass RGBA16F Viewport Demo
    // -------------------------------------------------------------------------
    const demo = b.addExecutable(.{
        .name = "kiln-demo",
        .root_source_file = b.path("examples/demo_viewport.zig"),
        .target = target,
        .optimize = optimize,
    });
    demo.root_module.addImport("kiln", kiln_mod);
    demo.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    linkDesktop(demo, target);
    b.installArtifact(demo);

    const run_demo = b.addRunArtifact(demo);
    run_demo.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_demo.addArgs(args);
    const demo_step = b.step("demo", "Run kiln-demo (interactive SDL3, --headless, or --ndjson)");
    demo_step.dependOn(&run_demo.step);

    // -------------------------------------------------------------------------
    // 5. `zig build test-headless` — Real EGL GPU verification (multi-pass RGBA16F + semantic act/seek + 4K + PBO)
    // -------------------------------------------------------------------------
    const run_verify = b.addRunArtifact(demo);
    run_verify.addArg("--verify-headless");
    const verify_step = b.step("test-headless", "Run end-to-end headless EGL GPU, multi-pass viewport, semantic act/seek, and 4K PBO checks");
    verify_step.dependOn(&run_verify.step);
}

pub fn linkHeadless(step: *std.Build.Step.Compile) void {
    step.linkLibC();
    step.linkSystemLibrary("EGL");
    step.linkSystemLibrary("GLESv2");
    step.linkSystemLibrary("m");
}

pub fn linkDesktop(step: *std.Build.Step.Compile, target: std.Build.ResolvedTarget) void {
    step.linkLibC();
    step.linkSystemLibrary("SDL3");
    if (target.result.os.tag == .macos) {
        step.linkFramework("OpenGL");
    } else {
        step.linkSystemLibrary("EGL");
        step.linkSystemLibrary("GLESv2");
        step.linkSystemLibrary("m");
    }
}
