const std = @import("std");

pub const FontSubset = struct {
    sizes: []const u8,
    chars: []const u8,
};

pub const FontBakeEntry = struct {
    path: std.Build.LazyPath,
    /// Comma-separated bitmap pixel sizes. May be empty for a display-only font.
    sizes: []const u8 = "",
    /// Comma-separated display sizes baked as SDF faces under this font ID.
    sdf_sizes: ?[]const u8 = null,
    /// Optional UTF-8 glyph subset for all base sizes.
    subset: ?[]const u8 = null,
    /// Size-specific subsets override or extend the base sizes under this font ID.
    subset_sizes: []const FontSubset = &.{},
    /// Comma-separated display densities to bake every size (and subset size) for. "1,2" adds native
    /// 2x faces that the renderer picks by itself on HiDPI displays; layout still uses the 1x sizes.
    scales: []const u8 = "1",
    /// Additional UTF-8 codepoints included in every face in this atlas. Requests from all
    /// entries are merged. Each face falls back to '?' for scalars absent from its font.
    extra_codepoints: ?[]const u8 = null,
};

pub const SvgIconEntry = struct {
    pub const FillRule = enum { nonzero, evenodd };

    name: []const u8,
    /// Supply exactly one source. A file may contain path data or SVG path elements.
    /// Path coordinates use a zero-based viewbox with transforms already applied.
    path_d: ?[]const u8 = null,
    file: ?std.Build.LazyPath = null,
    viewbox_w: f32,
    viewbox_h: f32,
    size_px: u16 = 48,
    /// Positive widths render a round-joined, round-capped stroke in viewbox units.
    stroke_width: f32 = 0,
    fill_rule: FillRule = .nonzero,
    spread_px: f32 = 6.0,
};

pub const BakeAtlasOptions = struct {
    output_name: []const u8 = "kiln_atlas.bin",
    width: u32 = 2048,
    max_height: u32 = 2048,
    /// Minimum word-space (`U+0020`/`U+00A0`) advance in ems for proportional fonts
    /// (`0.27` matches Inter/SF Pro and prevents small-px word-space collapse; `0` disables).
    min_space_em: f32 = 0.27,
    fonts: []const FontBakeEntry,
    icons: []const SvgIconEntry = &.{},
    format: enum { auto, kla1, kla2 } = .auto,
    sdf_spread_px: f32 = 6.0,
};

/// Build helper for Kiln consumers: runs `kiln-bake-atlas` on the host
/// and returns a `LazyPath` to a pre-baked KLA1 or KLA2 (EAC R11 + LZ4) atlas.
pub fn addBakeAtlasStep(
    b: *std.Build,
    baker: *std.Build.Step.Compile,
    opts: BakeAtlasOptions,
) std.Build.LazyPath {
    const run = b.addRunArtifact(baker);
    run.addArg("--out");
    const out_file = run.addOutputFileArg2(opts.output_name, .{});
    run.addArgs(&.{
        "--width",        b.fmt("{d}", .{opts.width}),
        "--max-height",   b.fmt("{d}", .{opts.max_height}),
        "--min-space-em", b.fmt("{d:.4}", .{opts.min_space_em}),
    });
    if (opts.format != .auto) run.addArgs(&.{ "--format", @tagName(opts.format) });
    if (opts.sdf_spread_px != 6.0) run.addArgs(&.{ "--sdf-spread", b.fmt("{d}", .{opts.sdf_spread_px}) });
    for (opts.fonts) |font| {
        run.addArg("--font-file");
        run.addFileArg(font.path);
        run.addArgs(&.{ "--sizes", font.sizes });
        if (font.sdf_sizes) |sizes| run.addArgs(&.{ "--sdf-sizes", sizes });
        if (font.subset) |chars| run.addArgs(&.{ "--subset", chars });
        for (font.subset_sizes) |sub| run.addArgs(&.{ "--subset-sizes", sub.sizes, sub.chars });
        run.addArgs(&.{ "--scales", font.scales });
        if (font.extra_codepoints) |chars| run.addArgs(&.{ "--extra-codepoints", chars });
    }
    for (opts.icons) |icon| {
        if ((icon.path_d == null) == (icon.file == null))
            @panic("SvgIconEntry requires exactly one of path_d or file");
        run.addArgs(&.{
            if (icon.file == null) "--svg-icon" else "--svg-icon-file",
            icon.name,
            b.fmt("{d}", .{icon.viewbox_w}),
            b.fmt("{d}", .{icon.viewbox_h}),
            b.fmt("{d}", .{icon.size_px}),
            b.fmt("{d}", .{icon.stroke_width}),
            @tagName(icon.fill_rule),
            b.fmt("{d}", .{icon.spread_px}),
        });
        if (icon.file) |file| run.addFileArg(file) else run.addArg(icon.path_d.?);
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

    // -------------------------------------------------------------------------
    // 0b. Opt-in `kiln-behaviors` module: pure, libc-free interaction state machines.
    //     Leaves `.target`/`.optimize`/`.link_libc` unset like `kiln-core` so it works
    //     on native hosts, Android, and freestanding wasm32 with zero imports.
    // -------------------------------------------------------------------------
    const kiln_behaviors_mod = b.addModule("kiln-behaviors", .{
        .root_source_file = b.path("src/behaviors.zig"),
    });

    // -------------------------------------------------------------------------
    // 1. Exported `kiln` Zig module (consumable via `build.zig.zon` path dep)
    // -------------------------------------------------------------------------
    const kiln_mod = createKilnModule(b, "kiln", kiln_core_mod, target, optimize, requested_android_api, true);

    // -------------------------------------------------------------------------
    // 1b. Opt-in `kiln-agent` module (Unix-domain socket attachment + stdio MCP)
    //     Zero bytes and zero syscalls unless explicitly imported by a consumer.
    // -------------------------------------------------------------------------
    const agent_options = b.addOptions();
    agent_options.addOption([]const u8, "version", @import("build.zig.zon").version);
    const agent_build_options = agent_options.createModule();
    const agent_mod = b.addModule("kiln-agent", .{
        .root_source_file = b.path("src/agent.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "kiln", .module = kiln_mod },
            .{ .name = "kiln-core", .module = kiln_core_mod },
            .{ .name = "build_options", .module = agent_build_options },
        },
    });

    // -------------------------------------------------------------------------
    // 2. Host build-time font baker: `kiln-bake-atlas`
    // -------------------------------------------------------------------------
    const kiln_host_mod = createKilnModule(b, null, kiln_core_mod, b.graph.host, .fast, requested_android_api, false);

    const baker = b.addExecutable(.{
        .name = "kiln-bake-atlas",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/bake_atlas.zig"),
            .target = b.graph.host,
            .optimize = .fast,
            .link_libc = true,
            .imports = &.{.{ .name = "kiln", .module = kiln_host_mod }},
        }),
    });
    baker.root_module.addIncludePath(b.path("deps"));
    baker.root_module.addCSourceFiles(.{
        .files = &.{"deps/stb_truetype_impl.c"},
        .flags = &.{ "-std=c99", "-O2", "-fno-sanitize=undefined" },
    });
    b.installArtifact(baker);

    const regular_font = b.path("assets/fonts/PlusJakartaSans-Regular.ttf");
    const mono_font = b.path("assets/fonts/JetBrainsMono-Medium.ttf");

    // Default demo atlas baked from Kiln's bundled OFL fonts
    const demo_atlas = addBakeAtlasStep(b, baker, .{
        .output_name = "kiln_demo_atlas.bin",
        .fonts = &.{
            .{ .path = regular_font, .sizes = "14,16,18,22,28" },
            .{ .path = b.path("assets/fonts/PlusJakartaSans-Bold.ttf"), .sizes = "14,16,20,28,36" },
            .{ .path = mono_font, .sizes = "14,16,18" },
        },
    });

    const bake_step = b.step("bake-atlas", "Bake Kiln's default demo KLA1 font atlas");
    bake_step.dependOn(&b.addInstallFile(demo_atlas, "kiln_demo_atlas.bin").step);

    // -------------------------------------------------------------------------
    // 3. `zig build test` — Pure CPU unit tests + baked-atlas tests
    // -------------------------------------------------------------------------
    const test_step = b.step("test", "Run Kiln unit tests, baked-atlas tests, companion module tests, SDL3 host Sema check, and pure-CPU example tests");

    const unit_tests = b.addTest(.{
        .name = "kiln-unit-tests",
        .root_module = createKilnModule(b, null, kiln_core_mod, b.graph.host, optimize, requested_android_api, true),
    });
    unit_tests.root_module.linkSystemLibrary("m", .{});
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);

    // Core & behaviors tests never link libc (proving neither requires libc nor Clay).
    addHostTest(b, test_step, "kiln-core-tests", "src/core.zig", optimize, false, &.{}, &.{});
    addHostTest(b, test_step, "kiln-behaviors-tests", "src/behaviors.zig", optimize, false, &.{}, &.{});

    const atlas_kiln_mod = if (target.query.isNative())
        kiln_mod
    else
        createKilnModule(b, null, kiln_core_mod, b.graph.host, optimize, requested_android_api, true);

    // Checkout-only protocol model. Keep the host out of the default install.
    const tear_host = b.addExecutable(.{
        .name = "kiln-tear-host",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/tear/host.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "kiln", .module = atlas_kiln_mod }},
        }),
    });
    b.step("tear-host", "Install the CPU-only tear test host").dependOn(&b.addInstallArtifact(tear_host, .{}).step);

    const subset_atlas = addBakeAtlasStep(b, baker, .{ .output_name = "kiln_subset_atlas.bin", .width = 512, .fonts = &.{
        .{ .path = regular_font, .sizes = "36", .subset = "kiln?" },
        .{ .path = mono_font, .sizes = "16,64", .subset_sizes = &.{.{ .sizes = "64,32", .chars = "0123456789 -?" }} },
    } });
    const full_atlas = addBakeAtlasStep(b, baker, .{ .output_name = "kiln_full_atlas.bin", .width = 512, .fonts = &.{
        .{ .path = regular_font, .sizes = "36" },
        .{ .path = mono_font, .sizes = "16,64,32" },
    } });
    const hidpi_atlas = addBakeAtlasStep(b, baker, .{ .output_name = "kiln_hidpi_atlas.bin", .width = 1024, .fonts = &.{
        .{ .path = regular_font, .sizes = "14,16", .scales = "1,2" },
    } });
    const mono16_atlas = addBakeAtlasStep(b, baker, .{ .output_name = "kiln_mono16_atlas.bin", .width = 512, .fonts = &.{
        .{ .path = mono_font, .sizes = "16" },
    } });
    const extra_atlas = addBakeAtlasStep(b, baker, .{ .output_name = "kiln_extra_atlas.bin", .width = 512, .fonts = &.{
        .{ .path = mono_font, .sizes = "16", .scales = "1,2", .extra_codepoints = "→✓⌘−Aé→…" },
        .{ .path = regular_font, .sizes = "16", .extra_codepoints = "⌘\u{1F35E}" },
    } });
    const atlas_test_files = b.addWriteFiles();
    const atlas_cpu_options = atlas_test_files.add("atlas_cpu_options.zig", "pub const gpu = false;");
    const atlas_gpu_options = atlas_test_files.add("atlas_gpu_options.zig", "pub const gpu = true;");
    const cross_svg = atlas_test_files.add("cross.svg", "<svg viewBox=\"0 0 24 24\"><path d=\"m6 6 12 12M18 6 6 18\"/></svg>");
    const kla2_atlas = addBakeAtlasStep(b, baker, .{
        .output_name = "kiln_kla2_atlas.bin",
        .width = 1024,
        .fonts = &.{
            .{
                .path = regular_font,
                .sizes = "16",
                .sdf_sizes = "384",
                .subset_sizes = &.{.{ .sizes = "384", .chars = "Ag ?" }},
                .extra_codepoints = "⌘",
            },
        },
        .icons = &.{
            .{ .name = "check", .path_d = "M3 12l5 5L21 4l-2-2L8 13l-3-3z", .viewbox_w = 24, .viewbox_h = 24 },
            .{ .name = "arrow", .path_d = "M3 10H15V5l7 7-7 7v-5H3z", .viewbox_w = 24, .viewbox_h = 24 },
            .{ .name = "play", .path_d = "M6 3 21 12 6 21Z", .viewbox_w = 24, .viewbox_h = 24 },
            .{ .name = "ring", .path_d = "M12 3a9 9 0 1 1 0 18A9 9 0 1 1 12 3z", .viewbox_w = 24, .viewbox_h = 24, .stroke_width = 2 },
            .{ .name = "cross", .file = cross_svg, .viewbox_w = 24, .viewbox_h = 24, .stroke_width = 2 },
            .{ .name = "evenodd", .path_d = "M2 2H22V22H2z M9 9H15V15H9z", .viewbox_w = 24, .viewbox_h = 24, .fill_rule = .evenodd },
            .{ .name = "nonzero", .path_d = "M2 2H22V22H2z M9 9H15V15H9z", .viewbox_w = 24, .viewbox_h = 24, .spread_px = 8 },
            .{ .name = "curves", .path_d = "M2 12C2 2 7 2 12 5s10-3 10 7Q22 22 12 19t-10-7z", .viewbox_w = 24, .viewbox_h = 24 },
        },
    });
    addHostTest(b, test_step, "kiln-atlas-tests", "src/text/atlas_tests.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
    }, &.{
        .{ "demo_atlas", demo_atlas },     .{ "mono16_atlas", mono16_atlas },
        .{ "subset_atlas", subset_atlas }, .{ "full_atlas", full_atlas },
        .{ "hidpi_atlas", hidpi_atlas },   .{ "extra_atlas", extra_atlas },
        .{ "kla2_atlas", kla2_atlas },     .{ "atlas_test_options", atlas_cpu_options },
    });
    addHostTest(b, test_step, "kiln-property-tests", "test/property_tests.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
        .{ .name = "kiln-behaviors", .module = kiln_behaviors_mod },
    }, &.{.{ "compat_atlas", b.path("src/compat/atlas_v1.1.0.kla1") }});
    addHostTest(b, test_step, "kiln-compat-tests", "src/compat/tests.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
    }, &.{});
    const agent_host_imports = [_]std.Build.Module.Import{
        .{ .name = "kiln", .module = atlas_kiln_mod },
        .{ .name = "kiln-core", .module = kiln_core_mod },
        .{ .name = "build_options", .module = agent_build_options },
    };
    addHostTest(b, test_step, "kiln-agent-tests", "src/agent.zig", optimize, true, &agent_host_imports, &.{});

    const agent_host_mod = if (target.query.isNative()) agent_mod else b.createModule(.{
        .root_source_file = b.path("src/agent.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &agent_host_imports,
    });
    const pipe_child = b.addExecutable(.{
        .name = "mcp-stdio-child",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/mcp_stdio_child.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "kiln", .module = atlas_kiln_mod },
                .{ .name = "kiln-agent", .module = agent_host_mod },
            },
        }),
    });
    pipe_child.root_module.linkSystemLibrary("m", .{});
    const pipe_options = b.addOptions();
    pipe_options.addOptionPath("child_path", pipe_child.getEmittedBin());
    addHostTest(b, test_step, "kiln-mcp-stdio-tests", "test/mcp_stdio_pipe_test.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
        .{ .name = "kiln-agent", .module = agent_host_mod },
        .{ .name = "build_options", .module = agent_build_options },
        .{ .name = "pipe_options", .module = pipe_options.createModule() },
    }, &.{});
    addHostTest(b, test_step, "kiln-example-minimal-ui", "examples/minimal_ui.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
    }, &.{});
    addHostTest(b, test_step, "kiln-example-controls-inspector", "examples/controls_inspector.zig", optimize, true, &.{
        .{ .name = "kiln", .module = atlas_kiln_mod },
        .{ .name = "kiln-behaviors", .module = kiln_behaviors_mod },
    }, &.{.{ "demo_atlas", demo_atlas }});

    // Tests never analyze `main()`, so `zig build examples` runs both starters as real executables.
    const examples_step = b.step("examples", "Build and run the minimal_ui and controls_inspector starters");
    addStarter(b, examples_step, "minimal_ui", atlas_kiln_mod, kiln_behaviors_mod, demo_atlas, optimize);
    addStarter(b, examples_step, "controls_inspector", atlas_kiln_mod, kiln_behaviors_mod, demo_atlas, optimize);

    // Compile-only object check (`-fno-emit-bin`, never linked against `-lSDL3`)
    // that forces Zig Sema across every `sdl` binding signature and every concrete
    // public `DesktopWindow` method body (catching lazy-compiled Zig API drift
    // such as removed `Allocator` methods on hosts where SDL3 is not installed).
    const sdl3_sema_wf = b.addWriteFiles();
    const sdl3_sema_src = sdl3_sema_wf.add("sdl3_sema_check.zig",
        \\const std = @import("std");
        \\const sdl3 = @import("kiln").host.sdl3;
        \\
        \\export fn kiln_sdl3_sema_check() usize {
        \\    comptime {
        \\        for (std.meta.declarations(sdl3.sdl)) |decl_name| _ = @TypeOf(@field(sdl3.sdl, decl_name));
        \\    }
        \\    var acc: usize = 0;
        \\    inline for (comptime std.meta.declarations(sdl3.DesktopWindow)) |decl_name| {
        \\        const decl = @field(sdl3.DesktopWindow, decl_name);
        \\        if (@typeInfo(@TypeOf(decl)) == .@"fn") acc +%= @intFromPtr(&decl);
        \\    }
        \\    return acc;
        \\}
        \\
    );
    const sdl3_sema_obj = b.addObject(.{
        .name = "kiln-sdl3-sema-check",
        .root_module = b.createModule(.{
            .root_source_file = sdl3_sema_src,
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "kiln", .module = atlas_kiln_mod }},
        }),
    });
    test_step.dependOn(&sdl3_sema_obj.step);

    const linter = b.addExecutable(.{
        .name = "kiln-lint",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/lint.zig"),
            .target = b.graph.host,
            .optimize = .fast,
        }),
    });
    const run_lint = b.addRunArtifact(linter);
    run_lint.addPassthruArgs();
    const lint_step = b.step("lint", "Run Kiln AST static analyzer on src/ (pass -- --stats to print summary)");
    lint_step.dependOn(&run_lint.step);

    const trace_inspect = b.addExecutable(.{
        .name = "kiln-trace-inspect",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/trace_inspect.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "kiln", .module = atlas_kiln_mod }},
        }),
    });
    const install_trace_inspect = b.addInstallArtifact(trace_inspect, .{});
    b.step("trace-inspect", "Build and install kiln-trace-inspect CLI for KTR1 interaction traces").dependOn(&install_trace_inspect.step);
    test_step.dependOn(&trace_inspect.step);

    // -------------------------------------------------------------------------
    // 4. `kiln-headless-verify` — Pure headless EGL/CGL verification binary (zero SDL3 dep)
    // -------------------------------------------------------------------------
    const headless_verify = addDemoExecutable(b, "kiln-headless-verify", kiln_mod, demo_atlas, target, optimize, false);
    b.installArtifact(headless_verify);

    const run_verify = b.addRunArtifact(headless_verify);
    run_verify.addArg("--verify-headless");

    const headless_gpu_tests = b.addTest(.{
        .name = "kiln-headless-gpu-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/headless/gpu_tests.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "kiln", .module = kiln_mod },
                .{ .name = "kiln-agent", .module = agent_mod },
            },
        }),
    });
    headless_gpu_tests.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    linkHeadless(headless_gpu_tests, target);
    const run_headless_gpu_tests = b.addRunArtifact(headless_gpu_tests);

    const atlas_gpu_tests = b.addTest(.{
        .name = "kiln-atlas-gpu-tests",
        .filters = &.{"KLA2 GPU"},
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/text/atlas_tests.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kiln", .module = kiln_mod }},
        }),
    });
    atlas_gpu_tests.root_module.addAnonymousImport("kla2_atlas", .{ .root_source_file = kla2_atlas });
    atlas_gpu_tests.root_module.addAnonymousImport("atlas_test_options", .{ .root_source_file = atlas_gpu_options });
    linkHeadless(atlas_gpu_tests, target);

    const verify_step = b.step("test-headless", "Run headless EGL/CGL GPU checks (kiln-headless-verify, GL caps and hybrid atlas tests)");
    verify_step.dependOn(&run_verify.step);
    verify_step.dependOn(&run_headless_gpu_tests.step);
    verify_step.dependOn(&b.addRunArtifact(atlas_gpu_tests).step);

    // -------------------------------------------------------------------------
    // 5. `kiln-demo` — Interactive SDL3 + Headless Multi-Pass RGBA16F Viewport Demo
    // -------------------------------------------------------------------------
    const demo = addDemoExecutable(b, "kiln-demo", kiln_mod, demo_atlas, target, optimize, true);

    const install_demo = b.addInstallArtifact(demo, .{});
    const build_demo_step = b.step("build-demo", "Build interactive SDL3 kiln-demo binary");
    build_demo_step.dependOn(&install_demo.step);

    const run_demo = b.addRunArtifact(demo);
    run_demo.step.dependOn(&install_demo.step);
    run_demo.addPassthruArgs();
    const demo_step = b.step("demo", "Run kiln-demo (interactive SDL3, --verify-headless, or --ndjson)");
    demo_step.dependOn(&run_demo.step);

    const live_demo = b.addExecutable(.{
        .name = "kiln-live-demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/live_mcp_demo.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "kiln", .module = kiln_mod },
                .{ .name = "kiln-agent", .module = agent_mod },
            },
        }),
    });
    live_demo.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    linkDesktop(live_demo, target);
    const install_live_demo = b.addInstallArtifact(live_demo, .{});
    b.step("build-live-demo", "Build interactive SDL3 + kiln-agent live MCP starter").dependOn(&install_live_demo.step);
    const run_live_demo = b.addRunArtifact(live_demo);
    run_live_demo.step.dependOn(&install_live_demo.step);
    run_live_demo.addPassthruArgs();
    b.step("live-demo", "Run kiln-live-demo (interactive SDL3 window, or `-- --mcp` to attach over stdio)").dependOn(&run_live_demo.step);

    // -------------------------------------------------------------------------
    // 6. `zig build bench` — ReleaseFast Benchmark & Correctness Harness
    // -------------------------------------------------------------------------
    const kiln_bench_mod = if (optimize == .fast)
        kiln_mod
    else
        createKilnModule(b, null, kiln_core_mod, target, .fast, requested_android_api, true);

    const bench_exe = b.addExecutable(.{
        .name = "kiln-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/bench.zig"),
            .target = target,
            .optimize = .fast,
            .imports = &.{.{ .name = "kiln", .module = kiln_bench_mod }},
        }),
    });
    bench_exe.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    linkHeadless(bench_exe, target);

    const run_bench = b.addRunArtifact(bench_exe);
    run_bench.addPassthruArgs();
    const bench_step = b.step("bench", "Run ReleaseFast benchmark & correctness suite");
    bench_step.dependOn(&run_bench.step);
    const bench_bin_step = b.step("bench-bin", "Install kiln-bench without running it (built once by strobe.json)");
    bench_bin_step.dependOn(&b.addInstallArtifact(bench_exe, .{}).step);

    // 7. `zig build smoke-core` & `smoke-behaviors` — wasm32-freestanding, no libc, no imports.
    const smoke_optimize: std.lang.Optimize = if (optimize == .debug) .small else optimize;
    addWasmSmokeStep(b, "smoke-core", "Build kiln-core for wasm32-freestanding (mvp + simd128, link_libc=false)", "tools/core_wasm_smoke.zig", "kiln-core", kiln_core_mod, "kiln_core_smoke", target, smoke_optimize);
    addWasmSmokeStep(b, "smoke-behaviors", "Build kiln-behaviors for wasm32-freestanding (mvp + simd128, link_libc=false)", "tools/behaviors_wasm_smoke.zig", "kiln-behaviors", kiln_behaviors_mod, "kiln_behaviors_smoke", target, smoke_optimize);

    // -------------------------------------------------------------------------
    // 8. `zig build smoke-android` — PIC static lib for NDK `-shared -Wl,-z,defs` linking.
    //    Bionic headers come from `-Dandroid_ndk=<ndk root>` (generated libc file) or a
    //    caller-supplied `--libc <file>`.
    //
    //    Zig caveat: Zig-side `threadlocal`s (std's Debug-mode `Mutex` owner id,
    //    default panic/log handlers, `kiln.pool`) are emitted as native local-exec ELF TLS
    //    on Android (no emutls; Zig forces PIE there), which cannot link into `-shared`
    //    and which bionic < API 29 cannot load. The probe installs TLS-free panic/log
    //    handlers, and `-Doptimize=debug` (the default) maps to `.safe` here so the
    //    std mutex uses its TLS-free release implementation while keeping safety checks.
    // -------------------------------------------------------------------------
    const smoke_android_step = b.step("smoke-android", "Build the Android NDK smoke static library (requires an Android -Dtarget; debug builds as safe)");
    if (!target.result.abi.isAndroid()) {
        smoke_android_step.dependOn(&b.addFail("smoke-android requires an Android -Dtarget (e.g. aarch64-linux-android.28 or arm-linux-androideabi.28 -Dcpu=baseline+v7a)").step);
    } else {
        const android_smoke_opt: std.lang.Optimize = if (optimize == .debug) .safe else optimize;
        const android_kiln_mod = if (android_smoke_opt == optimize)
            kiln_mod
        else
            createKilnModule(b, null, kiln_core_mod, target, android_smoke_opt, requested_android_api, true);
        const android_smoke = b.addLibrary(.{
            .linkage = .static,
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
        var ndk_ok = true;
        if (android_ndk) |ndk| {
            if (androidLibcFile(b, ndk, target, effectiveAndroidApi(target, requested_android_api))) |libc_file| {
                android_smoke.setLibCFile(libc_file);
            } else |err| {
                ndk_ok = false;
                smoke_android_step.dependOn(&b.addFail(b.fmt("-Dandroid_ndk={s}: {s} (expected <ndk>/toolchains/llvm/prebuilt/<host>/sysroot)", .{ ndk, @errorName(err) })).step);
            }
        }
        if (ndk_ok) smoke_android_step.dependOn(&b.addInstallArtifact(android_smoke, .{}).step);
    }
}

fn addDemoExecutable(
    b: *std.Build,
    name: []const u8,
    kiln_mod: *std.Build.Module,
    demo_atlas: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    enable_sdl3: bool,
) *std.Build.Step.Compile {
    const opts = b.addOptions();
    opts.addOption(bool, "enable_sdl3", enable_sdl3);
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/demo_viewport.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kiln", .module = kiln_mod }},
        }),
    });
    exe.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    exe.root_module.addOptions("build_options", opts);
    if (enable_sdl3) linkDesktop(exe, target) else linkHeadless(exe, target);
    return exe;
}

fn createKilnModule(
    b: *std.Build,
    public_name: ?[]const u8,
    core_mod: *std.Build.Module,
    mod_target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    requested_android_api: ?u32,
    with_clay: bool,
) *std.Build.Module {
    const opts: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/root.zig"),
        .target = mod_target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "kiln-core", .module = core_mod }},
    };
    const mod = if (public_name) |name| b.addModule(name, opts) else b.createModule(opts);
    mod.addIncludePath(b.path("deps"));
    if (with_clay) {
        const clay_opt_flag: []const u8 = if (optimize == .fast) "-O3" else "-O2";
        addClayCSource(b, mod, mod_target, clay_opt_flag, requested_android_api);
    }
    return mod;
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
/// all agree (Zig's own Android default is API 14). Non-Android targets pass through.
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
    // Mandatory Kiln guardrail: -DCLAY_DISABLE_SIMD avoids ARM64 NEON hash collisions.
    // C11 enables `_Thread_local` Clay__currentContext for cross-thread LayoutContext safety.
    var flags: [8][]const u8 = undefined;
    flags[0..4].* = .{ "-std=c11", opt_flag, "-fno-sanitize=undefined", "-DCLAY_DISABLE_SIMD" };
    var n: usize = 4;
    if (mod_target.result.abi.isAndroid()) {
        const api = effectiveAndroidApi(mod_target, android_api);
        // Bionic only supports ELF TLS from API 29; emutls keeps `_Thread_local` portable.
        // -U first so -D never trips -Wmacro-redefined under -Werror.
        flags[4..7].* = .{ "-femulated-tls", "-U__ANDROID_API__", b.fmt("-D__ANDROID_API__={d}", .{api}) };
        n = 7;
        // armeabi-v7a: soft-float calling convention but hardware VFP instructions, instead of
        // Zig's `androideabi` soft-float default that turns Clay layout math into __aeabi_f* calls.
        switch (mod_target.result.cpu.arch) {
            .arm, .thumb => {
                flags[n] = "-mfloat-abi=softfp";
                n += 1;
            },
            else => {},
        }
    }
    mod.addCSourceFiles(.{ .files = &.{"deps/clay_impl.c"}, .flags = flags[0..n] });
}

fn addHostTest(
    b: *std.Build,
    test_step: *std.Build.Step,
    name: []const u8,
    root_path: []const u8,
    optimize: std.lang.Optimize,
    link_libc: bool,
    imports: []const std.Build.Module.Import,
    anon_imports: []const struct { []const u8, std.Build.LazyPath },
) void {
    const t = b.addTest(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(root_path),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = if (link_libc) true else null,
            .imports = imports,
        }),
    });
    for (anon_imports) |imp| t.root_module.addAnonymousImport(imp[0], .{ .root_source_file = imp[1] });
    if (link_libc) t.root_module.linkSystemLibrary("m", .{});
    test_step.dependOn(&b.addRunArtifact(t).step);
}

fn addStarter(
    b: *std.Build,
    step: *std.Build.Step,
    name: []const u8,
    kiln_mod: *std.Build.Module,
    behaviors_mod: *std.Build.Module,
    demo_atlas: std.Build.LazyPath,
    optimize: std.lang.Optimize,
) void {
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(b.fmt("examples/{s}.zig", .{name})),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "kiln", .module = kiln_mod },
                .{ .name = "kiln-behaviors", .module = behaviors_mod },
            },
        }),
    });
    exe.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = demo_atlas });
    // Pure-CPU `CpuDriver` starters link libc only (no EGL/GL libraries required).
    step.dependOn(&b.addRunArtifact(exe).step);
}

fn addWasmSmokeStep(
    b: *std.Build,
    step_name: []const u8,
    desc: []const u8,
    root_path: []const u8,
    import_name: []const u8,
    mod: *std.Build.Module,
    base_name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) void {
    const step = b.step(step_name, desc);
    if (target.result.cpu.arch.isWasm()) {
        addWasmSmoke(b, step, root_path, import_name, mod, target, optimize, base_name);
        return;
    }
    inline for (.{ .{ "mvp", "_mvp" }, .{ "generic+simd128", "_simd128" } }) |v| {
        const query = std.Target.Query.parse(.{ .arch_os_abi = "wasm32-freestanding", .cpu_features = v[0] }) catch
            @panic("invalid built-in wasm smoke target");
        addWasmSmoke(b, step, root_path, import_name, mod, b.resolveTargetQuery(query), optimize, b.fmt("{s}{s}", .{ base_name, v[1] }));
    }
}

fn addWasmSmoke(
    b: *std.Build,
    step: *std.Build.Step,
    root_path: []const u8,
    import_name: []const u8,
    mod: *std.Build.Module,
    wasm_target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    name: []const u8,
) void {
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(root_path),
            .target = wasm_target,
            .optimize = optimize,
            .link_libc = false,
            .imports = &.{.{ .name = import_name, .module = mod }},
        }),
    });
    exe.entry = .disabled;
    // Export only `probe` (+ memory); `rdynamic` would also leak safe mode's ubsan runtime.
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
    if (ndk.len == 0) return error.NdkSysrootNotFound;
    const ndk_abs = std.Io.Dir.cwd().realPathFileAlloc(b.graph.io, ndk, b.allocator) catch return error.NdkSysrootNotFound;
    const sysroot = b.pathJoin(&.{ ndk_abs, "toolchains", "llvm", "prebuilt", host_tag, "sysroot" });
    const crt_dir = b.pathJoin(&.{ sysroot, "usr", "lib", triple, b.fmt("{d}", .{api}) });
    if (!dirExists(b.graph.io, sysroot)) return error.NdkSysrootNotFound;
    if (!dirExists(b.graph.io, crt_dir)) return error.NdkApiLevelNotFound;
    const contents = b.fmt(
        \\include_dir={s}
        \\sys_include_dir={s}
        \\crt_dir={s}
        \\msvc_lib_dir=
        \\kernel32_lib_dir=
        \\cc_dir={s}
        \\darwin_sdk_dir=
        \\
    , .{ b.pathJoin(&.{ sysroot, "usr", "include" }), b.pathJoin(&.{ sysroot, "usr", "include", triple }), crt_dir, crt_dir });
    const wf = b.addWriteFiles();
    return wf.add(b.fmt("android-{s}{d}.libc.txt", .{ triple, api }), contents);
}

fn dirExists(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

pub fn linkHeadless(step: *std.Build.Step.Compile, target: std.Build.ResolvedTarget) void {
    const m = step.root_module;
    m.link_libc = true;
    if (target.result.os.tag == .macos) {
        m.linkFramework("OpenGL", .{});
    } else {
        m.linkSystemLibrary("EGL", .{});
        m.linkSystemLibrary("GLESv2", .{});
        m.linkSystemLibrary("m", .{});
    }
}

pub fn linkDesktop(step: *std.Build.Step.Compile, target: std.Build.ResolvedTarget) void {
    linkHeadless(step, target);
    const m = step.root_module;
    const graph = step.step.owner.graph;
    if (target.result.os.tag == .macos and graph.host.result.os.tag == .macos) {
        inline for (.{ "/opt/homebrew", "/usr/local" }) |prefix| {
            if (dirExists(graph.io, prefix ++ "/include")) m.addSystemIncludePath(graph.cwdRelativePath(prefix ++ "/include"));
            if (dirExists(graph.io, prefix ++ "/lib")) m.addLibraryPath(graph.cwdRelativePath(prefix ++ "/lib"));
        }
    }
    m.linkSystemLibrary("SDL3", .{});
}
