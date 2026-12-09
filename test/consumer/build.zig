//! External consumer of the packaged Kiln tarball. Run through `check.sh`, which fetches the
//! package into a throwaway copy of this project so nothing resolves from the checkout.
const std = @import("std");
const kiln_build = @import("kiln");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const check = b.step("check", "Build and run everything Kiln exports to consumers");

    const kiln_dep = b.dependency("kiln", .{ .target = target, .optimize = optimize });

    const atlas = kiln_build.addBakeAtlasStep(b, kiln_dep.artifact("kiln-bake-atlas"), .{
        .output_name = "consumer_atlas.bin",
        .width = 512,
        .fonts = &.{
            .{ .path = kiln_dep.path("assets/fonts/PlusJakartaSans-Regular.ttf"), .sizes = "16" },
            .{
                .path = kiln_dep.path("assets/fonts/JetBrainsMono-Medium.ttf"),
                .sizes = "14",
                .subset_sizes = &.{.{ .sizes = "32", .chars = "0123456789" }},
            },
        },
    });

    // This project's own app exercises `linkHeadless`; the packaged `CpuDriver` starters
    // link libc only (proving pure-CPU executables need zero EGL/GL libraries).
    const roots = [_]struct { []const u8, std.Build.LazyPath, bool }{
        .{ "consumer", b.path("main.zig"), true },
        .{ "minimal_ui", kiln_dep.path("examples/minimal_ui.zig"), false },
        .{ "controls_inspector", kiln_dep.path("examples/controls_inspector.zig"), false },
    };
    for (roots) |root| {
        const exe = b.addExecutable(.{
            .name = root[0],
            .root_module = b.createModule(.{
                .root_source_file = root[1],
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            }),
        });
        inline for (.{ "kiln", "kiln-core", "kiln-behaviors", "kiln-agent" }) |name| {
            exe.root_module.addImport(name, kiln_dep.module(name));
        }
        exe.root_module.addAnonymousImport("demo_atlas", .{ .root_source_file = atlas });
        if (root[2]) kiln_build.linkHeadless(exe, target);
        check.dependOn(&b.addRunArtifact(exe).step);
    }

    const wasm = b.addExecutable(.{
        .name = "consumer_wasm",
        .root_module = b.createModule(.{
            .root_source_file = b.path("wasm.zig"),
            .target = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = .freestanding }),
            .optimize = .small,
            .link_libc = false,
            .imports = &.{
                .{ .name = "kiln-core", .module = kiln_dep.module("kiln-core") },
                .{ .name = "kiln-behaviors", .module = kiln_dep.module("kiln-behaviors") },
            },
        }),
    });
    wasm.entry = .disabled;
    wasm.root_module.export_symbol_names = &.{"probe"};
    // Installing forces codegen and linking; a bare step dependency is only analyzed.
    check.dependOn(&b.addInstallArtifact(wasm, .{}).step);
}
