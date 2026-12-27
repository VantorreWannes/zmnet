const std = @import("std");

pub fn build(b: *std.Build) void {
    const cpu_target = b.standardTargetOptions(.{});
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const optimize = b.standardOptimizeOption(.{});

    // Public library module
    const root_mod = b.addModule("zmnet", .{
        .root_source_file = b.path("src/root.zig"),
        .target = cpu_target,
        .optimize = optimize,
        .link_libc = true,
    });

    const wasm_root_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });

    // Entry modules
    const main_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = cpu_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zmnet", .module = root_mod }},
    });

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/bench.zig"),
        .target = cpu_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zmnet", .module = root_mod }},
    });

    const wasm_mod = b.createModule(.{
        .root_source_file = b.path("src/wasm.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zmnet", .module = wasm_root_mod }},
    });

    // Artifacts
    const root_lib = b.addLibrary(.{
        .name = "zmnet",
        .linkage = .static,
        .root_module = root_mod,
        .use_llvm = true,
    });

    const main_bin = b.addExecutable(.{
        .name = "zmnet",
        .root_module = main_mod,
        .use_llvm = true,
    });

    const bench_bin = b.addExecutable(.{
        .name = "benchmarks",
        .root_module = bench_mod,
        .use_llvm = true,
    });

    const wasm_bin = b.addExecutable(.{
        .name = "zmnet",
        .root_module = wasm_mod,
    });
    wasm_bin.entry = .disabled;
    wasm_bin.rdynamic = true;

    const root_tests = b.addTest(.{
        .name = "root_tests",
        .root_module = root_mod,
        .use_llvm = true,
    });

    const main_tests = b.addTest(.{
        .name = "main_tests",
        .root_module = main_mod,
        .use_llvm = true,
    });

    // Install
    b.installArtifact(root_lib);
    b.installArtifact(main_bin);

    const install_wasm = b.addInstallArtifact(wasm_bin, .{});
    b.getInstallStep().dependOn(&install_wasm.step);

    // Steps
    const run_cmd = b.addRunArtifact(main_bin);
    run_cmd.addPassthruArgs();
    run_cmd.step.dependOn(b.getInstallStep());
    b.step("run", "Run the app").dependOn(&run_cmd.step);

    const wasm_step = b.step("wasm", "Build WebAssembly module");
    wasm_step.dependOn(&install_wasm.step);

    const bench_cmd = b.addRunArtifact(bench_bin);
    b.step("bench", "Run benchmarks").dependOn(&bench_cmd.step);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&b.addRunArtifact(root_tests).step);
    test_step.dependOn(&b.addRunArtifact(main_tests).step);

    const docs_dir = b.addInstallDirectory(.{
        .source_dir = root_lib.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "docs",
    });
    b.step("docs", "Install docs into zig-out/docs").dependOn(&docs_dir.step);
}
