const std = @import("std");

pub fn collectPaths(allocator: std.mem.Allocator, io: std.Io, root_path: []const u8) ![][]u8 {
    var paths: std.ArrayList([]u8) = .empty;
    errdefer {
        for (paths.items) |path| allocator.free(path);
        paths.deinit(allocator);
    }

    var directory = try std.Io.Dir.cwd().openDir(io, root_path, .{ .iterate = true });
    defer directory.close(io);

    var walker = try directory.walk(allocator);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const full_path = try std.Io.Dir.path.join(allocator, &.{ root_path, entry.path });
        errdefer allocator.free(full_path);
        try paths.append(allocator, full_path);
    }

    return paths.toOwnedSlice(allocator);
}

fn lessThan(_: void, left: []const u8, right: []const u8) bool {
    return std.mem.order(u8, left, right) == .lt;
}

pub fn sortPaths(paths: [][]u8) void {
    std.mem.sort([]u8, paths, {}, lessThan);
}

pub fn readAligned(allocator: std.mem.Allocator, io: std.Io, file_path: []const u8) ![]align(32) u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, file_path, allocator, .unlimited, .@"32", null);
}

test "sortPaths orders paths lexicographically" {
    const allocator = std.testing.allocator;
    const first = try allocator.dupe(u8, "z/file.bin");
    defer allocator.free(first);
    const second = try allocator.dupe(u8, "a/file.bin");
    defer allocator.free(second);

    var paths = [_][]u8{ first, second };
    sortPaths(&paths);

    try std.testing.expectEqualStrings("a/file.bin", paths[0]);
    try std.testing.expectEqualStrings("z/file.bin", paths[1]);
}

test "collectPaths gathers regular files recursively" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();

    try temporary.dir.createDirPath(io, "nested");
    try temporary.dir.writeFile(io, .{ .sub_path = "first.bin", .data = "a" });
    try temporary.dir.writeFile(io, .{ .sub_path = "nested/second.bin", .data = "b" });

    const root_path = try temporary.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root_path);

    const paths = try collectPaths(allocator, io, root_path);
    defer {
        for (paths) |path| allocator.free(path);
        allocator.free(paths);
    }

    try std.testing.expectEqual(@as(usize, 2), paths.len);
}

test "readAligned loads file bytes with 32-byte alignment" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();

    try temporary.dir.writeFile(io, .{ .sub_path = "sample.bin", .data = "hello" });

    const file_path = try temporary.dir.realPathFileAlloc(io, "sample.bin", allocator);
    defer allocator.free(file_path);

    const bytes = try readAligned(allocator, io, file_path);
    defer allocator.free(bytes);

    try std.testing.expectEqualStrings("hello", bytes);
}