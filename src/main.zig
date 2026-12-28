const std = @import("std");
const zmnet = @import("zmnet");

const positive_directory_path = "/home/wannes/Documents/zmnet/data/small/ransomware";
const negative_directory_path = "/home/wannes/Documents/zmnet/data/small/benignware";

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    const io = init.io;

    var parameter = try zmnet.Parameters.init(allocator, init.minimal.args);
    defer parameter.deinit(allocator);

    var config = try zmnet.Config.initFromParameters(allocator, io, &parameter);
    defer config.deinit(allocator, io);

    //     var path_dataset = zmnet.Dataset.init();
    //     defer for (path_dataset.entries.items) |entry| allocator.free(entry.value);
    //     defer path_dataset.deinit(allocator);
    //
    //     var positives_count: usize = 0;
    //     var negatives_count: usize = 0;
    //
    //     {
    //         var directory = try std.Io.Dir.cwd().openDir(io, positive_directory_path, .{ .iterate = true });
    //         defer directory.close(io);
    //
    //         var walker = try directory.walk(allocator);
    //         defer walker.deinit();
    //
    //         while (try walker.next(io)) |entry| {
    //             if (entry.kind != .file) continue;
    //             const path = try allocator.dupe(u8, entry.path);
    //             errdefer allocator.free(path);
    //             try path_dataset.append(allocator, path, .positive);
    //             positives_count += 1;
    //         }
    //     }
    //
    //     {
    //         var directory = try std.Io.Dir.cwd().openDir(io, negative_directory_path, .{ .iterate = true });
    //         defer directory.close(io);
    //
    //         var walker = try directory.walk(allocator);
    //         defer walker.deinit();
    //
    //         while (try walker.next(io)) |entry| {
    //             if (entry.kind != .file) continue;
    //             const path = try allocator.dupe(u8, entry.path);
    //             errdefer allocator.free(path);
    //             try path_dataset.append(allocator, path, .negative);
    //             negatives_count += 1;
    //         }
    //     }
    //
    //     var prng = std.Random.DefaultPrng.init(0);
    //     const random = prng.random();
    //
    //     const datasets = try path_dataset.split(allocator, random, 80);
    //
    //     var model = try zmnet.Scorer.init(allocator, positives_count, negatives_count);
    //     defer model.deinit(allocator);
    //
    //     var count: usize = 0;
    //
    //     var positive_directory = try std.Io.Dir.cwd().openDir(io, positive_directory_path, .{ .iterate = true });
    //     defer positive_directory.close(io);
    //
    //     var negative_directory = try std.Io.Dir.cwd().openDir(io, negative_directory_path, .{ .iterate = true });
    //     defer negative_directory.close(io);
    //
    //     {
    //         const paths = datasets[0];
    //
    //         for (paths.entries.items) |entry| {
    //             std.debug.print("Reading {d}\r", .{count});
    //             const directory = switch (entry.label) {
    //                 .positive => positive_directory,
    //                 .negative => negative_directory,
    //             };
    //             const path = entry.value;
    //             const label = entry.label;
    //             var read_file_task = io.async(std.Io.Dir.readFileAlloc, .{ directory, io, path, allocator, .unlimited });
    //             defer _ = read_file_task.cancel(io) catch {};
    //             const slice = try read_file_task.await(io);
    //             defer allocator.free(slice);
    //             std.debug.print("Embedding {d}\r", .{count});
    //             var embedding = try zmnet.Embedding.initFromSlice(allocator, slice);
    //             defer embedding.deinit(allocator);
    //             std.debug.print("Learning {d}\r", .{count});
    //             switch (label) {
    //                 .positive => try model.learnPositive(allocator, embedding),
    //                 .negative => try model.learnNegative(allocator, embedding),
    //             }
    //             count += 1;
    //         }
    //     }
}
