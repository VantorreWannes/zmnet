const std = @import("std");
const zmnet = @import("zmnet");

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    const io = init.io;

    var parameter = try zmnet.Parameters.init(allocator, init.minimal.args);
    defer parameter.deinit(allocator);

    var config = try zmnet.Config.initFromParameters(allocator, io, &parameter);
    defer config.deinit(allocator, io);

    switch (config) {
        .training => |cfg| {
            const positive_paths = try collectFilePaths(allocator, io, cfg.positive);
            defer allocator.free(positive_paths);
            defer for (positive_paths) |path| allocator.free(path);

            const negative_paths = try collectFilePaths(allocator, io, cfg.negative);
            defer allocator.free(negative_paths);
            defer for (negative_paths) |path| allocator.free(path);

            var path_dataset = zmnet.Dataset.init();
            defer path_dataset.deinit(allocator);

            for (positive_paths) |path| try path_dataset.append(allocator, path, .positive);
            for (negative_paths) |path| try path_dataset.append(allocator, path, .negative);

            var prng = std.Random.DefaultPrng.init(0);
            const random = prng.random();

            const datasets = try path_dataset.split(allocator, random, 80);
            var training_dataset = datasets[0];
            var testing_dataset = datasets[1];

            var scorer = if (cfg.import) |file|
                try importScorer(allocator, io, file)
            else
                try zmnet.Scorer.init(allocator, positive_paths.len, negative_paths.len);
            defer scorer.deinit(allocator);

            for (0..zmnet.epochs) |epoch| {
                std.debug.print("Epoch: {d}\n", .{epoch + 1});
                training_dataset.shuffle(random);
                testing_dataset.shuffle(random);
                try learnEpoch(allocator, io, cfg, &scorer, &training_dataset);
                const matrix = try testEpoch(allocator, io, cfg, &scorer, &testing_dataset);
                std.debug.print("\n", .{});
                std.debug.print("True Positives: {d}\n", .{matrix.true_positive});
                std.debug.print("False Positives: {d}\n", .{matrix.false_positive});
                std.debug.print("True Negatives: {d}\n", .{matrix.true_negative});
                std.debug.print("False Negatives: {d}\n", .{matrix.false_negative});
                std.debug.print("\n", .{});
            }
            if (cfg.@"export") |file| try exportScorer(io, file, &scorer);
        },
        .finding => {},
    }
}

fn collectFilePaths(allocator: std.mem.Allocator, io: std.Io, directory: std.Io.Dir) ![][]u8 {
    var collection: std.ArrayList([]u8) = .empty;
    defer collection.deinit(allocator);
    errdefer for (collection.items) |path| allocator.free(path);

    var walker = try directory.walk(allocator);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const path = try allocator.dupe(u8, entry.path);
        errdefer allocator.free(path);
        try collection.append(allocator, path);
    }

    return try collection.toOwnedSlice(allocator);
}

fn embedFile(allocator: std.mem.Allocator, io: std.Io, directory: std.Io.Dir, path: []const u8) !zmnet.Embedding {
    const slice = try directory.readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(slice);
    return try zmnet.Embedding.initFromSlice(allocator, slice);
}

fn learnEmbedding(allocator: std.mem.Allocator, scorer: *zmnet.Scorer, embedding: *const zmnet.Embedding, label: zmnet.Label) !void {
    switch (label) {
        .positive => try scorer.learnPositive(allocator, embedding),
        .negative => try scorer.learnNegative(allocator, embedding),
    }
}

fn learnEpoch(allocator: std.mem.Allocator, io: std.Io, cfg: zmnet.TrainingConfig, scorer: *zmnet.Scorer, dataset: *const zmnet.Dataset) !void {
    var total: usize = 0;
    for (dataset.items()) |entry| {
        total += 1;
        const directory = switch (entry.label) {
            .positive => cfg.positive,
            .negative => cfg.negative,
        };
        var embedding = try embedFile(allocator, io, directory, entry.value);
        defer embedding.deinit(allocator);
        try learnEmbedding(allocator, scorer, &embedding, entry.label);
        if (total % 10 == 0) std.debug.print("Trained files: {d}\r", .{total});
    }
    std.debug.print("Trained files: {d}\n", .{total});
}

pub const ConfusionMatrix = struct {
    true_negative: usize,
    false_positive: usize,
    false_negative: usize,
    true_positive: usize,

    pub fn init() ConfusionMatrix {
        return .{
            .true_negative = 0,
            .false_positive = 0,
            .false_negative = 0,
            .true_positive = 0,
        };
    }

    pub fn total(self: *const ConfusionMatrix) usize {
        return self.false_negative + self.false_positive + self.true_negative + self.true_positive;
    }

    pub fn record(self: *ConfusionMatrix, actual: zmnet.Label, predicted: zmnet.Label) void {
        switch (actual) {
            .negative => switch (predicted) {
                .negative => self.true_negative += 1,
                .positive => self.false_positive += 1,
            },
            .positive => switch (predicted) {
                .positive => self.true_positive += 1,
                .negative => self.false_negative += 1,
            },
        }
    }
};

pub fn testEpoch(allocator: std.mem.Allocator, io: std.Io, cfg: zmnet.TrainingConfig, scorer: *zmnet.Scorer, dataset: *const zmnet.Dataset) !ConfusionMatrix {
    var matrix = ConfusionMatrix.init();
    for (dataset.items()) |entry| {
        const directory = switch (entry.label) {
            .positive => cfg.positive,
            .negative => cfg.negative,
        };
        var embedding = try embedFile(allocator, io, directory, entry.value);
        defer embedding.deinit(allocator);
        const score = scorer.score(&embedding);
        const predicted_label = if (score > 0.0) zmnet.Label.positive else zmnet.Label.negative;
        matrix.record(entry.label, predicted_label);
        if (matrix.total() % 10 == 0) std.debug.print("Tested files: {d}\r", .{matrix.total()});
    }
    std.debug.print("\n", .{});
    return matrix;
}

fn exportScorer(io: std.Io, file: std.Io.File, scorer: *const zmnet.Scorer) !void {
    const header = [3]f32{ scorer.bias, scorer.negative_weight, scorer.positive_weight };
    var meta: [16]u8 = undefined;
    std.mem.writeInt(u64, meta[0..8], scorer.weights.count, .little);
    std.mem.writeInt(u64, meta[8..16], scorer.weights.keys.len, .little);

    try file.writeStreamingAll(io, std.mem.asBytes(&header));
    try file.writeStreamingAll(io, &meta);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(scorer.weights.keys));
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(scorer.weights.data));
}

fn importScorer(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File) !zmnet.Scorer {
    var header: [3]f32 = undefined;
    const header_bytes = std.mem.asBytes(&header);
    var meta: [16]u8 = undefined;

    var offset: u64 = 0;
    if (try file.readPositionalAll(io, header_bytes, offset) != header_bytes.len) return error.InvalidFile;
    offset += header_bytes.len;
    if (try file.readPositionalAll(io, &meta, offset) != meta.len) return error.InvalidFile;
    offset += meta.len;

    const count: usize = @intCast(std.mem.readInt(u64, meta[0..8], .little));
    const len: usize = @intCast(std.mem.readInt(u64, meta[8..16], .little));
    if (count > len) return error.InvalidFile;

    const keys = try allocator.alloc(?zmnet.Word, len);
    errdefer allocator.free(keys);
    const data = try allocator.alloc(f32, len);
    errdefer allocator.free(data);

    const keys_bytes = std.mem.sliceAsBytes(keys);
    const data_bytes = std.mem.sliceAsBytes(data);
    if (try file.readPositionalAll(io, keys_bytes, offset) != keys_bytes.len) return error.InvalidFile;
    offset += keys_bytes.len;
    if (try file.readPositionalAll(io, data_bytes, offset) != data_bytes.len) return error.InvalidFile;

    return .{
        .weights = .{ .keys = keys, .data = data, .count = count },
        .bias = header[0],
        .negative_weight = header[1],
        .positive_weight = header[2],
    };
}
