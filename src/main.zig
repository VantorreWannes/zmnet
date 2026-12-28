const std = @import("std");
const zmnet = @import("zmnet");

const max_queued = 16;

const LabeledEmbedding = struct {
    embedding: zmnet.Embedding,
    label: zmnet.Label,
};

const EmbedResult = anyerror!LabeledEmbedding;

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    const io = init.io;

    var parameter = try zmnet.Parameters.init(allocator, init.minimal.args);
    defer parameter.deinit(allocator);

    var config = try zmnet.Config.initFromParameters(allocator, io, &parameter);
    defer config.deinit(allocator, io);

    switch (config) {
        .training => |cfg| {
            try runTraining(allocator, io, cfg);
        },
        .finding => |cfg| {
            _ = cfg;
        },
    }
}

fn runTraining(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig) !void {
    const positive_paths = try collectFilePaths(allocator, io, config.positive);
    defer allocator.free(positive_paths);
    defer for (positive_paths) |path| allocator.free(path);

    const negative_paths = try collectFilePaths(allocator, io, config.negative);
    defer allocator.free(negative_paths);
    defer for (negative_paths) |path| allocator.free(path);

    var path_dataset = zmnet.Dataset.init();
    defer path_dataset.deinit(allocator);

    for (positive_paths) |path| try path_dataset.append(allocator, path, .positive);
    for (negative_paths) |path| try path_dataset.append(allocator, path, .negative);

    var prng = std.Random.DefaultPrng.init(0);
    const random = prng.random();
    path_dataset.shuffle(random);

    const datasets = try path_dataset.split(allocator, random, 80);
    var training_dataset = datasets[0];
    var testing_dataset = datasets[1];

    var scorer = if (config.import) |file|
        try importScorer(allocator, io, file)
    else
        try zmnet.Scorer.init(allocator, positive_paths.len, negative_paths.len);
    defer scorer.deinit(allocator);

    for (0..zmnet.epochs) |epoch| {
        std.debug.print("Epoch: {d}\n", .{epoch + 1});
        training_dataset.shuffle(random);
        testing_dataset.shuffle(random);
        try learnEpoch(allocator, io, config, &scorer, &training_dataset);
        const matrix = try testEpoch(allocator, io, config, &scorer, &testing_dataset);
        std.debug.print("\n", .{});
        std.debug.print("True Positives: {d}\n", .{matrix.true_positive});
        std.debug.print("False Positives: {d}\n", .{matrix.false_positive});
        std.debug.print("True Negatives: {d}\n", .{matrix.true_negative});
        std.debug.print("False Negatives: {d}\n", .{matrix.false_negative});
        std.debug.print("\n", .{});
    }
    if (config.@"export") |file| try exportScorer(io, file, &scorer);
}

fn learnEpoch(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig, scorer: *zmnet.Scorer, dataset: *const zmnet.Dataset) !void {
    var entry_backing: [max_queued]zmnet.Entry = undefined;
    var entry_queue: std.Io.Queue(zmnet.Entry) = .init(&entry_backing);

    var embedding_backing: [max_queued]EmbedResult = undefined;
    var embedding_queue: std.Io.Queue(EmbedResult) = .init(&embedding_backing);

    defer drainEmbeddingQueue(allocator, io, &embedding_queue);
    defer embedding_queue.close(io);
    defer entry_queue.close(io);

    var feeder = try io.concurrent(feedEntries, .{ io, dataset.items(), &entry_queue });
    defer feeder.cancel(io) catch {};

    var embedders = try io.concurrent(runEmbedders, .{ allocator, io, config, &entry_queue, &embedding_queue });
    defer embedders.cancel(io) catch {};

    var total: usize = 0;
    while (embedding_queue.getOne(io)) |res| {
        const item = try res;
        var embedding = item.embedding;
        defer embedding.deinit(allocator);

        total += 1;
        if (scorer.embeddingStep(&embedding, item.label)) |step| {
            try scorer.applyStep(allocator, &embedding, step);
        }
        if (total % 10 == 0) std.debug.print("Trained files: {d}\r", .{total});
    } else |err| switch (err) {
        error.Closed => {},
        error.Canceled => |e| return e,
    }

    try feeder.await(io);
    try embedders.await(io);
    std.debug.print("Trained files: {d}\n", .{total});
}

fn testEpoch(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig, scorer: *const zmnet.Scorer, dataset: *const zmnet.Dataset) !ConfusionMatrix {
    var entry_backing: [max_queued]zmnet.Entry = undefined;
    var entry_queue: std.Io.Queue(zmnet.Entry) = .init(&entry_backing);

    var embedding_backing: [max_queued]EmbedResult = undefined;
    var embedding_queue: std.Io.Queue(EmbedResult) = .init(&embedding_backing);

    defer drainEmbeddingQueue(allocator, io, &embedding_queue);
    defer embedding_queue.close(io);
    defer entry_queue.close(io);

    var feeder = try io.concurrent(feedEntries, .{ io, dataset.items(), &entry_queue });
    defer feeder.cancel(io) catch {};

    var embedders = try io.concurrent(runEmbedders, .{ allocator, io, config, &entry_queue, &embedding_queue });
    defer embedders.cancel(io) catch {};

    var matrix = ConfusionMatrix.init();
    while (embedding_queue.getOne(io)) |res| {
        const item = try res;
        var embedding = item.embedding;
        defer embedding.deinit(allocator);

        const score = scorer.score(&embedding);
        const predicted_label = if (score > 0.0) zmnet.Label.positive else zmnet.Label.negative;
        matrix.record(item.label, predicted_label);
        if (matrix.total() % 10 == 0) std.debug.print("Tested files: {d}\r", .{matrix.total()});
    } else |err| switch (err) {
        error.Closed => {},
        error.Canceled => |e| return e,
    }

    try feeder.await(io);
    try embedders.await(io);
    std.debug.print("\n", .{});
    return matrix;
}

fn feedEntries(io: std.Io, entries: []const zmnet.Entry, entry_queue: *std.Io.Queue(zmnet.Entry)) std.Io.Cancelable!void {
    defer entry_queue.close(io);
    entry_queue.putAll(io, entries) catch |err| switch (err) {
        error.Closed => return,
        error.Canceled => |e| return e,
    };
}

fn runEmbedders(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig, entry_queue: *std.Io.Queue(zmnet.Entry), embedding_queue: *std.Io.Queue(EmbedResult)) !void {
    defer embedding_queue.close(io);

    var workers: std.Io.Group = .init;
    defer workers.cancel(io);

    const worker_count: usize = try std.Thread.getCpuCount();

    for (0..worker_count) |_| {
        try workers.concurrent(io, entryEmbedder, .{ allocator, io, config, entry_queue, embedding_queue });
    }

    try workers.await(io);
}

fn embedEntry(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig, entry: zmnet.Entry) !zmnet.Embedding {
    const directory = switch (entry.label) {
        .positive => config.positive,
        .negative => config.negative,
    };
    const slice = try directory.readFileAlloc(io, entry.value, allocator, .unlimited);
    defer allocator.free(slice);
    return try zmnet.Embedding.initFromSlice(allocator, slice);
}

fn entryEmbedder(allocator: std.mem.Allocator, io: std.Io, config: zmnet.TrainingConfig, entry_queue: *std.Io.Queue(zmnet.Entry), embedding_queue: *std.Io.Queue(EmbedResult)) std.Io.Cancelable!void {
    while (true) {
        const entry = entry_queue.getOne(io) catch |err| switch (err) {
            error.Closed => return,
            error.Canceled => |e| return e,
        };

        var embedding = embedEntry(allocator, io, config, entry) catch |err| {
            embedding_queue.putOne(io, err) catch |put_err| switch (put_err) {
                error.Closed => return,
                error.Canceled => |e| return e,
            };
            return;
        };

        embedding_queue.putOne(io, .{ .embedding = embedding, .label = entry.label }) catch |err| {
            embedding.deinit(allocator);
            switch (err) {
                error.Closed => return,
                error.Canceled => |e| return e,
            }
        };
    }
}

fn drainEmbeddingQueue(allocator: std.mem.Allocator, io: std.Io, embedding_queue: *std.Io.Queue(EmbedResult)) void {
    while (embedding_queue.getOneUncancelable(io)) |res| {
        if (res) |item| {
            var embedding = item.embedding;
            embedding.deinit(allocator);
        } else |_| {}
    } else |err| switch (err) {
        error.Closed => {},
    }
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
