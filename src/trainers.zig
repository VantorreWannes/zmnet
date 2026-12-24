const std = @import("std");

pub fn runEpoch(
    comptime Predictor: type,
    comptime Entry: type,
    predictor: *Predictor,
    entries: []const Entry,
) usize {
    var updates: usize = 0;
    for (entries) |entry| {
        if (predictor.learn(entry.value.*, entry.sign)) updates += 1;
    }
    return updates;
}

pub fn train(
    comptime Predictor: type,
    comptime Accumulator: type,
    comptime Entry: type,
    allocator: std.mem.Allocator,
    predictor: *Predictor,
    entries: []Entry,
    rng: std.Random,
    max_epochs: usize,
    progress: ?*std.Io.Writer,
) !void {
    var accumulator = try Accumulator.init(allocator);
    defer accumulator.deinit(allocator);

    for (0..max_epochs) |epoch| {
        rng.shuffle(Entry, entries);
        const updates = runEpoch(Predictor, Entry, predictor, entries);
        accumulator.add(predictor.*);

        if (progress) |writer| {
            try writer.print("\repoch {d}: {d} updates   ", .{ epoch + 1, updates });
            try writer.flush();
        }
        if (updates == 0) break;
    }

    if (progress) |writer| {
        try writer.print("\n\n", .{});
        try writer.flush();
    }

    const averaged = try accumulator.toPredictor(allocator);
    predictor.deinit(allocator);
    predictor.* = averaged;
}

test "runEpoch counts updates and skips satisfied entries" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");
    const datasets = @import("datasets.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);
    const Dataset = datasets.SignDataset(*const Embedding);

    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);

    var sample = try Embedding.initEmpty(allocator);
    defer sample.deinit(allocator);
    sample.weights[0] = 1.0;
    sample.weights[1] = 1.0;

    var dataset = Dataset.init();
    defer dataset.deinit(allocator);
    try dataset.append(allocator, &sample, .positive);

    try std.testing.expectEqual(@as(usize, 1), runEpoch(Predictor, Dataset.Entry, &predictor, dataset.entries.items));

    predictor.embedding.weights[0] = 1.0;
    try std.testing.expectEqual(@as(usize, 0), runEpoch(Predictor, Dataset.Entry, &predictor, dataset.entries.items));
}

test "train learns separable entries" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");
    const accumulators = @import("accumulators.zig");
    const datasets = @import("datasets.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);
    const Accumulator = accumulators.WeightAccumulator(f32, Predictor, 1);
    const Dataset = datasets.SignDataset(*const Embedding);

    var positive_sample = try Embedding.initEmpty(allocator);
    defer positive_sample.deinit(allocator);
    positive_sample.weights[0] = 1.0;

    var negative_sample = try Embedding.initEmpty(allocator);
    defer negative_sample.deinit(allocator);
    negative_sample.weights[0] = -1.0;

    var dataset = Dataset.init();
    defer dataset.deinit(allocator);
    try dataset.append(allocator, &positive_sample, .positive);
    try dataset.append(allocator, &negative_sample, .negative);

    var prng = std.Random.DefaultPrng.init(0);
    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);

    try train(Predictor, Accumulator, Dataset.Entry, allocator, &predictor, dataset.entries.items, prng.random(), 10, null);

    try std.testing.expectEqual(counters.Sign.positive, predictor.predict(positive_sample));
    try std.testing.expectEqual(counters.Sign.negative, predictor.predict(negative_sample));
}
