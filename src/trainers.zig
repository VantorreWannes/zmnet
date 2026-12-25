const std = @import("std");

pub fn runEpoch(
    comptime Predictor: type,
    comptime Entry: type,
    predictor: *Predictor,
    entries: []const Entry,
    negative_weight: f32,
    positive_weight: f32,
) usize {
    var updates: usize = 0;
    for (entries) |entry| {
        const class_weight = if (entry.sign == .negative) negative_weight else positive_weight;
        if (predictor.learn(entry.value.*, entry.sign, class_weight)) updates += 1;
    }
    return updates;
}

pub fn train(
    comptime Predictor: type,
    comptime Accumulator: type,
    comptime Entry: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    predictor: *Predictor,
    entries: []Entry,
    rng: std.Random,
    max_epochs: usize,
    patience: usize,
    worker_count: usize,
    negative_weight: f32,
    positive_weight: f32,
    progress: ?*std.Io.Writer,
) !void {
    if (entries.len == 0) return;

    var accumulator = try Accumulator.init(allocator);
    defer accumulator.deinit(allocator);

    const workers = @max(1, @min(entries.len, worker_count));
    const worker_predictors = try initWorkerPredictors(Predictor, allocator, workers);
    defer deinitWorkerPredictors(Predictor, allocator, worker_predictors);

    const shard_updates = try allocator.alloc(usize, workers);
    defer allocator.free(shard_updates);

    var best_updates: usize = std.math.maxInt(usize);
    var stale_epochs: usize = 0;

    for (0..max_epochs) |epoch| {
        rng.shuffle(Entry, entries);

        for (worker_predictors) |*worker_predictor| {
            copyPredictor(Predictor, worker_predictor, predictor.*);
        }

        try runEpochParallel(
            Predictor,
            Entry,
            io,
            worker_predictors,
            entries,
            negative_weight,
            positive_weight,
            shard_updates,
        );

        averagePredictors(Predictor, predictor, worker_predictors);
        const updates = sumCounts(shard_updates);
        try reportEpoch(progress, epoch, updates);

        if (updates < best_updates) {
            best_updates = updates;
            stale_epochs = 0;
            accumulator.reset();
            accumulator.add(predictor.*);
        } else {
            stale_epochs += 1;
            if (stale_epochs >= patience) break;
        }
    }

    try finishProgress(progress);

    const averaged = try accumulator.toPredictor(allocator);
    predictor.deinit(allocator);
    predictor.* = averaged;
}

fn initWorkerPredictors(comptime Predictor: type, allocator: std.mem.Allocator, count: usize) ![]Predictor {
    const predictors = try allocator.alloc(Predictor, count);
    var initialized: usize = 0;
    errdefer {
        for (predictors[0..initialized]) |*predictor| predictor.deinit(allocator);
        allocator.free(predictors);
    }
    for (predictors) |*predictor| {
        predictor.* = try Predictor.init(allocator);
        initialized += 1;
    }
    return predictors;
}

fn deinitWorkerPredictors(comptime Predictor: type, allocator: std.mem.Allocator, predictors: []Predictor) void {
    for (predictors) |*predictor| predictor.deinit(allocator);
    allocator.free(predictors);
}

fn copyPredictor(comptime Predictor: type, destination: *Predictor, source: Predictor) void {
    @memcpy(destination.weights, source.weights);
    destination.bias = source.bias;
}

fn runEpochParallel(
    comptime Predictor: type,
    comptime Entry: type,
    io: std.Io,
    worker_predictors: []Predictor,
    entries: []const Entry,
    negative_weight: f32,
    positive_weight: f32,
    shard_updates: []usize,
) !void {
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    for (0..worker_predictors.len) |worker_index| {
        const range = shardRange(entries.len, worker_index, worker_predictors.len);
        group.async(io, EpochTask(Predictor, Entry).run, .{
            &worker_predictors[worker_index],
            entries[range[0]..range[1]],
            negative_weight,
            positive_weight,
            &shard_updates[worker_index],
        });
    }
    try group.await(io);
}

fn EpochTask(comptime Predictor: type, comptime Entry: type) type {
    return struct {
        fn run(
            predictor: *Predictor,
            entries: []const Entry,
            negative_weight: f32,
            positive_weight: f32,
            out_updates: *usize,
        ) void {
            out_updates.* = runEpoch(Predictor, Entry, predictor, entries, negative_weight, positive_weight);
        }
    };
}

fn shardRange(total: usize, worker_index: usize, workers: usize) [2]usize {
    const base = total / workers;
    const remainder = total % workers;
    const start = worker_index * base + @min(worker_index, remainder);
    const len = base + @intFromBool(worker_index < remainder);
    return .{ start, start + len };
}

fn sumCounts(counts: []const usize) usize {
    var total: usize = 0;
    for (counts) |count| total += count;
    return total;
}

fn reportEpoch(progress: ?*std.Io.Writer, epoch: usize, updates: usize) !void {
    if (progress) |writer| {
        try writer.print("\repoch {d}: {d} updates   ", .{ epoch + 1, updates });
        try writer.flush();
    }
}

fn finishProgress(progress: ?*std.Io.Writer) !void {
    if (progress) |writer| {
        try writer.print("\n\n", .{});
        try writer.flush();
    }
}

fn averagePredictors(comptime Predictor: type, destination: *Predictor, sources: []const Predictor) void {
    const inverse: f32 = 1.0 / @as(f32, @floatFromInt(sources.len));

    @memset(destination.weights, 0);
    destination.bias = 0;

    for (sources) |source| {
        for (destination.weights, source.weights) |*total, weight| total.* += weight;
        destination.bias += source.bias;
    }

    for (destination.weights) |*weight| weight.* *= inverse;
    destination.bias *= inverse;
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

    var dataset = Dataset.init();
    defer dataset.deinit(allocator);
    try dataset.append(allocator, &sample, .positive);

    try std.testing.expectEqual(@as(usize, 1), runEpoch(Predictor, Dataset.Entry, &predictor, dataset.entries.items, 1.0, 1.0));

    predictor.weights[0] = 1.0;
    try std.testing.expectEqual(@as(usize, 0), runEpoch(Predictor, Dataset.Entry, &predictor, dataset.entries.items, 1.0, 1.0));
}

test "train learns separable entries in parallel" {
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

    try train(
        Predictor,
        Accumulator,
        Dataset.Entry,
        allocator,
        std.testing.io,
        &predictor,
        dataset.entries.items,
        prng.random(),
        20,
        5,
        2,
        1.0,
        1.0,
        null,
    );

    try std.testing.expectEqual(counters.Sign.positive, predictor.predict(positive_sample));
    try std.testing.expectEqual(counters.Sign.negative, predictor.predict(negative_sample));
}
