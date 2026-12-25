const std = @import("std");
const counters = @import("counters.zig");

const threshold_beta_sq: f64 = 0.0625;

pub const ConfusionMatrix = struct {
    true_negative: usize = 0,
    false_positive: usize = 0,
    false_negative: usize = 0,
    true_positive: usize = 0,

    pub fn record(self: *ConfusionMatrix, actual: counters.Sign, predicted: counters.Sign) void {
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

    pub fn merge(self: *ConfusionMatrix, other: ConfusionMatrix) void {
        self.true_negative += other.true_negative;
        self.false_positive += other.false_positive;
        self.false_negative += other.false_negative;
        self.true_positive += other.true_positive;
    }
};

pub fn evaluate(
    comptime Predictor: type,
    comptime Entry: type,
    predictor: Predictor,
    entries: []const Entry,
) ConfusionMatrix {
    var matrix = ConfusionMatrix{};
    for (entries) |entry| {
        matrix.record(entry.sign, predictor.predict(entry.value.*));
    }
    return matrix;
}

fn safeDiv(numerator: f64, denominator: f64) f64 {
    return if (denominator > 0.0) numerator / denominator else 0.0;
}

fn matthewsCorrelation(
    true_negative: f64,
    false_positive: f64,
    false_negative: f64,
    true_positive: f64,
) f64 {
    const denominator = @sqrt(
        (true_positive + false_positive) *
            (true_positive + false_negative) *
            (true_negative + false_positive) *
            (true_negative + false_negative),
    );
    const numerator = true_positive * true_negative - false_positive * false_negative;
    return safeDiv(numerator, denominator);
}

pub const Metrics = struct {
    accuracy: f64,
    balanced_accuracy: f64,
    precision: f64,
    recall: f64,
    f1: f64,
    mcc: f64,

    pub fn fromMatrix(matrix: ConfusionMatrix) Metrics {
        const true_negative: f64 = @floatFromInt(matrix.true_negative);
        const false_positive: f64 = @floatFromInt(matrix.false_positive);
        const false_negative: f64 = @floatFromInt(matrix.false_negative);
        const true_positive: f64 = @floatFromInt(matrix.true_positive);

        const total = true_negative + false_positive + false_negative + true_positive;
        const precision = safeDiv(true_positive, true_positive + false_positive);
        const recall = safeDiv(true_positive, true_positive + false_negative);
        const specificity = safeDiv(true_negative, true_negative + false_positive);

        return .{
            .accuracy = safeDiv(true_positive + true_negative, total),
            .balanced_accuracy = 0.5 * (recall + specificity),
            .precision = precision,
            .recall = recall,
            .f1 = safeDiv(2.0 * precision * recall, precision + recall),
            .mcc = matthewsCorrelation(true_negative, false_positive, false_negative, true_positive),
        };
    }
};

pub fn printReport(
    writer: anytype,
    matrix: ConfusionMatrix,
    negative_label: []const u8,
    positive_label: []const u8,
) !void {
    const metrics = Metrics.fromMatrix(matrix);
    try writer.print("                pred {s:<10} pred {s}\n", .{ negative_label, positive_label });
    try writer.print("true {s:<10} {d:<15} {d}\n", .{ negative_label, matrix.true_negative, matrix.false_positive });
    try writer.print("true {s:<10} {d:<15} {d}\n\n", .{ positive_label, matrix.false_negative, matrix.true_positive });
    try writer.print("accuracy:     {d:.2}%\n", .{metrics.accuracy * 100.0});
    try writer.print("balanced acc: {d:.2}%\n", .{metrics.balanced_accuracy * 100.0});
    try writer.print("precision:    {d:.2}%\n", .{metrics.precision * 100.0});
    try writer.print("recall:       {d:.2}%\n", .{metrics.recall * 100.0});
    try writer.print("F1:           {d:.4}\n", .{metrics.f1});
    try writer.print("MCC:          {d:.4}\n", .{metrics.mcc});
}

pub fn evaluateParallel(
    comptime Predictor: type,
    comptime Entry: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    predictor: Predictor,
    entries: []const Entry,
    worker_count: usize,
) !ConfusionMatrix {
    if (entries.len == 0) return .{};

    const workers = @max(1, @min(entries.len, worker_count));
    const matrices = try allocator.alloc(ConfusionMatrix, workers);
    defer allocator.free(matrices);

    var group: std.Io.Group = .init;
    defer group.cancel(io);

    for (0..workers) |worker_index| {
        const range = shardRange(entries.len, worker_index, workers);
        group.async(io, EvalTask(Predictor, Entry).run, .{
            predictor,
            entries[range[0]..range[1]],
            &matrices[worker_index],
        });
    }
    try group.await(io);

    var total = ConfusionMatrix{};
    for (matrices) |partial| {
        total.merge(partial);
    }
    return total;
}

fn shardRange(total: usize, worker_index: usize, workers: usize) [2]usize {
    const base = total / workers;
    const remainder = total % workers;
    const start = worker_index * base + @min(worker_index, remainder);
    const len = base + @intFromBool(worker_index < remainder);
    return .{ start, start + len };
}

fn EvalTask(comptime Predictor: type, comptime Entry: type) type {
    return struct {
        fn run(
            predictor: Predictor,
            entries: []const Entry,
            out: *ConfusionMatrix,
        ) void {
            out.* = evaluate(Predictor, Entry, predictor, entries);
        }
    };
}

pub const ScoredEntry = struct {
    score: f32,
    sign: counters.Sign,
};

fn scoreLessThan(_: void, left: ScoredEntry, right: ScoredEntry) bool {
    return left.score < right.score;
}

pub fn findBestThreshold(entries: []ScoredEntry) f32 {
    if (entries.len == 0) return 0.0;

    std.mem.sort(ScoredEntry, entries, {}, scoreLessThan);

    var matrix = ConfusionMatrix{};
    for (entries) |entry| {
        switch (entry.sign) {
            .positive => matrix.true_positive += 1,
            .negative => matrix.false_positive += 1,
        }
    }

    var best_threshold: f32 = 0.0;
    var best_score: f64 = -2.0;

    for (entries, 0..) |entry, index| {
        switch (entry.sign) {
            .positive => {
                matrix.true_positive -= 1;
                matrix.false_negative += 1;
            },
            .negative => {
                matrix.false_positive -= 1;
                matrix.true_negative += 1;
            },
        }

        if (index + 1 >= entries.len) continue;
        const next_score = entries[index + 1].score;
        if (entry.score == next_score) continue;

        const candidate = 0.5 * (entry.score + next_score);
        if (candidate < 0.0) continue;

        const metrics = Metrics.fromMatrix(matrix);
        const f_beta = safeDiv(
            (1.0 + threshold_beta_sq) * metrics.precision * metrics.recall,
            threshold_beta_sq * metrics.precision + metrics.recall,
        );
        if (f_beta >= best_score) {
            best_score = f_beta;
            best_threshold = candidate;
        }
    }

    return best_threshold;
}

test "findBestThreshold picks midpoint maximizing mcc" {
    var entries = [_]ScoredEntry{
        .{ .score = 1.5, .sign = .positive },
        .{ .score = -1.0, .sign = .negative },
        .{ .score = 0.8, .sign = .positive },
        .{ .score = 0.2, .sign = .negative },
    };

    try std.testing.expectEqual(@as(f32, 0.5), findBestThreshold(&entries));
}

test "ConfusionMatrix record tallies all four outcomes" {
    var matrix = ConfusionMatrix{};
    matrix.record(.negative, .negative);
    matrix.record(.negative, .positive);
    matrix.record(.positive, .negative);
    matrix.record(.positive, .positive);

    try std.testing.expectEqual(@as(usize, 1), matrix.true_negative);
    try std.testing.expectEqual(@as(usize, 1), matrix.false_positive);
    try std.testing.expectEqual(@as(usize, 1), matrix.false_negative);
    try std.testing.expectEqual(@as(usize, 1), matrix.true_positive);
}

test "Metrics fromMatrix computes accuracy and f1" {
    const matrix = ConfusionMatrix{
        .true_negative = 2,
        .false_positive = 0,
        .false_negative = 0,
        .true_positive = 2,
    };
    const metrics = Metrics.fromMatrix(matrix);

    try std.testing.expectEqual(@as(f64, 1.0), metrics.accuracy);
    try std.testing.expectEqual(@as(f64, 1.0), metrics.f1);
    try std.testing.expectEqual(@as(f64, 1.0), metrics.mcc);
}

test "evaluate records predictions across dataset entries" {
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
    predictor.weights[0] = 1.0;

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

    const matrix = evaluate(Predictor, Dataset.Entry, predictor, dataset.entries.items);
    try std.testing.expectEqual(@as(usize, 1), matrix.true_positive);
    try std.testing.expectEqual(@as(usize, 1), matrix.true_negative);
    try std.testing.expectEqual(@as(usize, 0), matrix.false_positive);
    try std.testing.expectEqual(@as(usize, 0), matrix.false_negative);
}
