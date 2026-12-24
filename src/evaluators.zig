const std = @import("std");
const counters = @import("counters.zig");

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
        const accuracy = safeDiv(true_positive + true_negative, total);
        const balanced_accuracy = 0.5 * (recall + specificity);
        const f1 = safeDiv(2.0 * precision * recall, precision + recall);
        const mcc_denominator = @sqrt(
            (true_positive + false_positive) *
                (true_positive + false_negative) *
                (true_negative + false_positive) *
                (true_negative + false_negative),
        );
        const mcc = safeDiv(true_positive * true_negative - false_positive * false_negative, mcc_denominator);

        return .{
            .accuracy = accuracy,
            .balanced_accuracy = balanced_accuracy,
            .precision = precision,
            .recall = recall,
            .f1 = f1,
            .mcc = mcc,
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
    predictor.embedding.weights[0] = 1.0;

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
