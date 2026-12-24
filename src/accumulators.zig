const std = @import("std");

pub fn WeightAccumulator(comptime Weight: type, comptime Predictor: type, comptime dimensions: usize) type {
    return struct {
        const Self = @This();

        weights: []Weight,
        count: Weight,

        pub fn init(allocator: std.mem.Allocator) !Self {
            const weights = try allocator.alloc(Weight, dimensions + 1);
            errdefer allocator.free(weights);
            @memset(weights, 0);
            return .{
                .weights = weights,
                .count = 0,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.count = 0;
            self.* = undefined;
        }

        pub fn add(self: *Self, predictor: Predictor) void {
            for (self.weights, predictor.embedding.weights) |*summed, weight| summed.* += weight;
            self.count += 1;
        }

        pub fn toPredictor(self: Self, allocator: std.mem.Allocator) !Predictor {
            var predictor = try Predictor.init(allocator);
            errdefer predictor.deinit(allocator);

            if (self.count == 0) return predictor;
            const inverse: Weight = 1.0 / self.count;
            for (predictor.embedding.weights, self.weights) |*weight, summed| weight.* = summed * inverse;
            return predictor;
        }
    };
}

test "PredictorAccumulator init and deinit" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);
    const Accumulator = WeightAccumulator(f32, Predictor, 1);

    var accumulator = try Accumulator.init(std.testing.allocator);
    defer accumulator.deinit(std.testing.allocator);
}

test "PredictorAccumulator toPredictor returns zeroed predictor when empty" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);
    const Accumulator = WeightAccumulator(f32, Predictor, 1);

    var accumulator = try Accumulator.init(allocator);
    defer accumulator.deinit(allocator);

    var empty_predictor = try accumulator.toPredictor(allocator);
    defer empty_predictor.deinit(allocator);

    try std.testing.expectEqual(@as(f32, 0.0), empty_predictor.embedding.weights[0]);
}

test "PredictorAccumulator add and toPredictor average weights" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);
    const Accumulator = WeightAccumulator(f32, Predictor, 1);

    var first_predictor = try Predictor.init(allocator);
    defer first_predictor.deinit(allocator);
    first_predictor.embedding.weights[0] = 2.0;

    var second_predictor = try Predictor.init(allocator);
    defer second_predictor.deinit(allocator);
    second_predictor.embedding.weights[0] = 4.0;

    var accumulator = try Accumulator.init(allocator);
    defer accumulator.deinit(allocator);
    accumulator.add(first_predictor);
    accumulator.add(second_predictor);

    var averaged_predictor = try accumulator.toPredictor(allocator);
    defer averaged_predictor.deinit(allocator);

    try std.testing.expectEqual(@as(f32, 3.0), averaged_predictor.embedding.weights[0]);
}