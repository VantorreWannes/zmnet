const std = @import("std");

const embedders = @import("embedders.zig");
const counters = @import("counters.zig");

pub fn EmbeddingPredictor(comptime Embedding: type) type {
    return struct {
        const Self = @This();

        embedding: Embedding,

        pub fn init(allocator: std.mem.Allocator) !Self {
            var embedding = try Embedding.initEmpty(allocator);
            errdefer embedding.deinit(allocator);
            return .{ .embedding = embedding };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.embedding.deinit(allocator);
            self.* = undefined;
        }

        pub fn predict(self: Self, other: Embedding) counters.Sign {
            const dot_product = self.embedding.dotProduct(other);
            return if (dot_product > 0.0) .positive else .negative;
        }

        pub fn learn(self: *Self, other: Embedding, label: counters.Sign) bool {
            const combined_dot_product = self.embedding.dotProduct(other);
            const sign: f32 = @floatFromInt(@backingInt(label));
            const margin = 1.0 - sign * combined_dot_product;
            if (margin <= 0.0) return false;
            const other_dot_product = other.dotProduct(other);
            const step: f32 = @min(0.1, margin / other_dot_product) * sign;
            for (self.embedding.weights, other.weights) |*weight, value| {
                weight.* += step * value;
            }
            return true;
        }
    };
}

test "EmbeddingPredictor init and deinit" {
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = EmbeddingPredictor(Embedding);

    var predictor = try Predictor.init(std.testing.allocator);
    defer predictor.deinit(std.testing.allocator);
}

test "EmbeddingPredictor predict checks sign of dot product" {
    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = EmbeddingPredictor(Embedding);

    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);

    var sample = try Embedding.initEmpty(allocator);
    defer sample.deinit(allocator);
    sample.weights[0] = 1.0;

    predictor.embedding.weights[0] = 1.0;
    try std.testing.expectEqual(counters.Sign.positive, predictor.predict(sample));

    predictor.embedding.weights[0] = -1.0;
    try std.testing.expectEqual(counters.Sign.negative, predictor.predict(sample));
}

test "EmbeddingPredictor learn updates weights on mistake" {
    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = EmbeddingPredictor(Embedding);

    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);

    var sample = try Embedding.initEmpty(allocator);
    defer sample.deinit(allocator);
    sample.weights[0] = 1.0;
    sample.weights[1] = 1.0;

    try std.testing.expect(predictor.learn(sample, .positive));
    try std.testing.expectEqual(counters.Sign.positive, predictor.predict(sample));
}

test "EmbeddingPredictor learn skips when margin is satisfied" {
    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = EmbeddingPredictor(Embedding);

    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);
    predictor.embedding.weights[0] = 2.0;

    var sample = try Embedding.initEmpty(allocator);
    defer sample.deinit(allocator);
    sample.weights[0] = 1.0;

    try std.testing.expect(!predictor.learn(sample, .positive));
}
