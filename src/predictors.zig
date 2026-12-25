const std = @import("std");

const counters = @import("counters.zig");

pub fn EmbeddingPredictor(comptime Embedding: type) type {
    return struct {
        const Self = @This();

        weights: []f32,
        bias: f32,
        threshold: f32,

        pub fn init(allocator: std.mem.Allocator) !Self {
            const weights = try allocator.alloc(f32, Embedding.size);
            @memset(weights, 0);
            return .{
                .weights = weights,
                .bias = 0.0,
                .threshold = 0.0,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }

        pub fn score(self: Self, sample: Embedding) f32 {
            return sample.dotWith(self.weights) + self.bias;
        }

        pub fn predict(self: Self, sample: Embedding) counters.Sign {
            return if (self.score(sample) > self.threshold) .positive else .negative;
        }

        pub fn learn(self: *Self, sample: Embedding, label: counters.Sign, class_weight: f32) bool {
            const sign: f32 = @floatFromInt(@backingInt(label));
            const margin = 1.0 - sign * self.score(sample);
            if (margin <= 0.0) return false;

            const sample_norm_sq = if (sample.norm_sq > 0.0) sample.norm_sq else sample.dotProduct(sample) + 1.0;
            const step = @min(1.0, margin / sample_norm_sq) * class_weight * sign;

            for (self.weights, sample.weights) |*weight, feature| {
                weight.* += step * @as(f32, @floatCast(feature));
            }
            self.bias += step;
            return true;
        }
    };
}
