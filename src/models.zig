const std = @import("std");
const embeddings = @import("embeddings.zig");
const hashmaps = @import("hashmaps.zig");

fn isUnsignedInt(comptime Type: type) bool {
    const info = @typeInfo(Type);
    return info == .int and info.int.signedness == .unsigned;
}

pub fn ScoringModel(comptime Word: type) type {
    if (!isUnsignedInt(Word)) @compileError("ScoringModel requires an unsigned integer Word type, got: " ++ @typeName(Word));
    if (@sizeOf(Word) == 0) @compileError("Word byte size must be more than zero");

    const Weights = hashmaps.HashValueMap(Word, f32);
    const Embedding = embeddings.FileEmbedding(Word);

    return struct {
        const Self = @This();

        weights: Weights,
        bias: f32,
        negative_weight: f32,
        positive_weight: f32,

        pub inline fn init(allocator: std.mem.Allocator, positives_count: usize, negatives_count: usize) !Self {
            const positive_weight: f32 = if (positives_count > negatives_count and negatives_count > 0)
                @as(f32, @floatFromInt(negatives_count)) / @as(f32, @floatFromInt(positives_count))
            else
                1.0;
            const negative_weight: f32 = if (negatives_count > positives_count and positives_count > 0)
                @as(f32, @floatFromInt(positives_count)) / @as(f32, @floatFromInt(negatives_count))
            else
                1.0;
            return .{ .weights = try Weights.initWithCapacity(
                allocator,
                std.math.maxInt(u18),
            ), .bias = 0.0, .negative_weight = negative_weight, .positive_weight = positive_weight };
        }

        pub inline fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.weights.deinit(allocator);
            self.* = undefined;
        }

        pub inline fn score(self: Self, sample: *const Embedding) f32 {
            return sample.dotWith(&self.weights) + self.bias;
        }

        pub inline fn learnPositive(self: *Self, allocator: std.mem.Allocator, sample: *const Embedding) !void {
            return self.learn(allocator, sample, 1.0, self.positive_weight);
        }

        pub inline fn learnNegative(self: *Self, allocator: std.mem.Allocator, sample: *const Embedding) !void {
            return self.learn(allocator, sample, -1.0, self.negative_weight);
        }

        fn learn(
            self: *Self,
            allocator: std.mem.Allocator,
            sample: *const Embedding,
            sign: f32,
            class_weight: f32,
        ) !void {
            const margin = 1.0 - sign * self.score(sample);
            if (margin <= 0.0) return;

            const norm_squared = if (sample.norm_squared > 0.0) sample.norm_squared + 1.0 else 1.0;
            const step = @min(0.1, margin / norm_squared) * class_weight * sign;

            try self.applyStep(allocator, sample, step);
        }

        inline fn applyStep(self: *Self, allocator: std.mem.Allocator, sample: *const Embedding, step: f32) !void {
            for (sample.counts.keys, sample.counts.data) |maybe_key, val| {
                const key = maybe_key orelse continue;
                const old = self.weights.get(key) orelse 0.0;
                try self.weights.set(allocator, key, old + step * val);
            }
            self.bias += step;
        }
    };
}
