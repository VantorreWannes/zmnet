const std = @import("std");

pub fn Neuron(comptime weight_count: usize) type {
    return struct {
        const Self = @This();

        weights: []f64,
        bias: f64,

        inline fn randomWeight(random: std.Random) f64 {
            return random.float(f64) * 2.0 - 1.0;
        }

        fn initRaw(weights: []f64) !Self {
            if (weights.len != weight_count) return error.InvalidWeightCount;
            return .{ .weights = weights, .bias = 0.0 };
        }

        pub fn init(allocator: std.mem.Allocator, random: std.Random) !Self {
            const weights = try allocator.alloc(f64, weight_count);
            errdefer allocator.free(weights);
            for (weights) |*weight| weight.* = randomWeight(random);
            return .initRaw(weights);
        }
    };
}
