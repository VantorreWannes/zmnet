const std = @import("std");

pub fn WeightAccumulator(comptime Weight: type, comptime Predictor: type, comptime dimensions: usize) type {
    return struct {
        const Self = @This();

        weights: []Weight,
        bias: Weight,
        count: usize,

        pub fn init(allocator: std.mem.Allocator) !Self {
            const weights = try allocator.alloc(Weight, dimensions);
            @memset(weights, 0);
            return .{
                .weights = weights,
                .bias = 0,
                .count = 0,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }

        pub fn add(self: *Self, predictor: Predictor) void {
            for (self.weights, predictor.weights) |*summed, weight| {
                summed.* += weight;
            }
            self.bias += predictor.bias;
            self.count += 1;
        }

        pub fn reset(self: *Self) void {
            @memset(self.weights, 0);
            self.bias = 0;
            self.count = 0;
        }

        pub fn toPredictor(self: Self, allocator: std.mem.Allocator) !Predictor {
            var predictor = try Predictor.init(allocator);
            if (self.count == 0) return predictor;

            const inverse: Weight = 1.0 / @as(Weight, @floatFromInt(self.count));
            for (predictor.weights, self.weights) |*weight, summed| {
                weight.* = summed * inverse;
            }
            predictor.bias = self.bias * inverse;
            return predictor;
        }
    };
}