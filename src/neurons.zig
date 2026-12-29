const std = @import("std");

pub const Activation = fn (f64) f64;

pub fn tanhActivation(input: f64) f64 {
    return std.math.tanh(input);
}

pub fn linearActivation(input: f64) f64 {
    return input;
}

pub fn Neuron(comptime weight_count: usize, comptime activation: Activation) type {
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

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }

        pub fn activate(self: *const Self, inputs: []f64) f64 {
            std.debug.assert(self.weights.len == inputs.len);
            var result = self.bias;
            for (self.weights, inputs) |w, x| result += w * x;
            return activation(result);
        }
    };
}
