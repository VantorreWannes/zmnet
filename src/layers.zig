const std = @import("std");
const zmnet = @import("root.zig");

pub const Slope = fn (f64) f64;

pub fn tanhSlope(input: f64) f64 {
    return 1.0 - input * input;
}

pub fn linearSlope(_: f64) f64 {
    return 1.0;
}

pub fn Layer(comptime input_count: usize, comptime output_count: usize, activation: zmnet.Activation, slope: Slope) type {
    const Neuron = zmnet.Neuron(input_count, activation);

    return struct {
        const Self = @This();

        neurons: []Neuron,

        fn initRaw(neurons: []Neuron) !Self {
            std.debug.assert(neurons.len == output_count);
            return .{ .neurons = neurons };
        }

        pub fn init(allocator: std.mem.Allocator, random: std.Random) !Self {
            const neurons = try allocator.alloc(Neuron, output_count);
            errdefer allocator.free(neurons);
            errdefer for (neurons) |*neuron| neuron.deinit(allocator);
            for (neurons) |*neuron| neuron.* = try Neuron.init(allocator, random);
            return .initRaw(neurons);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.neurons) |*neuron| neuron.deinit(allocator);
            allocator.free(self.neurons);
            self.* = undefined;
        }

        pub fn forward(self: *const Self, allocator: std.mem.Allocator, inputs: []f64) ![]f64 {
            std.debug.assert(inputs.len == input_count);

            const outputs = try allocator.alloc(f64, output_count);
            errdefer allocator.free(outputs);

            for (self.neurons, outputs) |neuron, *output| output.* = neuron.activate(inputs);
            return outputs;
        }

        pub fn backward(self: *Self, allocator: std.mem.Allocator, inputs: []f64, outputs: []f64, higher_blames: []f64, learning_rate: f64) ![]f64 {
            const lower_blames = try allocator.alloc(f64, input_count);
            errdefer allocator.free(lower_blames);

            for (self.neurons, outputs, higher_blames) |*neuron, output, blame| {
                const lower_blame = blame * slope(output);

                for (neuron.weights, lower_blames) |weight, *result| result.* += weight * lower_blame;

                neuron.bias -= learning_rate * lower_blame;

                for (neuron.weights, inputs) |*weight, input| weight.* -= learning_rate * (input * lower_blame);
            }
            return lower_blames;
        }
    };
}
