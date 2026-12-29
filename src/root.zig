const std = @import("std");

const Weight = f64;

pub const Activation = struct {
    pub const Function = fn (Weight) Weight;

    pub fn tanh(value: Weight) Weight {
        return std.math.tanh(value);
    }

    pub fn linear(value: Weight) Weight {
        return value;
    }

    pub fn sigmoid(value: Weight) Weight {
        if (value >= 0.0) {
            const z = @exp(-value);
            return 1.0 / (1.0 + z);
        }
        const z = @exp(value);
        return z / (1.0 + z);
    }

    pub fn relu(value: Weight) Weight {
        return if (value > 0.0) value else 0.0;
    }

    pub fn leakyRelu(value: Weight) Weight {
        return if (value > 0.0) value else 0.01 * value;
    }

    pub fn elu(value: Weight) Weight {
        return if (value > 0.0) value else @exp(value) - 1.0;
    }

    pub fn softplus(value: Weight) Weight {
        if (value > 0.0) return value + std.math.log1p(@exp(-value));
        return std.math.log1p(@exp(value));
    }

    pub fn softsign(value: Weight) Weight {
        return value / (1.0 + @abs(value));
    }
};

pub fn CustomNeuron(weights_count: usize, activation: Activation.Function) type {
    return struct {
        const Self = @This();

        pub const WEIGHTS_COUNT = weights_count;
        pub const ACTIVATION = activation;

        weights: []Weight,
        bias: Weight,

        inline fn randomWeight(random: std.Random) Weight {
            const scale = @sqrt(1.0 / @as(Weight, @floatFromInt(weights_count)));
            return (random.float(Weight) * 2.0 - 1.0) * scale;
        }

        fn initRaw(weights: []Weight) !Self {
            if (weights.len != weights_count) return error.InvalidWeightCount;
            return .{ .weights = weights, .bias = 0.0 };
        }

        pub fn init(allocator: std.mem.Allocator, random: std.Random) !Self {
            const weights = try allocator.alloc(Weight, weights_count);
            errdefer allocator.free(weights);
            for (weights) |*weight| weight.* = randomWeight(random);
            return .initRaw(weights);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }

        pub fn activate(self: *const Self, values: []const Weight) Weight {
            std.debug.assert(self.weights.len == values.len);
            var result = self.bias;
            for (self.weights, values) |weight, value| result += weight * value;
            return activation(result);
        }
    };
}

pub const Slope = struct {
    pub const Function = fn (Weight) Weight;

    pub fn tanh(input: Weight) Weight {
        return 1.0 - input * input;
    }

    pub fn linear(_: Weight) Weight {
        return 1.0;
    }

    pub fn sigmoid(output: Weight) Weight {
        return output * (1.0 - output);
    }

    pub fn relu(output: Weight) Weight {
        return if (output > 0.0) 1.0 else 0.0;
    }

    pub fn leakyRelu(output: Weight) Weight {
        return if (output > 0.0) 1.0 else 0.01;
    }

    pub fn elu(output: Weight) Weight {
        return if (output > 0.0) 1.0 else output + 1.0;
    }

    pub fn softplus(output: Weight) Weight {
        return 1.0 - @exp(-output);
    }

    pub fn softsign(output: Weight) Weight {
        const t = 1.0 - @abs(output);
        return t * t;
    }
};

pub fn CustomLayer(comptime Neuron: type, comptime neurons_count: usize, comptime slope: Slope.Function) type {
    return struct {
        const Self = @This();
        pub const NEURONS_COUNT = neurons_count;
        pub const INPUT_WEIGHTS_COUNT = Neuron.WEIGHTS_COUNT;

        neurons: []Neuron,

        fn initRaw(neurons: []Neuron) Self {
            std.debug.assert(neurons.len == neurons_count);
            return .{ .neurons = neurons };
        }

        pub fn init(allocator: std.mem.Allocator, random: std.Random) !Self {
            const neurons = try allocator.alloc(Neuron, neurons_count);
            errdefer allocator.free(neurons);
            var initialized_neurons: usize = 0;
            errdefer for (neurons[0..initialized_neurons]) |*neuron| neuron.deinit(allocator);
            for (neurons) |*neuron| {
                neuron.* = try Neuron.init(allocator, random);
                initialized_neurons += 1;
            }
            return .initRaw(neurons);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.neurons) |*neuron| neuron.deinit(allocator);
            allocator.free(self.neurons);
            self.* = undefined;
        }

        pub fn forward(self: *const Self, allocator: std.mem.Allocator, inputs: []const Weight) ![]Weight {
            std.debug.assert(inputs.len == INPUT_WEIGHTS_COUNT);

            const outputs = try allocator.alloc(Weight, neurons_count);
            errdefer allocator.free(outputs);

            for (self.neurons, outputs) |*neuron, *output| output.* = neuron.activate(inputs);
            return outputs;
        }

        pub fn backward(self: *Self, allocator: std.mem.Allocator, inputs: []const Weight, outputs: []const Weight, higher_blames: []const Weight, learning_rate: Weight) ![]Weight {
            std.debug.assert(inputs.len == INPUT_WEIGHTS_COUNT);
            std.debug.assert(outputs.len == neurons_count);
            std.debug.assert(higher_blames.len == neurons_count);

            const lower_blames = try allocator.alloc(Weight, INPUT_WEIGHTS_COUNT);
            errdefer allocator.free(lower_blames);
            @memset(lower_blames, 0.0);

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

pub fn CustomNetwork(
    InputLayer: type,
    HiddenLayer: type,
    OutputLayer: type,
    hidden_layers_count: usize,
) type {
    return struct {
        const Self = @This();
        pub const HIDDEN_LAYERS_COUNT = hidden_layers_count;

        input_layer: InputLayer,
        hidden_layers: []HiddenLayer,
        output_layer: OutputLayer,

        fn initRaw(input_layer: InputLayer, hidden_layers: []HiddenLayer, output_layer: OutputLayer) Self {
            std.debug.assert(hidden_layers.len == hidden_layers_count);
            return .{ .input_layer = input_layer, .hidden_layers = hidden_layers, .output_layer = output_layer };
        }

        pub fn init(allocator: std.mem.Allocator, random: std.Random) !Self {
            var input_layer = try InputLayer.init(allocator, random);
            errdefer input_layer.deinit(allocator);
            const hidden_layers = try allocator.alloc(HiddenLayer, hidden_layers_count);
            errdefer allocator.free(hidden_layers);
            var initialized_hidden_layers: usize = 0;
            errdefer for (hidden_layers[0..initialized_hidden_layers]) |*layer| layer.deinit(allocator);
            for (hidden_layers) |*layer| {
                layer.* = try HiddenLayer.init(allocator, random);
                initialized_hidden_layers += 1;
            }
            var output_layer = try OutputLayer.init(allocator, random);
            errdefer output_layer.deinit(allocator);
            return .initRaw(input_layer, hidden_layers, output_layer);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.input_layer.deinit(allocator);
            for (self.hidden_layers) |*layer| layer.deinit(allocator);
            allocator.free(self.hidden_layers);
            self.output_layer.deinit(allocator);
            self.* = undefined;
        }

        pub fn learn(self: *Self, allocator: std.mem.Allocator, inputs: []const Weight, targets: []const Weight, learning_rate: Weight) !Weight {
            const input_layer_outputs = try self.input_layer.forward(allocator, inputs);
            defer allocator.free(input_layer_outputs);

            const hidden_layer_outputs = try allocator.alloc([]Weight, self.hidden_layers.len);
            defer allocator.free(hidden_layer_outputs);
            var initialized_hidden_outputs: usize = 0;
            defer for (hidden_layer_outputs[0..initialized_hidden_outputs]) |outputs| allocator.free(outputs);

            var previous_outputs = input_layer_outputs;
            for (self.hidden_layers, hidden_layer_outputs) |*layer, *outputs| {
                outputs.* = try layer.forward(allocator, previous_outputs);
                initialized_hidden_outputs += 1;
                previous_outputs = outputs.*;
            }

            const output_layer_outputs = try self.output_layer.forward(allocator, previous_outputs);
            defer allocator.free(output_layer_outputs);

            var higher_blames = try allocator.alloc(Weight, OutputLayer.NEURONS_COUNT);
            defer allocator.free(higher_blames);

            var loss: Weight = 0.0;
            for (output_layer_outputs, targets, higher_blames) |output, target, *blame| {
                const prediction_error = output - target;
                blame.* = prediction_error;
                loss += 0.5 * prediction_error * prediction_error;
            }

            const output_lower_blames = try self.output_layer.backward(allocator, previous_outputs, output_layer_outputs, higher_blames, learning_rate);
            allocator.free(higher_blames);
            higher_blames = output_lower_blames;

            var hidden_layer_index = self.hidden_layers.len;
            while (hidden_layer_index > 0) {
                hidden_layer_index -= 1;
                const layer_inputs = if (hidden_layer_index == 0) input_layer_outputs else hidden_layer_outputs[hidden_layer_index - 1];
                const layer_outputs = hidden_layer_outputs[hidden_layer_index];
                const lower_blames = try self.hidden_layers[hidden_layer_index].backward(allocator, layer_inputs, layer_outputs, higher_blames, learning_rate);
                allocator.free(higher_blames);
                higher_blames = lower_blames;
            }

            const input_lower_blames = try self.input_layer.backward(allocator, inputs, input_layer_outputs, higher_blames, learning_rate);
            allocator.free(input_lower_blames);

            return loss;
        }

        pub fn predict(self: *const Self, allocator: std.mem.Allocator, inputs: []const Weight) ![]Weight {
            var current_outputs = try self.input_layer.forward(allocator, inputs);
            errdefer allocator.free(current_outputs);

            for (self.hidden_layers) |*layer| {
                const next_outputs = try layer.forward(allocator, current_outputs);
                allocator.free(current_outputs);
                current_outputs = next_outputs;
            }

            const output_layer_outputs = try self.output_layer.forward(allocator, current_outputs);
            allocator.free(current_outputs);
            return output_layer_outputs;
        }
    };
}
