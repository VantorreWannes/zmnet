const std = @import("std");
const zmnet = @import("root.zig");

const Sample = struct {
    inputs: [2]f64,
    targets: [1]f64,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    var prng = std.Random.DefaultPrng.init(0);
    const random = prng.random();

    const input_values_count = 2;
    const hidden_weights_count = 4;
    const output_values_count = 1;
    const hidden_layers_count = 1;

    const InputLayer = zmnet.CustomLayer(zmnet.CustomNeuron(input_values_count, zmnet.Activation.tanh), hidden_weights_count, zmnet.Slope.tanh);
    const HiddenLayer = zmnet.CustomLayer(zmnet.CustomNeuron(hidden_weights_count, zmnet.Activation.tanh), hidden_weights_count, zmnet.Slope.tanh);
    const OutputLayer = zmnet.CustomLayer(zmnet.CustomNeuron(hidden_weights_count, zmnet.Activation.linear), output_values_count, zmnet.Slope.linear);

    const Network = zmnet.CustomNetwork(InputLayer, HiddenLayer, OutputLayer, hidden_layers_count);
    var network = try Network.init(allocator, random);
    defer network.deinit(allocator);

    var samples = [_]Sample{
        .{ .inputs = .{ 0.0, 0.0 }, .targets = .{0.0} },
        .{ .inputs = .{ 0.0, 1.0 }, .targets = .{1.0} },
        .{ .inputs = .{ 1.0, 0.0 }, .targets = .{1.0} },
        .{ .inputs = .{ 1.0, 1.0 }, .targets = .{0.0} },
    };

    const learning_rate: f64 = 0.1;
    const epoch_count: usize = 2000;

    for (0..epoch_count) |epoch| {
        random.shuffle(Sample, &samples);
        var total_loss: f64 = 0.0;

        for (samples) |sample| {
            total_loss += try network.learn(allocator, &sample.inputs, &sample.targets, learning_rate);
        }

        if (epoch % 500 == 0 or epoch == epoch_count - 1) {
            const average_loss = total_loss / @as(f64, @floatFromInt(samples.len));
            std.debug.print("epoch {d:>4} | loss: {d:.5}\n", .{ epoch, average_loss });
        }
    }

    const test_inputs = [_][2]f64{
        .{ 0.0, 0.0 },
        .{ 0.0, 1.0 },
        .{ 1.0, 0.0 },
        .{ 1.0, 1.0 },
    };

    std.debug.print("\n", .{});
    for (test_inputs) |inputs| {
        const predictions = try network.predict(allocator, &inputs);
        defer allocator.free(predictions);
        std.debug.print("{d:.0} XOR {d:.0} = {d:.3}\n", .{ inputs[0], inputs[1], predictions[0] });
    }
}
