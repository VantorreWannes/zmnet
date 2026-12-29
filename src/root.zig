const std = @import("std");
const neurons = @import("neurons.zig");
const layers = @import("layers.zig");
pub const Neuron = neurons.Neuron;
pub const Activation = neurons.Activation;
pub const Layer = layers.Layer;
pub const Slope = layers.Slope;

test {
    std.testing.refAllDecls(neurons);
    std.testing.refAllDecls(layers);
}
