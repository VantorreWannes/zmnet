const std = @import("std");
const hashmaps = @import("hashmaps.zig");
const tokenizers = @import("tokenizers.zig");

test {
    std.testing.refAllDecls(hashmaps);
    std.testing.refAllDecls(tokenizers);
}
