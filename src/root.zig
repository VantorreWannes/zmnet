const std = @import("std");
const hashmaps = @import("hashmaps.zig");
const tokenizers = @import("tokenizers.zig");
const counters = @import("counters.zig");
const hashers = @import("hashers.zig");

test {
    std.testing.refAllDecls(hashmaps);
    std.testing.refAllDecls(tokenizers);
    std.testing.refAllDecls(counters);
    std.testing.refAllDecls(hashers);
}
