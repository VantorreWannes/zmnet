const std = @import("std");
const hashmaps = @import("hashmaps.zig");

test {
    std.testing.refAllDecls(hashmaps);
}
