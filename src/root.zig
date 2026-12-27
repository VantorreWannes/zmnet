const std = @import("std");
const hashers = @import("hashers.zig");
const hashmaps = @import("hashmaps.zig");
const tokenizers = @import("tokenizers.zig");
const embeddings = @import("embeddings.zig");
const models = @import("models.zig");
const datasets = @import("datasets.zig");

test {
    std.testing.refAllDecls(hashers);
    std.testing.refAllDecls(hashmaps);
    std.testing.refAllDecls(tokenizers);
    std.testing.refAllDecls(embeddings);
    std.testing.refAllDecls(models);
    std.testing.refAllDecls(datasets);
}
