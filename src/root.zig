const std = @import("std");
const hashers = @import("hashers.zig");
const hashmaps = @import("hashmaps.zig");
const tokenizers = @import("tokenizers.zig");
const embeddings = @import("embeddings.zig");
const models = @import("models.zig");
const datasets = @import("datasets.zig");
const configs = @import("configs.zig");

pub const epochs = 5;
pub const Word = u16;
pub const Embedding = embeddings.FileEmbedding(Word);
pub const Scorer = models.ScoringModel(Word);
pub const Dataset = datasets.ValueDataset([]const u8);
pub const Entry = Dataset.Entry;
pub const Label = datasets.Label;
pub const Parameters = configs.Parameters;
pub const Config = configs.Config;
pub const TrainingConfig = configs.TrainingConfig;
pub const FindingConfig = configs.FindingConfig;

test {
    std.testing.refAllDecls(hashers);
    std.testing.refAllDecls(hashmaps);
    std.testing.refAllDecls(tokenizers);
    std.testing.refAllDecls(embeddings);
    std.testing.refAllDecls(models);
    std.testing.refAllDecls(datasets);
    std.testing.refAllDecls(configs);
}
