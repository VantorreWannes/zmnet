const std = @import("std");
const hashmaps = @import("hashmaps.zig");
const hashers = @import("hashers.zig");
const tokenizers = @import("tokenizers.zig");

fn isUnsignedInt(comptime Type: type) bool {
    const info = @typeInfo(Type);
    return info == .int and info.int.signedness == .unsigned;
}

pub fn FileEmbedding(comptime Word: type) type {
    if (!isUnsignedInt(Word)) @compileError("FileEmbedding requires an unsigned integer Word type, got: " ++ @typeName(Word));
    if (@sizeOf(Word) == 0) @compileError("Word byte size must be more than zero");
    const CountMap = hashmaps.HashValueMap(Word, f32);
    const Tokenizer = tokenizers.WordTokenizer(Word);

    return struct {
        const Self = @This();

        counts: CountMap,
        norm_squared: f32,

        inline fn init(allocator: std.mem.Allocator) !Self {
            return .{
                .counts = try CountMap.init(allocator),
                .norm_squared = 0,
            };
        }

        pub fn initFromSlice(allocator: std.mem.Allocator, slice: []const u8) !Self {
            var embedding = try Self.init(allocator);
            errdefer embedding.deinit(allocator);

            var tokenizer = try Tokenizer.init(slice);
            while (tokenizer.next()) |word| try embedding.track(allocator, word);
            embedding.normalize();
            return embedding;
        }

        inline fn track(self: *Self, allocator: std.mem.Allocator, word: Word) !void {
            const count = self.counts.get(word) orelse 0;
            try self.counts.set(allocator, word, count + 1);
        }

        pub inline fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.counts.deinit(allocator);
            self.* = undefined;
        }

        inline fn normalize(self: *Self) void {
            var norm_sq: f32 = 0.0;
            for (self.counts.keys, self.counts.data) |key, *count| {
                if (key == null) continue;
                const count_log = @log2(count.* + 1.0);
                count.* = count_log;
                norm_sq += count_log * count_log;
            }

            if (norm_sq == 0.0) {
                self.norm_squared = 0.0;
                return;
            }

            const scale = 1.0 / @sqrt(norm_sq);
            for (self.counts.keys, self.counts.data) |key, *count| {
                if (key == null) continue;
                count.* *= scale;
            }
            self.norm_squared = 1.0;
        }

        pub inline fn dotWith(self: Self, weights: *const CountMap) f32 {
            var total: f32 = 0.0;
            for (self.counts.keys, self.counts.data) |maybe_key, value| {
                const key = maybe_key orelse continue;
                const other_value = weights.get(key) orelse 0.0;
                total += value * other_value;
            }
            return total;
        }
    };
}
