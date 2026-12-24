const std = @import("std");

const luts = @import("luts.zig");
const hashers = @import("hashers.zig");
const counters = @import("counters.zig");

pub fn TokenEmbedding(comptime Token: type, comptime SignCounter: type, comptime Weight: type, comptime dimensions: usize) type {
    const TokenHasher = hashers.NumberHasher(Token, u1, 1);
    const Sign = counters.Sign;

    return struct {
        const Self = @This();

        weights: []Weight,

        pub fn init(allocator: std.mem.Allocator, tokens: []const Token) !Self {
            var counter = try SignCounter.init(allocator);
            defer counter.deinit(allocator);

            for (tokens) |token| {
                const hash = TokenHasher.hash(token);
                const sign = Sign.fromBoolean(hash == 1);
                counter.add(token, sign);
            }

            const weights = try allocator.alloc(Weight, dimensions + 1);
            errdefer allocator.free(weights);

            const norm_sq = sumOfSquares(counter.counts.table);
            const factor = if (norm_sq > 0.0) 1.0 / @sqrt(norm_sq) else 0.0;
            for (0..dimensions) |dimension| weights[dimension] = counter.counts.table[dimension] * factor;
            weights[dimensions] = 1.0;

            return .{ .weights = weights };
        }

        pub fn initEmpty(allocator: std.mem.Allocator) !Self {
            const weights = try allocator.alloc(Weight, dimensions + 1);
            errdefer allocator.free(weights);
            @memset(weights, 0);
            return .{ .weights = weights };
        }

        pub fn dotProduct(self: Self, other: Self) Weight {
            var total: Weight = 0;
            for (self.weights, other.weights) |self_value, other_value| total += self_value * other_value;
            return total;
        }

        fn sumOfSquares(values: []const Weight) Weight {
            var total: Weight = 0.0;
            for (values) |value| total += value * value;
            return total;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }
    };
}

test "init + deinit" {
    const SignCounter = counters.SignCounter(u32, f32, u16, 1024);
    const Embedding = TokenEmbedding(u32, SignCounter, f32, 1024);
    const tokens: [1024]u32 = @splat(0);
    var embedding = try Embedding.init(std.testing.allocator, &tokens);
    defer embedding.deinit(std.testing.allocator);
}

test "empty tokens do not produce NaN" {
    const Counter = counters.SignCounter(u32, f32, u16, 1024);
    const Embedding = TokenEmbedding(u32, Counter, f32, 1024);

    var embedding = try Embedding.init(std.testing.allocator, &.{});
    defer embedding.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(f32, 1.0), embedding.dotProduct(embedding));
}
