const std = @import("std");

const hashers = @import("hashers.zig");
const counters = @import("counters.zig");
const tokenizers = @import("tokenizers.zig");

const read_buffer_size = 4096;

pub fn TokenEmbedding(comptime Token: type, comptime SignCounter: type, comptime Weight: type, comptime dimensions: usize) type {
    const TokenHasher = hashers.NumberHasher(Token, u1, 1);
    const Stream = tokenizers.WordTokenizer(Token).Stream;
    const Sign = counters.Sign;

    return struct {
        const Self = @This();
        pub const Element = Weight;
        pub const size = dimensions;

        weights: []Weight,
        norm_sq: f32,

        pub fn init(allocator: std.mem.Allocator, reader: *std.Io.Reader) !Self {
            var counter = try SignCounter.init(allocator);
            defer counter.deinit(allocator);

            const weights = try allocator.alloc(Weight, dimensions);
            errdefer allocator.free(weights);

            return try initFromReaderInto(weights, &counter, reader);
        }

        pub fn initFromReaderInto(weights: []Weight, counter: *SignCounter, reader: *std.Io.Reader) !Self {
            std.debug.assert(weights.len == dimensions);
            counter.reset();

            try countTokensFromReader(counter, reader);
            const norm_sq = compressCounts(counter);
            writeNormalizedWeights(weights, counter, norm_sq);

            return .{
                .weights = weights,
                .norm_sq = if (norm_sq > 0.0) 1.0 else 0.0,
            };
        }

        pub fn initEmpty(allocator: std.mem.Allocator) !Self {
            const weights = try allocator.alloc(Weight, dimensions);
            @memset(weights, 0);
            return .{
                .weights = weights,
                .norm_sq = 0.0,
            };
        }

        pub fn dotWith(self: Self, dense: []const f32) f32 {
            var total: f32 = 0.0;
            for (self.weights, dense) |weight, value| {
                total += @as(f32, @floatCast(weight)) * value;
            }
            return total;
        }

        pub fn dotProduct(self: Self, other: Self) f32 {
            var total: f32 = 0.0;
            for (self.weights, other.weights) |left, right| {
                total += @as(f32, @floatCast(left)) * @as(f32, @floatCast(right));
            }
            return total;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.weights);
            self.* = undefined;
        }

        fn countTokensFromReader(counter: *SignCounter, reader: *std.Io.Reader) !void {
            var stream = Stream{};
            var buffer: [read_buffer_size]u8 = undefined;

            while (true) {
                const count = try reader.readSliceShort(&buffer);
                if (count == 0) break;

                for (buffer[0..count]) |byte| {
                    if (stream.push(byte)) |token| {
                        const sign = Sign.fromBoolean(TokenHasher.hash(token) == 1);
                        counter.add(token, sign);
                    }
                }
            }
        }

        fn compressCounts(counter: *SignCounter) f32 {
            var norm_sq: f32 = 0.0;
            for (counter.values()[0..dimensions]) |*slot| {
                const raw: f32 = @floatCast(slot.*);
                if (raw == 0.0) continue;
                const compressed = std.math.copysign(@log2(@abs(raw) + 1.0), raw);
                norm_sq += compressed * compressed;
                slot.* = @floatCast(compressed);
            }
            return norm_sq;
        }
        
        fn writeNormalizedWeights(weights: []Weight, counter: *const SignCounter, norm_sq: f32) void {
            @memset(weights, 0);
            if (norm_sq == 0.0) return;
            const scale: f32 = 1.0 / @sqrt(norm_sq);
            for (weights, counter.constValues()[0..dimensions]) |*weight, slot| {
                if (slot == 0) continue;
                const compressed: f32 = @floatCast(slot);
                weight.* = @floatCast(compressed * scale);
            }
        }
    };
}

test "init + deinit" {
    const Counter = counters.SignCounter(u32, f32, u16, 1024);
    const Embedding = TokenEmbedding(u32, Counter, f16, 1024);

    const bytes: [256]u8 = @splat(0);
    var reader: std.Io.Reader = .fixed(&bytes);
    var embedding = try Embedding.init(std.testing.allocator, &reader);
    defer embedding.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(f32, 1.0), embedding.norm_sq);
}

test "empty tokens do not produce NaN" {
    const Counter = counters.SignCounter(u32, f32, u16, 1024);
    const Embedding = TokenEmbedding(u32, Counter, f16, 1024);

    var reader: std.Io.Reader = .fixed(&.{});
    var embedding = try Embedding.init(std.testing.allocator, &reader);
    defer embedding.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(f32, 0.0), embedding.dotProduct(embedding));
}
