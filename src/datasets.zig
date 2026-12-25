const std = @import("std");
const counters = @import("counters.zig");

pub fn SignDataset(comptime Value: type) type {
    return struct {
        const Self = @This();

        pub const Entry = struct {
            value: Value,
            sign: counters.Sign,
        };

        entries: std.ArrayList(Entry),

        pub fn init() Self {
            return .{ .entries = .empty };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.entries.deinit(allocator);
            self.* = undefined;
        }

        pub fn append(self: *Self, allocator: std.mem.Allocator, value: Value, sign: counters.Sign) !void {
            try self.entries.append(allocator, .{ .value = value, .sign = sign });
        }

        pub fn split(self: Self, allocator: std.mem.Allocator, rng: std.Random, train_percent: u8) ![2]Self {
            var train_set = Self.init();
            errdefer train_set.deinit(allocator);
            var eval_set = Self.init();
            errdefer eval_set.deinit(allocator);

            for (self.entries.items) |entry| {
                const target = if (rng.uintLessThan(u8, 100) < train_percent) &train_set else &eval_set;
                try target.entries.append(allocator, entry);
            }

            return .{ train_set, eval_set };
        }
    };
}

test "SignDataset init and deinit" {
    var dataset = SignDataset(u32).init();
    defer dataset.deinit(std.testing.allocator);
}

test "SignDataset append stores value and sign" {
    const allocator = std.testing.allocator;
    var dataset = SignDataset(u32).init();
    defer dataset.deinit(allocator);

    try dataset.append(allocator, 42, .positive);
    try dataset.append(allocator, 99, .negative);

    try std.testing.expectEqual(@as(usize, 2), dataset.entries.items.len);
    try std.testing.expectEqual(@as(u32, 42), dataset.entries.items[0].value);
    try std.testing.expectEqual(counters.Sign.positive, dataset.entries.items[0].sign);
    try std.testing.expectEqual(@as(u32, 99), dataset.entries.items[1].value);
    try std.testing.expectEqual(counters.Sign.negative, dataset.entries.items[1].sign);
}

test "SignDataset split partitions all entries" {
    const allocator = std.testing.allocator;
    var dataset = SignDataset(u32).init();
    defer dataset.deinit(allocator);

    for (0..20) |index| {
        const sign: counters.Sign = if (index % 2 == 0) .positive else .negative;
        try dataset.append(allocator, @intCast(index), sign);
    }

    var prng = std.Random.DefaultPrng.init(0);
    var split_datasets = try dataset.split(allocator, prng.random(), 80);
    defer split_datasets[0].deinit(allocator);
    defer split_datasets[1].deinit(allocator);

    const training_count = split_datasets[0].entries.items.len;
    const evaluation_count = split_datasets[1].entries.items.len;

    try std.testing.expectEqual(@as(usize, 20), training_count + evaluation_count);
    try std.testing.expect(training_count > 0);
    try std.testing.expect(evaluation_count > 0);
}
