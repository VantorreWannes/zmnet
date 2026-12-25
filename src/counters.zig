const std = @import("std");

const luts = @import("luts.zig");
const hashers = @import("hashers.zig");

pub const Sign = enum(i2) {
    positive = 1,
    negative = -1,

    pub fn fromBoolean(boolean: bool) Sign {
        return switch (boolean) {
            true => .positive,
            false => .negative,
        };
    }
};

pub fn SignCounter(comptime Word: type, comptime Count: type, comptime Hash: type, comptime slots: usize) type {
    const CountsTable = luts.ArrayLookupTable(Hash, Count, slots);
    const Hasher = hashers.NumberHasher(Word, Hash, 0);

    return struct {
        const Self = @This();

        counts: CountsTable,

        pub fn init(allocator: std.mem.Allocator) !Self {
            var counts = try CountsTable.init(allocator);
            counts.fill(0);
            return .{ .counts = counts };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.counts.deinit(allocator);
            self.* = undefined;
        }

        pub inline fn get(self: *const Self, word: Word) Count {
            return self.counts.get(Hasher.hash(word));
        }

        pub inline fn add(self: *Self, word: Word, sign: Sign) void {
            const hash = Hasher.hash(word);
            self.counts.set(hash, self.counts.get(hash) + @backingInt(sign));
        }

        pub fn values(self: *Self) []Count {
            return self.counts.values();
        }

        pub fn constValues(self: *const Self) []const Count {
            return self.counts.constValues();
        }

        pub fn reset(self: *Self) void {
            self.counts.fill(0);
        }
    };
}

test "init + deinit" {
    const Counter = SignCounter(u32, f16, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);
}

test "add + get accumulates counts" {
    const Counter = SignCounter(u32, f32, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);

    counter.add(0, .negative);
    counter.add(0, .negative);
    try std.testing.expectEqual(@as(f32, -2.0), counter.get(0));
}

test "reset clears counts" {
    const Counter = SignCounter(u32, f16, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);

    counter.add(0, .negative);
    counter.reset();
    try std.testing.expectEqual(@as(f16, 0), counter.get(0));
}
