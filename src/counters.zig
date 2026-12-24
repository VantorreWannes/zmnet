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
    const WordsTable = luts.ArrayLookupTable(Hash, ?Word, slots);
    const Hasher = hashers.NumberHasher(Word, Hash, 0);

    return struct {
        const Self = @This();

        counts: CountsTable,
        words: WordsTable,

        pub fn init(allocator: std.mem.Allocator) !Self {
            var counts = try CountsTable.init(allocator);
            errdefer counts.deinit(allocator);
            counts.fill(0);
            var words = try WordsTable.init(allocator);
            errdefer words.deinit(allocator);
            words.fill(null);
            return .{ .counts = counts, .words = words };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.counts.deinit(allocator);
            self.words.deinit(allocator);
            self.* = undefined;
        }

        pub inline fn get(self: *const Self, word: Word) Count {
            const hash = Hasher.hash(word);
            const stored = self.words.get(hash) orelse return 0;
            if (stored != word) return 0;
            return self.counts.get(hash);
        }

        pub inline fn add(self: *Self, word: Word, sign: Sign) void {
            const hash = Hasher.hash(word);
            if (self.words.get(hash) != null) return;
            self.words.set(hash, word);
            self.counts.set(hash, @backingInt(sign));
        }

        pub fn reset(self: *Self) void {
            self.words.fill(null);
            self.counts.fill(0);
        }
    };
}

test "init + deinit" {
    const Counter = SignCounter(u32, f16, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);
}

test "add + get" {
    const Counter = SignCounter(u32, f16, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);
    counter.add(0, .negative);
    try std.testing.expectEqual(-1, counter.get(0));
}

test "reset" {
    const Counter = SignCounter(u32, f16, u16, 1);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);
    counter.add(0, .negative);
    counter.reset();
    try std.testing.expectEqual(0, counter.get(0));
}

test "add ignores duplicates" {
    const Counter = SignCounter(u32, f32, u16, 1024);
    var counter = try Counter.init(std.testing.allocator);
    defer counter.deinit(std.testing.allocator);

    counter.add(42, .positive);
    counter.add(42, .positive);
    try std.testing.expectEqual(@as(f32, 1.0), counter.get(42));
}