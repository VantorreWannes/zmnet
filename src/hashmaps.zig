const std = @import("std");
const hashers = @import("hashers.zig");

pub fn HashValueMap(comptime Hash: type, comptime Value: type) type {
    const info = @typeInfo(Hash);
    if (info != .int or info.int.signedness != .unsigned)
        @compileError("HashValueMap requires an unsigned integer key type, got: " ++ @typeName(Hash));
    if (@bitSizeOf(Hash) == 0) @compileError("Hash bit size must be more than zero");
    const Hasher = hashers.NumberHasher(Hash, usize, 0);

    return struct {
        const Self = @This();

        keys: []?Hash,
        data: []Value,
        count: usize,

        pub fn init(allocator: std.mem.Allocator) !Self {
            return try Self.initWithCapacity(allocator, 0);
        }

        pub fn initWithCapacity(allocator: std.mem.Allocator, capacity: usize) !Self {
            const keys = try allocator.alloc(?Hash, capacity);
            @memset(keys, null);
            errdefer allocator.free(keys);
            const data = try allocator.alloc(Value, capacity);
            return .{ .keys = keys, .data = data, .count = 0 };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.keys);
            allocator.free(self.data);
            self.* = undefined;
        }

        inline fn shouldGrow(self: *const Self) bool {
            return (self.count + 1) * 4 > self.keys.len * 3;
        }

        inline fn slotFor(keys: []?Hash, hash: Hash) usize {
            var index = Hasher.hash(hash) % keys.len;
            while (keys[index] != null and keys[index] != hash)
                index = (index +% 1) % keys.len;
            return index;
        }

        fn grow(self: *Self, allocator: std.mem.Allocator) !void {
            const new_len = @max(self.keys.len, 1) * 2;

            var new_keys = try allocator.alloc(?Hash, new_len);
            errdefer allocator.free(new_keys);
            var new_data = try allocator.alloc(Value, new_len);
            errdefer allocator.free(new_data);

            @memset(new_keys, null);

            for (self.keys, self.data) |maybe_hash, value| {
                if (maybe_hash) |hash| {
                    const index = slotFor(new_keys, hash);
                    new_keys[index] = hash;
                    new_data[index] = value;
                }
            }

            allocator.free(self.keys);
            allocator.free(self.data);
            self.keys = new_keys;
            self.data = new_data;
        }

        pub fn set(self: *Self, allocator: std.mem.Allocator, hash: Hash, value: Value) !void {
            if (self.shouldGrow()) try self.grow(allocator);
            std.debug.assert(self.keys.len > 0);

            const index = slotFor(self.keys, hash);
            if (self.keys[index] == null) self.count += 1;
            self.keys[index] = hash;
            self.data[index] = value;
        }

        pub fn contains(self: *const Self, hash: Hash) bool {
            if (self.keys.len == 0) return false;
            const index = slotFor(self.keys, hash);
            return self.keys[index] != null;
        }

        pub fn get(self: *const Self, hash: Hash) ?Value {
            if (self.keys.len == 0) return null;
            const index = slotFor(self.keys, hash);
            if (self.keys[index] == null) return null;
            return self.data[index];
        }
    };
}

const testing = std.testing;

test "empty map" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    try testing.expectEqual(0, map.count);
    try testing.expect(!map.contains(1));
    try testing.expect(map.get(1) == null);
}

test "set and get" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    try map.set(testing.allocator, 7, 700);

    try testing.expectEqual(1, map.count);
    try testing.expect(map.contains(7));
    try testing.expectEqual(700, map.get(7).?);
    try testing.expect(map.get(8) == null);
}

test "set overwrites existing key without changing count" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    try map.set(testing.allocator, 7, 700);
    try map.set(testing.allocator, 7, 701);

    try testing.expectEqual(701, map.get(7).?);
    try testing.expectEqual(1, map.count);
}

test "key 0 is valid" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    try testing.expect(!map.contains(0));
    try map.set(testing.allocator, 0, 123);
    try testing.expect(map.contains(0));
    try testing.expectEqual(123, map.get(0).?);
}

test "many inserts survive multiple grows" {
    var map = try HashValueMap(u32, u64).init(testing.allocator);
    defer map.deinit(testing.allocator);

    for (0..100) |i| {
        try map.set(testing.allocator, @intCast(i), @as(u64, i) * 3);
    }

    try testing.expectEqual(100, map.count);
    for (0..100) |i| {
        try testing.expectEqual(@as(u64, i) * 3, map.get(@intCast(i)).?);
    }
    try testing.expect(!map.contains(100));
}

test "colliding keys coexist" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    try map.set(testing.allocator, 0, 10);
    try map.set(testing.allocator, 1, 20);
    try map.set(testing.allocator, 2, 30);
    try map.set(testing.allocator, 8, 80);

    try testing.expectEqual(10, map.get(0).?);
    try testing.expectEqual(80, map.get(8).?);
}

test "overwrite after growth keeps neighbours intact" {
    var map = try HashValueMap(u32, u32).init(testing.allocator);
    defer map.deinit(testing.allocator);

    for (0..50) |i| try map.set(testing.allocator, @intCast(i), @intCast(i));

    try map.set(testing.allocator, 25, 9999);

    try testing.expectEqual(9999, map.get(25).?);
    try testing.expectEqual(50, map.count);
    try testing.expectEqual(24, map.get(24).?);
    try testing.expectEqual(26, map.get(26).?);
}
