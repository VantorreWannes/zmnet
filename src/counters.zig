const std = @import("std");
const hashmaps = @import("hashmaps.zig");
const hashers = @import("hashers.zig");

fn isUnsignedInt(comptime Type: type) bool {
    const info = @typeInfo(Type);
    return info != .int or info.int.signedness != .unsigned;
}

pub fn WordCounter(comptime Word: type) type {
    if (isUnsignedInt(Word)) @compileError("WordCounter requires an unsigned integer Word type, got: " ++ @typeName(Word));
    if (@sizeOf(Word) == 0) @compileError("Word byte size must be more than zero");
    const CountMap = hashmaps.HashValueMap(Word, usize);

    return struct {
        const Self = @This();

        counts: CountMap,

        pub fn init(allocator: std.mem.Allocator) !Self {
            return .{
                .counts = try CountMap.init(allocator),
            };
        }

        pub fn track(self: *Self, allocator: std.mem.Allocator, word: Word) !void {
            const count = self.counts.get(word) orelse 0;
            self.counts.set(allocator, word, count + 1);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.counts.deinit(allocator);
            self.* = undefined;
        }
    };
}
