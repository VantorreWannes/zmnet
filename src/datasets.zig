const std = @import("std");

pub const Label = enum {
    positive,
    negative,

    pub inline fn fromBool(boolean: bool) Label {
        return switch (boolean) {
            true => .positive,
            false => .negative,
        };
    }

    pub inline fn toFloat(self: Label) f32 {
        return switch (self) {
            .positive => 1.0,
            .negative => -1.0,
        };
    }
};

pub fn ValueDataset(comptime Value: type) type {
    return struct {
        const Self = @This();

        pub const Entry = struct {
            value: Value,
            label: Label,
        };

        entries: std.ArrayList(Entry),

        pub fn init() Self {
            return .{ .entries = .empty };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.entries.deinit(allocator);
            self.* = undefined;
        }

        pub fn append(self: *Self, allocator: std.mem.Allocator, value: Value, label: Label) !void {
            try self.entries.append(allocator, .{ .value = value, .label = label });
        }

        pub fn shuffle(self: *Self, random: std.Random) void {
            random.shuffle(Entry, self.entries.items);
        }

        pub fn items(self: *const Self) []const Entry {
            return self.entries.items;
        }

        pub fn split(self: Self, allocator: std.mem.Allocator, random: std.Random, train_percent: u8) ![2]Self {
            var training_dataset = Self.init();
            errdefer training_dataset.deinit(allocator);
            var test_dataset = Self.init();
            errdefer test_dataset.deinit(allocator);

            for (self.entries.items) |entry| {
                const is_training_data = random.uintLessThan(u8, 100) < train_percent;
                const target = if (is_training_data) &training_dataset else &test_dataset;
                try target.entries.append(allocator, entry);
            }

            return .{ training_dataset, test_dataset };
        }
    };
}
