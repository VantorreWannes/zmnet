const std = @import("std");
const counters = @import("counters.zig");

pub const Label = enum {
    positive,
    negative,
};

pub fn LabelDataset(comptime Value: type) type {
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
