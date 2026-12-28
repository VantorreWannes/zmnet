const std = @import("std");

pub const Parameters = struct {
    name: ?[]u8,
    mode: ?[]u8,
    folder: ?[]u8,
    positive: ?[]u8,
    negative: ?[]u8,
    import: ?[]u8,
    @"export": ?[]u8,

    fn findOption(arguments: []const [:0]const u8, flag: []const u8) ?usize {
        for (arguments, 0..) |arg, i| {
            if (std.mem.eql(u8, arg, flag)) return i;
        }
        return null;
    }

    pub fn init(allocator: std.mem.Allocator, args: std.process.Args) !Parameters {
        const arguments = try args.toSlice(allocator);

        const name_index: ?usize = if (arguments.len > 0) 0 else null;
        const mode_index: ?usize = if (arguments.len > 1) 1 else null;

        const folder_option_index: ?usize = findOption(arguments, "--folder");
        const positive_option_index: ?usize = findOption(arguments, "--positive");
        const negative_option_index: ?usize = findOption(arguments, "--negative");
        const import_option_index: ?usize = findOption(arguments, "--import");
        const export_option_index: ?usize = findOption(arguments, "--export");

        const folder_index: ?usize = if (folder_option_index) |index| if (index + 1 < arguments.len) index + 1 else null else null;
        const positive_index: ?usize = if (positive_option_index) |index| if (index + 1 < arguments.len) index + 1 else null else null;
        const negative_index: ?usize = if (negative_option_index) |index| if (index + 1 < arguments.len) index + 1 else null else null;
        const import_index: ?usize = if (import_option_index) |index| if (index + 1 < arguments.len) index + 1 else null else null;
        const export_index: ?usize = if (export_option_index) |index| if (index + 1 < arguments.len) index + 1 else null else null;

        const name = if (name_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (name) |value| allocator.free(value);
        const mode = if (mode_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (mode) |value| allocator.free(value);
        const folder = if (folder_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (folder) |value| allocator.free(value);
        const positive = if (positive_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (positive) |value| allocator.free(value);
        const negative = if (negative_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (negative) |value| allocator.free(value);
        const import = if (import_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (import) |value| allocator.free(value);
        const @"export" = if (export_index) |index| try allocator.dupe(u8, arguments[index]) else null;
        errdefer if (@"export") |value| allocator.free(value);

        return Parameters{
            .name = name,
            .mode = mode,
            .folder = folder,
            .positive = positive,
            .negative = negative,
            .import = import,
            .@"export" = @"export",
        };
    }

    pub fn deinit(self: *Parameters, allocator: std.mem.Allocator) void {
        if (self.name) |value| allocator.free(value);
        if (self.mode) |value| allocator.free(value);
        if (self.folder) |value| allocator.free(value);
        if (self.positive) |value| allocator.free(value);
        if (self.negative) |value| allocator.free(value);
        if (self.import) |value| allocator.free(value);
        if (self.@"export") |value| allocator.free(value);
    }
};