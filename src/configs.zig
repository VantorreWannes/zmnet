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

        const folder_index: ?usize = if (folder_option_index) |index| if (index + 1 < arguments.len) index + 1 else return error.MissingFolderDirectory else null;
        const positive_index: ?usize = if (positive_option_index) |index| if (index + 1 < arguments.len) index + 1 else return error.MissingPositiveDirectory else null;
        const negative_index: ?usize = if (negative_option_index) |index| if (index + 1 < arguments.len) index + 1 else return error.MissingNegativeDirectory else null;
        const import_index: ?usize = if (import_option_index) |index| if (index + 1 < arguments.len) index + 1 else return error.MissingImportFile else null;
        const export_index: ?usize = if (export_option_index) |index| if (index + 1 < arguments.len) index + 1 else return error.MissingExportFile else null;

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

pub const FindingConfig = struct {
    name: []u8,
    folder: std.Io.Dir,
    import: std.Io.File,

    pub fn initFromParameters(allocator: std.mem.Allocator, io: std.Io, parameters: *const Parameters) !FindingConfig {
        const cwd = std.Io.Dir.cwd();

        const name_value = try if (parameters.name) |name| name else error.MissingProgramNameArgument;
        const mode_value = try if (parameters.mode) |algorithm| algorithm else error.MissingModeArgument;

        const name = try allocator.dupe(u8, name_value);
        errdefer allocator.free(name);

        if (!std.mem.eql(u8, mode_value, "find")) return error.InvalidMode;

        const folder = try if (parameters.folder) |folder| try cwd.openDir(io, folder, .{ .iterate = true }) else error.MissingFolderDirectory;
        errdefer folder.close(io);
        const import = try if (parameters.import) |import| try cwd.openFile(io, import, .{}) else error.MissingImportFile;
        errdefer if (import) |file| file.close(io);

        return .{
            .name = name,
            .folder = folder,
            .import = import,
        };
    }

    pub fn deinit(self: *FindingConfig, allocator: std.mem.Allocator, io: std.Io) void {
        allocator.free(self.name);
        self.folder.close(io);
        self.import.close(io);
    }
};

pub const TrainingConfig = struct {
    name: []u8,
    positive: std.Io.Dir,
    negative: std.Io.Dir,
    import: ?std.Io.File,
    @"export": ?std.Io.File,

    pub fn initFromParameters(allocator: std.mem.Allocator, io: std.Io, parameters: *const Parameters) !TrainingConfig {
        const cwd = std.Io.Dir.cwd();

        const name_value = try if (parameters.name) |name| name else error.MissingProgramNameArgument;
        const mode_value = try if (parameters.mode) |algorithm| algorithm else error.MissingModeArgument;

        const name = try allocator.dupe(u8, name_value);
        errdefer allocator.free(name);

        if (!std.mem.eql(u8, mode_value, "train")) return error.InvalidMode;

        const positive = try if (parameters.positive) |positive| try cwd.openDir(io, positive, .{ .iterate = true }) else error.MissingPositiveDirectory;
        errdefer positive.close(io);
        const negative = try if (parameters.negative) |negative| try cwd.openDir(io, negative, .{ .iterate = true }) else error.MissingNegativeDirectory;
        errdefer negative.close(io);

        if (parameters.import != null and parameters.@"export" != null and std.mem.eql(u8, parameters.import orelse "", parameters.@"export" orelse "")) return error.ExportOverwritesImport;

        const import = if (parameters.import) |import| try cwd.openFile(io, import, .{}) else null;
        errdefer if (import) |file| file.close(io);
        const @"export" = if (parameters.@"export") |@"export"| try cwd.createFile(io, @"export", .{}) else null;
        errdefer if (@"export") |file| file.close(io);

        return .{ .name = name, .positive = positive, .negative = negative, .import = import, .@"export" = @"export" };
    }

    pub fn deinit(self: *TrainingConfig, allocator: std.mem.Allocator, io: std.Io) void {
        allocator.free(self.name);
        self.positive.close(io);
        self.negative.close(io);
        if (self.import) |file| file.close(io);
        if (self.@"export") |file| file.close(io);
    }
};

pub const Config = union(enum) {
    training: TrainingConfig,
    finding: FindingConfig,

    pub fn initFromParameters(allocator: std.mem.Allocator, io: std.Io, parameters: *const Parameters) !Config {
        const mode = parameters.mode orelse return error.MissingModeArgument;
        return if (std.mem.eql(u8, mode, "train"))
            .{ .training = try TrainingConfig.initFromParameters(allocator, io, parameters) }
        else if (std.mem.eql(u8, mode, "find"))
            .{ .finding = try FindingConfig.initFromParameters(allocator, io, parameters) }
        else
            return error.InvalidMode;
    }

    pub fn deinit(self: *Config, allocator: std.mem.Allocator, io: std.Io) void {
        switch (self.*) {
            .training => |*config| config.deinit(allocator, io),
            .finding => |*config| config.deinit(allocator, io),
        }
    }
};
