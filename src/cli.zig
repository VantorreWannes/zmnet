const std = @import("std");

pub const TrainConfig = struct {
    positive_folder: []const u8,
    negative_folder: []const u8,
    model_path: []const u8,
};

pub const Target = union(enum) {
    stdin,
    path: []const u8,
};

pub const FindConfig = struct {
    target: Target,
    model_path: []const u8,
};

pub const Command = union(enum) {
    train: TrainConfig,
    find: FindConfig,
};

pub const ParseError = error{
    MissingSubcommand,
    UnknownSubcommand,
    UnknownFlag,
    UnexpectedArgument,
    MissingFlagValue,
    MissingRequiredFlag,
    MissingRequiredArgument,
};

const ArgumentReader = struct {
    args: []const []const u8,
    index: usize = 0,

    fn next(self: *ArgumentReader) ?[]const u8 {
        if (self.index >= self.args.len) return null;
        const value = self.args[self.index];
        self.index += 1;
        return value;
    }

    fn takeValue(self: *ArgumentReader) ParseError![]const u8 {
        return self.next() orelse error.MissingFlagValue;
    }
};

pub fn parse(args: []const []const u8) ParseError!Command {
    var reader = ArgumentReader{ .args = args };
    const subcommand = reader.next() orelse return error.MissingSubcommand;
    const rest = args[reader.index..];

    if (std.mem.eql(u8, subcommand, "train")) return .{ .train = try parseTrain(rest) };
    if (std.mem.eql(u8, subcommand, "find")) return .{ .find = try parseFind(rest) };
    return error.UnknownSubcommand;
}

fn parseTrain(args: []const []const u8) ParseError!TrainConfig {
    var reader = ArgumentReader{ .args = args };
    var positive_folder: ?[]const u8 = null;
    var negative_folder: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;

    while (reader.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = try reader.takeValue();
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.UnknownFlag;
        } else if (positive_folder == null) {
            positive_folder = arg;
        } else if (negative_folder == null) {
            negative_folder = arg;
        } else {
            return error.UnexpectedArgument;
        }
    }

    return .{
        .positive_folder = positive_folder orelse return error.MissingRequiredArgument,
        .negative_folder = negative_folder orelse return error.MissingRequiredArgument,
        .model_path = model_path orelse return error.MissingRequiredFlag,
    };
}

fn parseFind(args: []const []const u8) ParseError!FindConfig {
    var reader = ArgumentReader{ .args = args };
    var target: ?Target = null;
    var model_path: ?[]const u8 = null;

    while (reader.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = try reader.takeValue();
        } else if (std.mem.eql(u8, arg, "-")) {
            if (target != null) return error.UnexpectedArgument;
            target = .stdin;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.UnknownFlag;
        } else if (target == null) {
            target = .{ .path = arg };
        } else {
            return error.UnexpectedArgument;
        }
    }

    return .{
        .target = target orelse return error.MissingRequiredArgument,
        .model_path = model_path orelse return error.MissingRequiredFlag,
    };
}

pub fn printUsage(writer: anytype, program_name: []const u8) !void {
    try writer.print(
        \\usage:
        \\  {s} train <positive_dir> <negative_dir> --model <file>
        \\  {s} find <path | -> --model <file>
        \\
    , .{ program_name, program_name });
}

test "parse rejects missing or unknown subcommand" {
    try std.testing.expectError(error.MissingSubcommand, parse(&.{}));
    try std.testing.expectError(error.UnknownSubcommand, parse(&.{"unknown"}));
}

test "parse parses train command with positional folders and model flag" {
    const command = try parse(&.{
        "train",
        "./bad",
        "./clean",
        "--model",
        "model.zmn",
    });

    try std.testing.expectEqualStrings("./bad", command.train.positive_folder);
    try std.testing.expectEqualStrings("./clean", command.train.negative_folder);
    try std.testing.expectEqualStrings("model.zmn", command.train.model_path);
}

test "parse parses find command with path and stdin" {
    const with_path = try parse(&.{ "find", "./inbox", "--model", "model.zmn" });
    try std.testing.expectEqualStrings("./inbox", with_path.find.target.path);
    try std.testing.expectEqualStrings("model.zmn", with_path.find.model_path);

    const with_stdin = try parse(&.{ "find", "--model", "model.zmn", "-" });
    try std.testing.expectEqual(Target.stdin, with_stdin.find.target);
    try std.testing.expectEqualStrings("model.zmn", with_stdin.find.model_path);
}

test "parse rejects missing required arguments and flags" {
    try std.testing.expectError(
        error.MissingRequiredArgument,
        parse(&.{ "train", "./bad", "--model", "model.zmn" }),
    );
    try std.testing.expectError(
        error.MissingRequiredFlag,
        parse(&.{ "train", "./bad", "./clean" }),
    );
    try std.testing.expectError(
        error.MissingRequiredArgument,
        parse(&.{ "find", "--model", "model.zmn" }),
    );
    try std.testing.expectError(
        error.MissingRequiredFlag,
        parse(&.{ "find", "-" }),
    );
}
