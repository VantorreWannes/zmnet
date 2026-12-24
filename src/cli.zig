const std = @import("std");

pub const ClassConfig = struct {
    label: []const u8,
    folder: []const u8,
};

pub const TrainConfig = struct {
    negative: ClassConfig,
    positive: ClassConfig,
    import_path: ?[]const u8 = null,
    export_path: ?[]const u8 = null,
};

pub const ScoreConfig = struct {
    import_path: []const u8,
    folder: []const u8,
    negative_label: []const u8 = "negative",
    positive_label: []const u8 = "positive",
};

pub const Command = union(enum) {
    train: TrainConfig,
    score: ScoreConfig,
};

pub const ParseError = error{
    MissingSubcommand,
    UnknownSubcommand,
    UnknownFlag,
    UnexpectedArgument,
    MissingFlagValue,
    MissingRequiredFlag,
};

pub fn parse(args: []const []const u8) ParseError!Command {
    if (args.len == 0) return error.MissingSubcommand;

    const subcommand = args[0];
    const rest = args[1..];

    if (std.mem.eql(u8, subcommand, "train")) return .{ .train = try parseTrain(rest) };
    if (std.mem.eql(u8, subcommand, "score")) return .{ .score = try parseScore(rest) };
    return error.UnknownSubcommand;
}

fn parseTrain(args: []const []const u8) ParseError!TrainConfig {
    var negative: ?ClassConfig = null;
    var positive: ?ClassConfig = null;
    var import_path: ?[]const u8 = null;
    var export_path: ?[]const u8 = null;

    var index: usize = 0;
    while (index < args.len) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--negative")) {
            if (index + 2 >= args.len) return error.MissingFlagValue;
            negative = .{ .label = args[index + 1], .folder = args[index + 2] };
            index += 3;
        } else if (std.mem.eql(u8, arg, "--positive")) {
            if (index + 2 >= args.len) return error.MissingFlagValue;
            positive = .{ .label = args[index + 1], .folder = args[index + 2] };
            index += 3;
        } else if (std.mem.eql(u8, arg, "--import")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            import_path = args[index + 1];
            index += 2;
        } else if (std.mem.eql(u8, arg, "--export")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            export_path = args[index + 1];
            index += 2;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.UnknownFlag;
        } else {
            return error.UnexpectedArgument;
        }
    }

    return .{
        .negative = negative orelse return error.MissingRequiredFlag,
        .positive = positive orelse return error.MissingRequiredFlag,
        .import_path = import_path,
        .export_path = export_path,
    };
}

fn parseScore(args: []const []const u8) ParseError!ScoreConfig {
    var import_path: ?[]const u8 = null;
    var folder: ?[]const u8 = null;
    var negative_label: []const u8 = "negative";
    var positive_label: []const u8 = "positive";

    var index: usize = 0;
    while (index < args.len) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--import")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            import_path = args[index + 1];
            index += 2;
        } else if (std.mem.eql(u8, arg, "--folder")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            folder = args[index + 1];
            index += 2;
        } else if (std.mem.eql(u8, arg, "--negative")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            negative_label = args[index + 1];
            index += 2;
        } else if (std.mem.eql(u8, arg, "--positive")) {
            if (index + 1 >= args.len) return error.MissingFlagValue;
            positive_label = args[index + 1];
            index += 2;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.UnknownFlag;
        } else {
            return error.UnexpectedArgument;
        }
    }

    return .{
        .import_path = import_path orelse return error.MissingRequiredFlag,
        .folder = folder orelse return error.MissingRequiredFlag,
        .negative_label = negative_label,
        .positive_label = positive_label,
    };
}

pub fn printUsage(writer: anytype, program_name: []const u8) !void {
    try writer.print(
        \\usage:
        \\  {s} train --negative <label> <folder> --positive <label> <folder> [--import <file>] [--export <file>]
        \\  {s} score --import <file> --folder <folder> [--negative <label>] [--positive <label>]
        \\
    , .{ program_name, program_name });
}

test "parse rejects missing or unknown subcommand" {
    try std.testing.expectError(error.MissingSubcommand, parse(&.{}));
    try std.testing.expectError(error.UnknownSubcommand, parse(&.{"unknown"}));
}

test "parse parses train command with required and optional flags" {
    const command = try parse(&.{
        "train",
        "--negative",
        "clean",
        "./clean",
        "--positive",
        "bad",
        "./bad",
        "--export",
        "model.cskf",
    });

    try std.testing.expectEqualStrings("clean", command.train.negative.label);
    try std.testing.expectEqualStrings("./clean", command.train.negative.folder);
    try std.testing.expectEqualStrings("bad", command.train.positive.label);
    try std.testing.expectEqualStrings("./bad", command.train.positive.folder);
    try std.testing.expectEqualStrings("model.cskf", command.train.export_path.?);
    try std.testing.expect(command.train.import_path == null);
}

test "parse rejects train missing required class" {
    try std.testing.expectError(
        error.MissingRequiredFlag,
        parse(&.{ "train", "--negative", "clean", "./clean" }),
    );
}

test "parse parses score command with defaults" {
    const command = try parse(&.{ "score", "--import", "model.cskf", "--folder", "./inbox" });

    try std.testing.expectEqualStrings("model.cskf", command.score.import_path);
    try std.testing.expectEqualStrings("./inbox", command.score.folder);
    try std.testing.expectEqualStrings("negative", command.score.negative_label);
    try std.testing.expectEqualStrings("positive", command.score.positive_label);
}

test "parse rejects flags from wrong subcommand" {
    try std.testing.expectError(
        error.UnknownFlag,
        parse(&.{ "train", "--folder", "./inbox" }),
    );
}