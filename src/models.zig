const std = @import("std");

const magic = "CSKF".*;
const format_version: u32 = 1;
const io_buffer_size = 4096;

pub const LoadError = error{
    InvalidMagic,
    UnsupportedVersion,
    DimensionMismatch,
};

pub fn savePredictor(
    comptime Predictor: type,
    io: std.Io,
    path: []const u8,
    predictor: Predictor,
) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);

    var write_buffer: [io_buffer_size]u8 = undefined;
    var file_writer = file.writer(io, &write_buffer);
    const writer = &file_writer.interface;

    try writePredictor(Predictor, writer, predictor);
    try writer.flush();
}

pub fn loadPredictor(
    comptime Predictor: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !Predictor {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var read_buffer: [io_buffer_size]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    return try readPredictor(Predictor, allocator, &file_reader.interface);
}

pub fn writePredictor(comptime Predictor: type, writer: *std.Io.Writer, predictor: Predictor) !void {
    try writer.writeAll(&magic);
    try writeInt(u32, writer, format_version);
    try writeInt(u64, writer, predictor.weights.len);
    try writeFloat(writer, predictor.bias);
    try writeFloat(writer, predictor.threshold);
    for (predictor.weights) |weight| {
        try writeFloat(writer, weight);
    }
}

pub fn readPredictor(
    comptime Predictor: type,
    allocator: std.mem.Allocator,
    reader: *std.Io.Reader,
) !Predictor {
    var header_magic: [magic.len]u8 = undefined;
    try reader.readSliceAll(&header_magic);
    if (!std.mem.eql(u8, &header_magic, &magic)) return error.InvalidMagic;

    const version = try readInt(u32, reader);
    if (version != format_version) return error.UnsupportedVersion;

    var predictor = try Predictor.init(allocator);
    errdefer predictor.deinit(allocator);

    const stored_dimensions = try readInt(u64, reader);
    if (stored_dimensions != predictor.weights.len) return error.DimensionMismatch;

    predictor.bias = try readFloat(reader);
    predictor.threshold = try readFloat(reader);
    for (predictor.weights) |*weight| {
        weight.* = try readFloat(reader);
    }

    return predictor;
}

fn writeInt(comptime Int: type, writer: *std.Io.Writer, value: Int) !void {
    var bytes: [@sizeOf(Int)]u8 = undefined;
    std.mem.writeInt(Int, &bytes, value, .little);
    try writer.writeAll(&bytes);
}

fn readInt(comptime Int: type, reader: *std.Io.Reader) !Int {
    var bytes: [@sizeOf(Int)]u8 = undefined;
    try reader.readSliceAll(&bytes);
    return std.mem.readInt(Int, &bytes, .little);
}

fn writeFloat(writer: *std.Io.Writer, value: f32) !void {
    try writeInt(u32, writer, @bitCast(value));
}

fn readFloat(reader: *std.Io.Reader) !f32 {
    return @bitCast(try readInt(u32, reader));
}

test "writePredictor and readPredictor roundtrip weights and bias" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u2, 2);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 2);
    const Predictor = predictors.EmbeddingPredictor(Embedding);

    var original = try Predictor.init(allocator);
    defer original.deinit(allocator);
    original.weights[0] = 1.5;
    original.weights[1] = -2.25;
    original.bias = 0.75;

    var buffer: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try writePredictor(Predictor, &writer, original);

    var reader: std.Io.Reader = .fixed(writer.buffered());
    var loaded = try readPredictor(Predictor, allocator, &reader);
    defer loaded.deinit(allocator);

    try std.testing.expectEqual(original.bias, loaded.bias);
    try std.testing.expectEqualSlices(f32, original.weights, loaded.weights);
}

test "readPredictor rejects invalid magic, version, and dimensions" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const allocator = std.testing.allocator;
    const Counter = counters.SignCounter(u32, f32, u1, 1);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 1);
    const Predictor = predictors.EmbeddingPredictor(Embedding);

    var bad_magic: std.Io.Reader = .fixed("XXXX");
    try std.testing.expectError(error.InvalidMagic, readPredictor(Predictor, allocator, &bad_magic));

    var version_buffer: [16]u8 = undefined;
    var version_writer: std.Io.Writer = .fixed(&version_buffer);
    try version_writer.writeAll(&magic);
    try writeInt(u32, &version_writer, format_version + 1);
    var bad_version: std.Io.Reader = .fixed(version_writer.buffered());
    try std.testing.expectError(error.UnsupportedVersion, readPredictor(Predictor, allocator, &bad_version));

    var dim_buffer: [32]u8 = undefined;
    var dim_writer: std.Io.Writer = .fixed(&dim_buffer);
    try dim_writer.writeAll(&magic);
    try writeInt(u32, &dim_writer, format_version);
    try writeInt(u64, &dim_writer, 4);
    var bad_dims: std.Io.Reader = .fixed(dim_writer.buffered());
    try std.testing.expectError(error.DimensionMismatch, readPredictor(Predictor, allocator, &bad_dims));
}

test "savePredictor and loadPredictor roundtrip through a file" {
    const counters = @import("counters.zig");
    const embedders = @import("embedders.zig");
    const predictors = @import("predictors.zig");

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const Counter = counters.SignCounter(u32, f32, u2, 2);
    const Embedding = embedders.TokenEmbedding(u32, Counter, f32, 2);
    const Predictor = predictors.EmbeddingPredictor(Embedding);

    var temporary = std.testing.tmpDir(.{});
    defer temporary.cleanup();

    const dir_path = try temporary.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);

    const model_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, "model.cskf" });
    defer allocator.free(model_path);

    var original = try Predictor.init(allocator);
    defer original.deinit(allocator);
    original.weights[0] = 3.0;
    original.weights[1] = -0.5;
    original.bias = -1.25;
    original.threshold = 0.42;

    try savePredictor(Predictor, io, model_path, original);

    var loaded = try loadPredictor(Predictor, allocator, io, model_path);
    defer loaded.deinit(allocator);

    try std.testing.expectEqual(original.threshold, loaded.threshold);
    try std.testing.expectEqual(original.bias, loaded.bias);
    try std.testing.expectEqualSlices(f32, original.weights, loaded.weights);
}
