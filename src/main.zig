const std = @import("std");
const lib = @import("zmnet");

const dimensions = 8192;
const Fingerprint = lib.FingerprintId(dimensions);
const Encoder = Fingerprint.ByteEncoder;
const Accumulator = Fingerprint.Accumulator;

const Label = enum {
    negative,
    positive,
};

const Class = struct {
    label: []const u8,
    folder: []const u8,
};

const Sample = struct {
    fingerprint: Fingerprint,
    label: Label,

    pub fn init(fingerprint: Fingerprint, label: Label) Sample {
        return .{ .fingerprint = fingerprint, .label = label };
    }
};

const Dataset = struct {
    train: std.ArrayList(Sample) = .empty,
    eval: std.ArrayList(Sample) = .empty,

    pub fn deinit(self: *Dataset, gpa: std.mem.Allocator) void {
        self.train.deinit(gpa);
        self.eval.deinit(gpa);
    }

    pub fn append(self: *Dataset, allocator: std.mem.Allocator, random: std.Random, sample: Sample) !void {
        switch (random.weightedIndex(usize, &[_]usize{ 80, 20 })) {
            0 => try self.train.append(allocator, sample),
            1 => try self.eval.append(allocator, sample),
            else => unreachable,
        }
    }

    pub fn appendFolder(
        self: *Dataset,
        io: std.Io,
        allocator: std.mem.Allocator,
        random: std.Random,
        label: Label,
        encoder: *const Encoder,
        path: []const u8,
    ) !void {
        var directory = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer directory.close(io);

        var walker = try directory.walk(allocator);
        defer walker.deinit();

        var total: usize = 0;
        while (try walker.next(io)) |entry| : (total += 1) {
            if (entry.kind != .file) continue;
            const bytes = try directory.readFileAlloc(io, entry.path, allocator, .unlimited);
            defer allocator.free(bytes);

            const fingerprint = encoder.encode(bytes);
            const sample = Sample.init(fingerprint, label);
            try self.append(allocator, random, sample);

            std.debug.print("\rloading {s}: {d}", .{ path, total });
        }
    }
};

fn classify(weights: *const Accumulator, fingerprint: Fingerprint) Label {
    return if (weights.dotProduct(fingerprint) > 0) .positive else .negative;
}

const ConfusionMatrix = struct {
    true_negative: usize = 0,
    false_positive: usize = 0,
    false_negative: usize = 0,
    true_positive: usize = 0,

    pub fn record(self: *ConfusionMatrix, actual: Label, predicted: Label) void {
        switch (actual) {
            .negative => if (predicted == .negative) {
                self.true_negative += 1;
            } else {
                self.false_positive += 1;
            },
            .positive => if (predicted == .positive) {
                self.true_positive += 1;
            } else {
                self.false_negative += 1;
            },
        }
    }
};

fn signOf(label: Label) Fingerprint.Sign {
    return switch (label) {
        .positive => .positive,
        .negative => .negative,
    };
}

fn trainModel(samples: []Sample, random: std.Random) Accumulator {
    var weights = Accumulator.init();
    for (0..50) |epoch| {
        random.shuffle(Sample, samples);
        var mistakes: usize = 0;
        for (samples) |*sample| {
            if (classify(&weights, sample.fingerprint) == sample.label) continue;

            weights.addSum(sample.fingerprint, signOf(sample.label));
            mistakes += 1;
        }
        std.debug.print("\repoch {d}: {d} mistakes   ", .{ epoch + 1, mistakes });
        if (mistakes == 0) break;
    }
    std.debug.print("\n", .{});
    return weights;
}

fn evaluate(samples: []const Sample, weights: *const Accumulator) ConfusionMatrix {
    var matrix: ConfusionMatrix = .{};
    for (samples, 0..) |*sample, index| {
        const predicted = classify(weights, sample.fingerprint);
        matrix.record(sample.label, predicted);
        std.debug.print("\rtesting: {d}/{d}", .{ index + 1, samples.len });
    }
    std.debug.print("\n\n", .{});
    return matrix;
}

fn safeDivide(numerator: f64, denominator: f64) f64 {
    return if (denominator > 0) numerator / denominator else 0.0;
}

fn printReport(matrix: ConfusionMatrix, neg_label: []const u8, pos_label: []const u8) void {
    const true_negative: f64 = @floatFromInt(matrix.true_negative);
    const false_positive: f64 = @floatFromInt(matrix.false_positive);
    const false_negative: f64 = @floatFromInt(matrix.false_negative);
    const true_positive: f64 = @floatFromInt(matrix.true_positive);

    const total = true_positive + true_negative + false_positive + false_negative;
    const accuracy = safeDivide(true_positive + true_negative, total);
    const precision = safeDivide(true_positive, true_positive + false_positive);
    const recall = safeDivide(true_positive, true_positive + false_negative);
    const specificity = safeDivide(true_negative, true_negative + false_positive);
    const balanced_accuracy = 0.5 * (recall + specificity);
    const f1 = safeDivide(2.0 * precision * recall, precision + recall);
    const denominator = @sqrt(
        (true_positive + false_positive) *
            (true_positive + false_negative) *
            (true_negative + false_positive) *
            (true_negative + false_negative),
    );
    const mcc = safeDivide(true_positive * true_negative - false_positive * false_negative, denominator);

    std.debug.print("                pred {s:<10} pred {s}\n", .{ neg_label, pos_label });
    std.debug.print("true {s:<10} {d:<15} {d}\n", .{ neg_label, matrix.true_negative, matrix.false_positive });
    std.debug.print("true {s:<10} {d:<15} {d}\n\n", .{ pos_label, matrix.false_negative, matrix.true_positive });
    std.debug.print("accuracy:     {d:.2}%\n", .{accuracy * 100.0});
    std.debug.print("balanced acc: {d:.2}%\n", .{balanced_accuracy * 100.0});
    std.debug.print("precision:    {d:.2}%\n", .{precision * 100.0});
    std.debug.print("recall:       {d:.2}%\n", .{recall * 100.0});
    std.debug.print("F1:           {d:.4}\n", .{f1});
    std.debug.print("MCC:          {d:.4}\n", .{mcc});
}

fn printUsage(program: []const u8) void {
    std.debug.print("usage: {s} --neg <label> <folder> --pos <label> <folder>\n", .{program});
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var neg: ?Class = null;
    var pos: ?Class = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--negative") and i + 2 < args.len) {
            neg = .{ .label = args[i + 1], .folder = args[i + 2] };
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--positive") and i + 2 < args.len) {
            pos = .{ .label = args[i + 1], .folder = args[i + 2] };
            i += 2;
        } else {
            return printUsage(args[0]);
        }
    }

    const neg_class = neg orelse return printUsage(args[0]);
    const pos_class = pos orelse return printUsage(args[0]);

    var prng = std.Random.DefaultPrng.init(0);
    const random = prng.random();

    var encoder = try Encoder.init(gpa, random);
    defer encoder.deinit(gpa);

    var dataset: Dataset = .{};
    defer dataset.deinit(gpa);
    try dataset.appendFolder(io, gpa, random, .negative, &encoder, neg_class.folder);
    std.debug.print("\n", .{});
    try dataset.appendFolder(io, gpa, random, .positive, &encoder, pos_class.folder);
    std.debug.print("\n", .{});

    const weights = trainModel(dataset.train.items, random);
    const results = evaluate(dataset.eval.items, &weights);
    printReport(results, neg_class.label, pos_class.label);
}
