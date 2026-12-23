const std = @import("std");
const lib = @import("zmnet");

const Word = u8;
const dimensions: usize = 8192;
const hash_seed: u64 = 0;
const prng_seed: u64 = 0;
const max_epochs: usize = 128;
const train_split_weight: usize = 80;
const eval_split_weight: usize = 20;

const model_magic: *const [4]u8 = "ZMNT";
const model_format_version: u32 = 1;
const model_header_len: usize = 24;
const model_weights_len: usize = dimensions * @sizeOf(i64);
const model_file_len: usize = model_header_len + model_weights_len;

const Fingerprint = lib.Fingerprint(dimensions);
const Encoder = lib.Encoder(Word, dimensions);
const Classifier = lib.PerceptronClassifier(dimensions);
const Sign = lib.Sign;

const ClassConfig = struct {
    label: []const u8,
    folder: []const u8,
};

const TrainConfig = struct {
    negative: ClassConfig,
    positive: ClassConfig,
    import_path: ?[]const u8,
    export_path: ?[]const u8,
};

const ScoreConfig = struct {
    import_path: []const u8,
    folder: []const u8,
    negative_label: []const u8,
    positive_label: []const u8,
};

const Command = union(enum) {
    train: TrainConfig,
    score: ScoreConfig,
};

fn parseClassConfig(args: []const []const u8, flag_index: usize) ?ClassConfig {
    if (flag_index + 2 >= args.len) return null;
    return .{
        .label = args[flag_index + 1],
        .folder = args[flag_index + 2],
    };
}

fn parseValueArg(args: []const []const u8, flag_index: usize) ?[]const u8 {
    if (flag_index + 1 >= args.len) return null;
    return args[flag_index + 1];
}

fn parseTrainConfig(args: []const []const u8) ?TrainConfig {
    var negative: ?ClassConfig = null;
    var positive: ?ClassConfig = null;
    var import_path: ?[]const u8 = null;
    var export_path: ?[]const u8 = null;

    var arg_index: usize = 2;
    while (arg_index < args.len) : (arg_index += 1) {
        if (std.mem.eql(u8, args[arg_index], "--negative")) {
            negative = parseClassConfig(args, arg_index) orelse return null;
            arg_index += 2;
        } else if (std.mem.eql(u8, args[arg_index], "--positive")) {
            positive = parseClassConfig(args, arg_index) orelse return null;
            arg_index += 2;
        } else if (std.mem.eql(u8, args[arg_index], "--import")) {
            import_path = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else if (std.mem.eql(u8, args[arg_index], "--export")) {
            export_path = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else {
            return null;
        }
    }

    return .{
        .negative = negative orelse return null,
        .positive = positive orelse return null,
        .import_path = import_path,
        .export_path = export_path,
    };
}

fn parseScoreConfig(args: []const []const u8) ?ScoreConfig {
    var import_path: ?[]const u8 = null;
    var folder: ?[]const u8 = null;
    var negative_label: []const u8 = "negative";
    var positive_label: []const u8 = "positive";

    var arg_index: usize = 2;
    while (arg_index < args.len) : (arg_index += 1) {
        if (std.mem.eql(u8, args[arg_index], "--import")) {
            import_path = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else if (std.mem.eql(u8, args[arg_index], "--folder")) {
            folder = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else if (std.mem.eql(u8, args[arg_index], "--negative")) {
            negative_label = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else if (std.mem.eql(u8, args[arg_index], "--positive")) {
            positive_label = parseValueArg(args, arg_index) orelse return null;
            arg_index += 1;
        } else {
            return null;
        }
    }

    return .{
        .import_path = import_path orelse return null,
        .folder = folder orelse return null,
        .negative_label = negative_label,
        .positive_label = positive_label,
    };
}

fn parseCommand(args: []const []const u8) ?Command {
    if (args.len < 2) return null;
    if (std.mem.eql(u8, args[1], "train")) {
        return .{ .train = parseTrainConfig(args) orelse return null };
    }
    if (std.mem.eql(u8, args[1], "score")) {
        return .{ .score = parseScoreConfig(args) orelse return null };
    }
    return null;
}

fn printUsage(program_name: []const u8) void {
    std.debug.print(
        "usage:\n" ++
            "  {s} train --negative <label> <folder> --positive <label> <folder> [--import <file>] [--export <file>]\n" ++
            "  {s} score --import <file> --folder <folder> [--negative <label>] [--positive <label>]\n",
        .{ program_name, program_name },
    );
}

const ModelHeader = struct {
    magic: [4]u8,
    version: u32,
    word_bits: u32,
    dimension_count: u32,
    seed: u64,

    pub fn current() ModelHeader {
        return .{
            .magic = model_magic.*,
            .version = model_format_version,
            .word_bits = @bitSizeOf(Word),
            .dimension_count = @intCast(dimensions),
            .seed = hash_seed,
        };
    }

    pub fn validate(self: ModelHeader) !void {
        if (!std.mem.eql(u8, &self.magic, model_magic)) return error.InvalidModelMagic;
        if (self.version != model_format_version) return error.UnsupportedModelVersion;
        if (self.word_bits != @bitSizeOf(Word)) return error.IncompatibleWordSize;
        if (self.dimension_count != dimensions) return error.IncompatibleDimensions;
        if (self.seed != hash_seed) return error.IncompatibleHashSeed;
    }
};

fn writeIntLe(comptime T: type, buffer: []u8, offset: usize, value: T) void {
    std.mem.writeInt(T, buffer[offset..][0..@sizeOf(T)], value, .little);
}

fn readIntLe(comptime T: type, buffer: []const u8, offset: usize) T {
    return std.mem.readInt(T, buffer[offset..][0..@sizeOf(T)], .little);
}

fn encodeModelHeader(buffer: []u8, header: ModelHeader) void {
    @memcpy(buffer[0..4], &header.magic);
    writeIntLe(u32, buffer, 4, header.version);
    writeIntLe(u32, buffer, 8, header.word_bits);
    writeIntLe(u32, buffer, 12, header.dimension_count);
    writeIntLe(u64, buffer, 16, header.seed);
}

fn decodeModelHeader(buffer: []const u8) ModelHeader {
    return .{
        .magic = buffer[0..4].*,
        .version = readIntLe(u32, buffer, 4),
        .word_bits = readIntLe(u32, buffer, 8),
        .dimension_count = readIntLe(u32, buffer, 12),
        .seed = readIntLe(u64, buffer, 16),
    };
}

fn encodeModelWeights(buffer: []u8, classifier: *const Classifier) void {
    for (classifier.weights.counts, 0..) |count, index| {
        writeIntLe(i64, buffer, index * @sizeOf(i64), @intCast(count));
    }
}

fn decodeModelWeights(buffer: []const u8) Classifier {
    var classifier = Classifier.init();
    for (&classifier.weights.counts, 0..) |*count, index| {
        count.* = @intCast(readIntLe(i64, buffer, index * @sizeOf(i64)));
    }
    return classifier;
}

fn serializeModel(allocator: std.mem.Allocator, classifier: *const Classifier) ![]u8 {
    const buffer = try allocator.alloc(u8, model_file_len);
    encodeModelHeader(buffer[0..model_header_len], ModelHeader.current());
    encodeModelWeights(buffer[model_header_len..], classifier);
    return buffer;
}

fn deserializeModel(bytes: []const u8) !Classifier {
    if (bytes.len != model_file_len) return error.InvalidModelSize;
    const header = decodeModelHeader(bytes[0..model_header_len]);
    try header.validate();
    return decodeModelWeights(bytes[model_header_len..]);
}

fn saveModel(io: std.Io, allocator: std.mem.Allocator, path: []const u8, classifier: *const Classifier) !void {
    const bytes = try serializeModel(allocator, classifier);
    defer allocator.free(bytes);

    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = path,
        .data = bytes,
    });
    std.debug.print("saved model to {s}\n", .{path});
}

fn loadModel(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Classifier {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(model_file_len + 1));
    defer allocator.free(bytes);

    const classifier = try deserializeModel(bytes);
    std.debug.print("loaded model from {s}\n", .{path});
    return classifier;
}

fn loadInitialClassifier(io: std.Io, allocator: std.mem.Allocator, import_path: ?[]const u8) !Classifier {
    if (import_path) |path| return try loadModel(io, allocator, path);
    return Classifier.init();
}

const Sample = struct {
    fingerprint: Fingerprint,
    label: Sign,
};

const DatasetSplit = enum {
    train,
    eval,
};

fn chooseDatasetSplit(random: std.Random) DatasetSplit {
    return switch (random.weightedIndex(usize, &.{ train_split_weight, eval_split_weight })) {
        0 => .train,
        1 => .eval,
        else => unreachable,
    };
}

const Dataset = struct {
    train: std.ArrayList(Sample) = .empty,
    eval: std.ArrayList(Sample) = .empty,

    pub fn deinit(self: *Dataset, allocator: std.mem.Allocator) void {
        self.train.deinit(allocator);
        self.eval.deinit(allocator);
    }

    pub fn append(self: *Dataset, allocator: std.mem.Allocator, split: DatasetSplit, sample: Sample) !void {
        switch (split) {
            .train => try self.train.append(allocator, sample),
            .eval => try self.eval.append(allocator, sample),
        }
    }
};

fn printLoadingProgress(folder_path: []const u8, completed_count: usize, total_count: usize) void {
    std.debug.print("\rloading {s}: {d}/{d}", .{ folder_path, completed_count, total_count });
}

fn printEpochProgress(epoch_number: usize, mistake_count: usize) void {
    std.debug.print("\repoch {d}: {d} mistakes   ", .{ epoch_number, mistake_count });
}

fn printEvaluationProgress(completed_count: usize, total_count: usize) void {
    std.debug.print("\rtesting: {d}/{d}", .{ completed_count, total_count });
}

const FileList = struct {
    arena: std.heap.ArenaAllocator,
    paths: []const []const u8,

    pub fn deinit(self: *FileList) void {
        self.arena.deinit();
    }
};

const EncodedFolder = struct {
    file_list: FileList,
    fingerprints: []Fingerprint,

    pub fn deinit(self: *EncodedFolder, allocator: std.mem.Allocator) void {
        allocator.free(self.fingerprints);
        self.file_list.deinit();
    }
};

fn collectFilePaths(io: std.Io, allocator: std.mem.Allocator, directory: std.Io.Dir) !FileList {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const arena_allocator = arena.allocator();

    var walker = try directory.walk(allocator);
    defer walker.deinit();

    var paths: std.ArrayList([]const u8) = .empty;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const path_copy = try arena_allocator.dupe(u8, entry.path);
        try paths.append(arena_allocator, path_copy);
    }

    return .{
        .arena = arena,
        .paths = paths.items,
    };
}

fn encodeFile(
    io: std.Io,
    allocator: std.mem.Allocator,
    directory: std.Io.Dir,
    entry_path: []const u8,
    encoder: *const Encoder,
) !Fingerprint {
    const bytes = try directory.readFileAlloc(io, entry_path, allocator, .unlimited);
    defer allocator.free(bytes);

    return try encoder.encode(allocator, bytes);
}

const EncodeContext = struct {
    folder_path: []const u8,
    paths: []const []const u8,
    fingerprints: []Fingerprint,
    worker_errors: []?anyerror,
    next_index: std.atomic.Value(usize),
    completed_count: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    pub fn claimNextIndex(self: *EncodeContext) ?usize {
        const index = self.next_index.fetchAdd(1, .monotonic);
        if (index >= self.paths.len) return null;
        return index;
    }

    pub fn markCompleted(self: *EncodeContext) usize {
        return self.completed_count.fetchAdd(1, .monotonic) + 1;
    }

    pub fn hasFailed(self: *const EncodeContext) bool {
        return self.failed.load(.acquire);
    }

    pub fn recordError(self: *EncodeContext, worker_index: usize, err: anyerror) void {
        self.worker_errors[worker_index] = err;
        self.failed.store(true, .release);
    }

    pub fn firstError(self: *const EncodeContext) ?anyerror {
        for (self.worker_errors) |maybe_error| {
            if (maybe_error) |err| return err;
        }
        return null;
    }
};

fn computeWorkerCount(file_count: usize) usize {
    if (file_count == 0) return 0;
    const cpu_count = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(cpu_count, file_count));
}

fn encodeWorker(
    io: std.Io,
    allocator: std.mem.Allocator,
    directory: std.Io.Dir,
    shared_encoder: *const Encoder,
    context: *EncodeContext,
    worker_index: usize,
) void {
    var local_encoder: ?Encoder = null;
    defer if (local_encoder) |*encoder| encoder.deinit(allocator);

    const encoder: *const Encoder = if (comptime Word == u8)
        shared_encoder
    else blk: {
        local_encoder = Encoder.init(allocator, hash_seed) catch |err| {
            context.recordError(worker_index, err);
            return;
        };
        break :blk &local_encoder.?;
    };

    while (!context.hasFailed()) {
        const file_index = context.claimNextIndex() orelse break;
        const fingerprint = encodeFile(io, allocator, directory, context.paths[file_index], encoder) catch |err| {
            context.recordError(worker_index, err);
            return;
        };
        context.fingerprints[file_index] = fingerprint;
        printLoadingProgress(context.folder_path, context.markCompleted(), context.paths.len);
    }
}

fn spawnAndJoinWorkers(
    io: std.Io,
    allocator: std.mem.Allocator,
    directory: std.Io.Dir,
    shared_encoder: *const Encoder,
    context: *EncodeContext,
    worker_count: usize,
) !void {
    const threads = try allocator.alloc(std.Thread, worker_count);
    defer allocator.free(threads);

    var spawned_count: usize = 0;
    errdefer for (threads[0..spawned_count]) |thread| thread.join();

    for (threads, 0..) |*thread, worker_index| {
        thread.* = try std.Thread.spawn(.{}, encodeWorker, .{
            io,
            allocator,
            directory,
            shared_encoder,
            context,
            worker_index,
        });
        spawned_count += 1;
    }

    for (threads) |thread| {
        thread.join();
    }
}

fn encodeFolderParallel(
    io: std.Io,
    allocator: std.mem.Allocator,
    directory: std.Io.Dir,
    folder_path: []const u8,
    shared_encoder: *const Encoder,
) !EncodedFolder {
    var file_list = try collectFilePaths(io, allocator, directory);
    errdefer file_list.deinit();

    const fingerprints = try allocator.alloc(Fingerprint, file_list.paths.len);
    errdefer allocator.free(fingerprints);

    const worker_count = computeWorkerCount(file_list.paths.len);
    if (worker_count > 0) {
        const worker_errors = try allocator.alloc(?anyerror, worker_count);
        defer allocator.free(worker_errors);
        @memset(worker_errors, null);

        var context: EncodeContext = .{
            .folder_path = folder_path,
            .paths = file_list.paths,
            .fingerprints = fingerprints,
            .worker_errors = worker_errors,
            .next_index = std.atomic.Value(usize).init(0),
            .completed_count = std.atomic.Value(usize).init(0),
            .failed = std.atomic.Value(bool).init(false),
        };

        try spawnAndJoinWorkers(io, allocator, directory, shared_encoder, &context, worker_count);
        if (context.firstError()) |err| return err;
    }

    std.debug.print("\n", .{});
    return .{
        .file_list = file_list,
        .fingerprints = fingerprints,
    };
}

fn loadFolderIntoDataset(
    io: std.Io,
    allocator: std.mem.Allocator,
    random: std.Random,
    encoder: *const Encoder,
    label: Sign,
    folder_path: []const u8,
    dataset: *Dataset,
) !void {
    var directory = try std.Io.Dir.cwd().openDir(io, folder_path, .{ .iterate = true });
    defer directory.close(io);

    var encoded = try encodeFolderParallel(io, allocator, directory, folder_path, encoder);
    defer encoded.deinit(allocator);

    for (encoded.fingerprints) |fingerprint| {
        const sample: Sample = .{ .fingerprint = fingerprint, .label = label };
        try dataset.append(allocator, chooseDatasetSplit(random), sample);
    }
}

fn loadDataset(
    io: std.Io,
    allocator: std.mem.Allocator,
    random: std.Random,
    encoder: *const Encoder,
    config: TrainConfig,
) !Dataset {
    var dataset: Dataset = .{};
    errdefer dataset.deinit(allocator);

    try loadFolderIntoDataset(io, allocator, random, encoder, .negative, config.negative.folder, &dataset);
    try loadFolderIntoDataset(io, allocator, random, encoder, .positive, config.positive.folder, &dataset);
    return dataset;
}

fn runTrainingEpoch(classifier: *Classifier, samples: []Sample, random: std.Random) usize {
    random.shuffle(Sample, samples);

    var mistake_count: usize = 0;
    for (samples) |*sample| {
        if (classifier.updateOnMistake(&sample.fingerprint, sample.label)) {
            mistake_count += 1;
        }
    }
    return mistake_count;
}

fn saveModelIfConfigured(
    io: std.Io,
    allocator: std.mem.Allocator,
    export_path: ?[]const u8,
    classifier: *const Classifier,
) !bool {
    const path = export_path orelse return false;
    try saveModel(io, allocator, path, classifier);
    return true;
}

fn trainClassifier(classifier: *Classifier, samples: []Sample, random: std.Random) void {
    for (0..max_epochs) |epoch_index| {
        const mistake_count = runTrainingEpoch(classifier, samples, random);
        printEpochProgress(epoch_index + 1, mistake_count);
        if (mistake_count == 0) break;
    }
    std.debug.print("\n", .{});
}

const ConfusionMatrix = struct {
    true_negative: usize = 0,
    false_positive: usize = 0,
    false_negative: usize = 0,
    true_positive: usize = 0,

    pub fn record(self: *ConfusionMatrix, actual: Sign, predicted: Sign) void {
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

fn evaluateClassifier(samples: []const Sample, classifier: *const Classifier) ConfusionMatrix {
    var matrix: ConfusionMatrix = .{};

    for (samples, 0..) |*sample, sample_index| {
        const predicted = classifier.predict(&sample.fingerprint);
        matrix.record(sample.label, predicted);
        printEvaluationProgress(sample_index + 1, samples.len);
    }
    std.debug.print("\n\n", .{});
    return matrix;
}

fn safeDivide(numerator: f64, denominator: f64) f64 {
    return if (denominator > 0) numerator / denominator else 0.0;
}

fn computeMccDenominator(
    true_positive: f64,
    true_negative: f64,
    false_positive: f64,
    false_negative: f64,
) f64 {
    return @sqrt(
        (true_positive + false_positive) *
            (true_positive + false_negative) *
            (true_negative + false_positive) *
            (true_negative + false_negative),
    );
}

const EvaluationMetrics = struct {
    accuracy: f64,
    balanced_accuracy: f64,
    precision: f64,
    recall: f64,
    f1_score: f64,
    matthews_correlation: f64,

    pub fn fromConfusionMatrix(matrix: ConfusionMatrix) EvaluationMetrics {
        const true_negative: f64 = @floatFromInt(matrix.true_negative);
        const false_positive: f64 = @floatFromInt(matrix.false_positive);
        const false_negative: f64 = @floatFromInt(matrix.false_negative);
        const true_positive: f64 = @floatFromInt(matrix.true_positive);

        const total_count = true_positive + true_negative + false_positive + false_negative;
        const precision = safeDivide(true_positive, true_positive + false_positive);
        const recall = safeDivide(true_positive, true_positive + false_negative);
        const specificity = safeDivide(true_negative, true_negative + false_positive);
        const mcc_denominator = computeMccDenominator(true_positive, true_negative, false_positive, false_negative);

        return .{
            .accuracy = safeDivide(true_positive + true_negative, total_count),
            .balanced_accuracy = 0.5 * (recall + specificity),
            .precision = precision,
            .recall = recall,
            .f1_score = safeDivide(2.0 * precision * recall, precision + recall),
            .matthews_correlation = safeDivide(
                true_positive * true_negative - false_positive * false_negative,
                mcc_denominator,
            ),
        };
    }
};

fn printConfusionMatrix(matrix: ConfusionMatrix, negative_label: []const u8, positive_label: []const u8) void {
    std.debug.print("                pred {s:<10} pred {s}\n", .{ negative_label, positive_label });
    std.debug.print("true {s:<10} {d:<15} {d}\n", .{ negative_label, matrix.true_negative, matrix.false_positive });
    std.debug.print("true {s:<10} {d:<15} {d}\n\n", .{ positive_label, matrix.false_negative, matrix.true_positive });
}

fn printEvaluationMetrics(metrics: EvaluationMetrics) void {
    std.debug.print("accuracy:     {d:.2}%\n", .{metrics.accuracy * 100.0});
    std.debug.print("balanced acc: {d:.2}%\n", .{metrics.balanced_accuracy * 100.0});
    std.debug.print("precision:    {d:.2}%\n", .{metrics.precision * 100.0});
    std.debug.print("recall:       {d:.2}%\n", .{metrics.recall * 100.0});
    std.debug.print("F1:           {d:.4}\n", .{metrics.f1_score});
    std.debug.print("MCC:          {d:.4}\n", .{metrics.matthews_correlation});
}

fn printEvaluationReport(matrix: ConfusionMatrix, negative_label: []const u8, positive_label: []const u8) void {
    printConfusionMatrix(matrix, negative_label, positive_label);
    printEvaluationMetrics(EvaluationMetrics.fromConfusionMatrix(matrix));
}

fn labelForSign(sign: Sign, negative_label: []const u8, positive_label: []const u8) []const u8 {
    return switch (sign) {
        .negative => negative_label,
        .positive => positive_label,
    };
}

const ScoreSummary = struct {
    negative_count: usize = 0,
    positive_count: usize = 0,

    pub fn record(self: *ScoreSummary, predicted: Sign) void {
        switch (predicted) {
            .negative => self.negative_count += 1,
            .positive => self.positive_count += 1,
        }
    }

    pub fn totalCount(self: ScoreSummary) usize {
        return self.negative_count + self.positive_count;
    }
};

fn printFileScore(label: []const u8, entry_path: []const u8) void {
    std.debug.print("{s:<12} {s}\n", .{ label, entry_path });
}

fn printScoreSummary(summary: ScoreSummary, negative_label: []const u8, positive_label: []const u8) void {
    std.debug.print(
        "\ntotal: {d} ({s}: {d}, {s}: {d})\n",
        .{ summary.totalCount(), negative_label, summary.negative_count, positive_label, summary.positive_count },
    );
}

fn scoreFolder(
    io: std.Io,
    allocator: std.mem.Allocator,
    encoder: *const Encoder,
    classifier: *const Classifier,
    config: ScoreConfig,
) !ScoreSummary {
    var directory = try std.Io.Dir.cwd().openDir(io, config.folder, .{ .iterate = true });
    defer directory.close(io);

    var encoded = try encodeFolderParallel(io, allocator, directory, config.folder, encoder);
    defer encoded.deinit(allocator);

    var summary: ScoreSummary = .{};
    for (encoded.file_list.paths, encoded.fingerprints) |entry_path, *fingerprint| {
        const predicted = classifier.predict(fingerprint);
        summary.record(predicted);
        printFileScore(labelForSign(predicted, config.negative_label, config.positive_label), entry_path);
    }
    return summary;
}
fn runTrainCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    random: std.Random,
    encoder: *const Encoder,
    config: TrainConfig,
) !void {
    var classifier = try loadInitialClassifier(io, allocator, config.import_path);
    var dataset = try loadDataset(io, allocator, random, encoder, config);
    defer dataset.deinit(allocator);

    trainClassifier(&classifier, dataset.train.items, random);

    if (config.export_path) |export_path| {
        try saveModel(io, allocator, export_path, &classifier);
    }

    const matrix = evaluateClassifier(dataset.eval.items, &classifier);
    printEvaluationReport(matrix, config.negative.label, config.positive.label);
}

fn runScoreCommand(
    io: std.Io,
    allocator: std.mem.Allocator,
    encoder: *const Encoder,
    config: ScoreConfig,
) !void {
    const classifier = try loadModel(io, allocator, config.import_path);
    const summary = try scoreFolder(io, allocator, encoder, &classifier, config);
    printScoreSummary(summary, config.negative_label, config.positive_label);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    const command = parseCommand(args) orelse return printUsage(args[0]);

    var prng = std.Random.DefaultPrng.init(prng_seed);
    const random = prng.random();

    var encoder = try Encoder.init(gpa, hash_seed);
    defer encoder.deinit(gpa);

    switch (command) {
        .train => |train_config| try runTrainCommand(io, gpa, random, &encoder, train_config),
        .score => |score_config| try runScoreCommand(io, gpa, &encoder, score_config),
    }
}
