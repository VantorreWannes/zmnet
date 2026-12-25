const std = @import("std");
const zmnet = @import("zmnet");

const dimensions = std.math.maxInt(u16);
const max_epochs = std.math.maxInt(u10);
const patience = std.math.maxInt(u4);
const train_percent = 70;
const holdout_calibrate_percent = 50;
const progress_report_interval = std.math.maxInt(u8);
const file_read_buffer_size = std.math.maxInt(u12);

const Token = u32;
const SampleWeight = f16;
const Counter = zmnet.counters.SignCounter(Token, f32, u32, dimensions);
const Embedding = zmnet.embedders.TokenEmbedding(Token, Counter, SampleWeight, dimensions);
const Predictor = zmnet.predictors.EmbeddingPredictor(Embedding);
const Accumulator = zmnet.accumulators.WeightAccumulator(f32, Predictor, dimensions);
const PathDataset = zmnet.datasets.SignDataset([]u8);
const EmbeddingDataset = zmnet.datasets.SignDataset(*const Embedding);

const ClassCounts = struct {
    negative: usize = 0,
    positive: usize = 0,
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;

    const args = try init.minimal.args.toSlice(arena);
    const program_name = if (args.len > 0) args[0] else "zmnet";

    var stdout_buffer: [1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
    const stdout = &stdout_writer.interface;
    defer stdout.flush() catch {};

    const command = zmnet.cli.parse(args[1..]) catch |err| {
        try stdout.print("error: {s}\n", .{@errorName(err)});
        try zmnet.cli.printUsage(stdout, program_name);
        return err;
    };

    switch (command) {
        .train => |config| try runTrain(gpa, io, stdout, config),
        .score => |config| try runScore(gpa, io, stdout, config),
    }
}

fn runTrain(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    config: zmnet.cli.TrainConfig,
) !void {
    try printStatus(stdout, "collecting paths...\n", .{});
    var dataset = try collectPathDataset(allocator, io, config.negative.folder, config.positive.folder);
    defer freePathDataset(allocator, &dataset);

    const counts = countClasses(dataset.entries.items);
    try printStatus(stdout, "found {d} {s}, {d} {s}\n", .{
        counts.negative, config.negative.label,
        counts.positive, config.positive.label,
    });

    var prng = std.Random.DefaultPrng.init(0);
    const rng = prng.random();

    var split = try dataset.split(allocator, rng, train_percent);
    defer split[0].deinit(allocator);
    defer split[1].deinit(allocator);

    var holdout = try split[1].split(allocator, rng, holdout_calibrate_percent);
    defer holdout[0].deinit(allocator);
    defer holdout[1].deinit(allocator);

    var predictor = try initPredictor(allocator, io, stdout, config.import_path);
    defer predictor.deinit(allocator);

    try trainModel(allocator, io, stdout, &predictor, split[0].entries.items, counts, rng);

    predictor.threshold = try calibrateThreshold(allocator, io, stdout, predictor, holdout[0].entries.items);
    try printStatus(stdout, "threshold: {d:.4}\n", .{predictor.threshold});

    const matrix = try evaluateEntries(allocator, io, stdout, predictor, holdout[1].entries.items);
    try zmnet.evaluators.printReport(stdout, matrix, config.negative.label, config.positive.label);

    if (config.export_path) |path| {
        try printStatus(stdout, "saving model to {s}...\n", .{path});
        try zmnet.models.savePredictor(Predictor, io, path, predictor);
    }
}

fn runScore(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    config: zmnet.cli.ScoreConfig,
) !void {
    var predictor = try zmnet.models.loadPredictor(Predictor, allocator, io, config.import_path);
    defer predictor.deinit(allocator);

    const paths = try zmnet.collectors.collectPaths(allocator, io, config.folder);
    defer zmnet.collectors.freePaths(allocator, paths);

    if (paths.len == 0) return;

    zmnet.collectors.sortPaths(paths);

    const const_paths = try allocator.alloc([]const u8, paths.len);
    defer allocator.free(const_paths);
    for (paths, const_paths) |path, *slot| slot.* = path;

    const scores = try scorePaths(allocator, io, predictor, const_paths, null, "");
    defer allocator.free(scores);

    try printScores(stdout, paths, scores, predictor.threshold, config.negative_label, config.positive_label);
}

fn initPredictor(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    import_path: ?[]const u8,
) !Predictor {
    if (import_path) |path| {
        try printStatus(stdout, "loading model from {s}...\n", .{path});
        return try zmnet.models.loadPredictor(Predictor, allocator, io, path);
    }
    return try Predictor.init(allocator);
}

fn trainModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    predictor: *Predictor,
    entries: []const PathDataset.Entry,
    counts: ClassCounts,
    rng: std.Random,
) !void {
    const embeddings = try embedEntries(allocator, io, stdout, entries);
    defer freeEmbeddings(allocator, embeddings);

    var train_dataset = try buildEmbeddingDataset(allocator, embeddings, entries);
    defer train_dataset.deinit(allocator);

    const max_train_workers = std.Thread.getCpuCount() catch 1;

    const train_workers = @min(workerCount(train_dataset.entries.items.len), max_train_workers);
    try zmnet.trainers.train(
        Predictor,
        Accumulator,
        EmbeddingDataset.Entry,
        allocator,
        io,
        predictor,
        train_dataset.entries.items,
        rng,
        max_epochs,
        patience,
        train_workers,
        negativeClassWeight(counts),
        1.0,
        stdout,
    );
}

fn calibrateThreshold(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    predictor: Predictor,
    entries: []const PathDataset.Entry,
) !f32 {
    if (entries.len == 0) return 0.0;

    const paths = try pathsFromEntries(allocator, entries);
    defer allocator.free(paths);

    const scores = try scorePaths(allocator, io, predictor, paths, stdout, "calibrating");
    defer allocator.free(scores);

    const scored = try allocator.alloc(zmnet.evaluators.ScoredEntry, entries.len);
    defer allocator.free(scored);
    for (entries, scores, scored) |entry, raw_score, *slot| {
        slot.* = .{ .score = raw_score, .sign = entry.sign };
    }

    return zmnet.evaluators.findBestThreshold(scored);
}

fn evaluateEntries(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    predictor: Predictor,
    entries: []const PathDataset.Entry,
) !zmnet.evaluators.ConfusionMatrix {
    var matrix = zmnet.evaluators.ConfusionMatrix{};
    if (entries.len == 0) return matrix;

    const paths = try pathsFromEntries(allocator, entries);
    defer allocator.free(paths);

    const scores = try scorePaths(allocator, io, predictor, paths, stdout, "testing");
    defer allocator.free(scores);

    for (entries, scores) |entry, raw_score| {
        const predicted: zmnet.counters.Sign = if (raw_score > predictor.threshold) .positive else .negative;
        matrix.record(entry.sign, predicted);
    }
    return matrix;
}

fn collectPathDataset(
    allocator: std.mem.Allocator,
    io: std.Io,
    negative_folder: []const u8,
    positive_folder: []const u8,
) !PathDataset {
    var negative_future = io.async(zmnet.collectors.collectPaths, .{ allocator, io, negative_folder });
    var positive_future = io.async(zmnet.collectors.collectPaths, .{ allocator, io, positive_folder });

    const negative_paths = negative_future.await(io) catch |err| {
        if (positive_future.cancel(io)) |paths| zmnet.collectors.freePaths(allocator, paths) else |_| {}
        return err;
    };
    errdefer zmnet.collectors.freePaths(allocator, negative_paths);

    const positive_paths = try positive_future.await(io);
    errdefer zmnet.collectors.freePaths(allocator, positive_paths);

    zmnet.collectors.sortPaths(negative_paths);
    zmnet.collectors.sortPaths(positive_paths);

    var dataset = PathDataset.init();
    errdefer dataset.deinit(allocator);

    for (negative_paths) |path| try dataset.append(allocator, path, .negative);
    for (positive_paths) |path| try dataset.append(allocator, path, .positive);

    allocator.free(negative_paths);
    allocator.free(positive_paths);
    return dataset;
}

fn embedEntries(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    entries: []const PathDataset.Entry,
) ![]Embedding {
    if (entries.len == 0) return allocator.alloc(Embedding, 0);

    const slots = try allocator.alloc(?Embedding, entries.len);
    @memset(slots, null);
    errdefer freeOptionalEmbeddings(allocator, slots);

    const workers = workerCount(entries.len);
    const worker_errors = try allocator.alloc(?anyerror, workers);
    defer allocator.free(worker_errors);
    @memset(worker_errors, null);

    var next_index: std.atomic.Value(usize) = .init(0);
    var progress = Progress.init(stdout, "embedding", entries.len);
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    for (0..workers) |worker_index| {
        group.async(io, embedWorker, .{
            io,
            allocator,
            entries,
            slots,
            &next_index,
            &worker_errors[worker_index],
            &progress,
        });
    }
    try group.await(io);
    progress.finish(io);

    try checkWorkerErrors(worker_errors);

    const embeddings = try allocator.alloc(Embedding, entries.len);
    for (slots, embeddings) |maybe_embedding, *out| {
        out.* = maybe_embedding.?;
    }
    allocator.free(slots);
    return embeddings;
}

fn embedWorker(
    io: std.Io,
    allocator: std.mem.Allocator,
    entries: []const PathDataset.Entry,
    slots: []?Embedding,
    next_index: *std.atomic.Value(usize),
    out_error: *?anyerror,
    progress: *Progress,
) void {
    var counter = Counter.init(allocator) catch |err| {
        out_error.* = err;
        return;
    };
    defer counter.deinit(allocator);

    while (claimNextIndex(next_index, entries.len)) |index| {
        slots[index] = embedFile(allocator, io, &counter, entries[index].value) catch |err| {
            out_error.* = err;
            return;
        };
        progress.tick(io);
    }
}

fn scorePaths(
    allocator: std.mem.Allocator,
    io: std.Io,
    predictor: Predictor,
    paths: []const []const u8,
    progress_writer: ?*std.Io.Writer,
    progress_label: []const u8,
) ![]f32 {
    if (paths.len == 0) return allocator.alloc(f32, 0);

    const scores = try allocator.alloc(f32, paths.len);
    errdefer allocator.free(scores);

    const workers = workerCount(paths.len);
    const worker_errors = try allocator.alloc(?anyerror, workers);
    defer allocator.free(worker_errors);
    @memset(worker_errors, null);

    var next_index: std.atomic.Value(usize) = .init(0);
    var progress = Progress.init(progress_writer, progress_label, paths.len);
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    for (0..workers) |worker_index| {
        group.async(io, scoreWorker, .{
            io,
            allocator,
            predictor,
            paths,
            scores,
            &next_index,
            &worker_errors[worker_index],
            &progress,
        });
    }
    try group.await(io);
    progress.finish(io);

    try checkWorkerErrors(worker_errors);
    return scores;
}

fn scoreWorker(
    io: std.Io,
    allocator: std.mem.Allocator,
    predictor: Predictor,
    paths: []const []const u8,
    scores: []f32,
    next_index: *std.atomic.Value(usize),
    out_error: *?anyerror,
    progress: *Progress,
) void {
    var counter = Counter.init(allocator) catch |err| {
        out_error.* = err;
        return;
    };
    defer counter.deinit(allocator);

    const scratch = allocator.alloc(SampleWeight, dimensions) catch |err| {
        out_error.* = err;
        return;
    };
    defer allocator.free(scratch);

    while (claimNextIndex(next_index, paths.len)) |index| {
        const sample = embedFileInto(io, &counter, paths[index], scratch) catch |err| {
            out_error.* = err;
            return;
        };
        scores[index] = predictor.score(sample);
        progress.tick(io);
    }
}

fn embedFile(allocator: std.mem.Allocator, io: std.Io, counter: *Counter, path: []const u8) !Embedding {
    const weights = try allocator.alloc(SampleWeight, dimensions);
    errdefer allocator.free(weights);
    return try embedFileInto(io, counter, path, weights);
}

fn embedFileInto(io: std.Io, counter: *Counter, path: []const u8, out_weights: []SampleWeight) !Embedding {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var read_buffer: [file_read_buffer_size]u8 = undefined;
    var file_reader = file.reader(io, &read_buffer);
    return Embedding.initFromReaderInto(out_weights, counter, &file_reader.interface);
}

fn printScores(
    stdout: *std.Io.Writer,
    paths: []const []u8,
    scores: []const f32,
    threshold: f32,
    negative_label: []const u8,
    positive_label: []const u8,
) !void {
    for (paths, scores) |path, raw_score| {
        const label = if (raw_score > threshold) positive_label else negative_label;
        try stdout.print("{s}\t{d:.4}\t{s}\n", .{ label, raw_score, path });
    }
    try stdout.flush();
}

fn pathsFromEntries(allocator: std.mem.Allocator, entries: []const PathDataset.Entry) ![][]const u8 {
    const paths = try allocator.alloc([]const u8, entries.len);
    for (entries, paths) |entry, *path| path.* = entry.value;
    return paths;
}

fn buildEmbeddingDataset(
    allocator: std.mem.Allocator,
    embeddings: []const Embedding,
    entries: []const PathDataset.Entry,
) !EmbeddingDataset {
    var dataset = EmbeddingDataset.init();
    errdefer dataset.deinit(allocator);

    for (embeddings, entries) |*embedding, entry| {
        try dataset.append(allocator, embedding, entry.sign);
    }
    return dataset;
}

fn countClasses(entries: []const PathDataset.Entry) ClassCounts {
    var counts = ClassCounts{};
    for (entries) |entry| {
        switch (entry.sign) {
            .negative => counts.negative += 1,
            .positive => counts.positive += 1,
        }
    }
    return counts;
}

fn negativeClassWeight(counts: ClassCounts) f32 {
    if (counts.negative == 0) return 1.0;
    return @as(f32, @floatFromInt(counts.positive)) / @as(f32, @floatFromInt(counts.negative));
}

fn workerCount(task_count: usize) usize {
    const cpus = std.Thread.getCpuCount() catch 1;
    return @min(task_count, @max(1, cpus));
}

fn claimNextIndex(next_index: *std.atomic.Value(usize), limit: usize) ?usize {
    const index = next_index.fetchAdd(1, .monotonic);
    return if (index < limit) index else null;
}

fn checkWorkerErrors(worker_errors: []const ?anyerror) !void {
    for (worker_errors) |maybe_err| {
        if (maybe_err) |err| return err;
    }
}

fn freePathDataset(allocator: std.mem.Allocator, dataset: *PathDataset) void {
    for (dataset.entries.items) |entry| allocator.free(entry.value);
    dataset.deinit(allocator);
}

fn freeEmbeddings(allocator: std.mem.Allocator, embeddings: []Embedding) void {
    for (embeddings) |*embedding| embedding.deinit(allocator);
    allocator.free(embeddings);
}

fn freeOptionalEmbeddings(allocator: std.mem.Allocator, slots: []?Embedding) void {
    for (slots) |*maybe_embedding| {
        if (maybe_embedding.*) |*embedding| embedding.deinit(allocator);
    }
    allocator.free(slots);
}

fn printStatus(writer: *std.Io.Writer, comptime fmt: []const u8, args: anytype) !void {
    try writer.print(fmt, args);
    try writer.flush();
}

const Progress = struct {
    writer: ?*std.Io.Writer,
    label: []const u8,
    total: usize,
    mutex: std.Io.Mutex = .init,
    completed: std.atomic.Value(usize) = .init(0),

    fn init(writer: ?*std.Io.Writer, label: []const u8, total: usize) Progress {
        return .{ .writer = writer, .label = label, .total = total };
    }

    fn tick(self: *Progress, io: std.Io) void {
        const writer = self.writer orelse return;
        const done = self.completed.fetchAdd(1, .monotonic) + 1;
        if (done != self.total and done % progress_report_interval != 0) return;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const current = self.completed.load(.monotonic);
        writer.print("\r{s}: {d}/{d}", .{ self.label, current, self.total }) catch {};
        writer.flush() catch {};
    }

    fn finish(self: *Progress, io: std.Io) void {
        const writer = self.writer orelse return;
        if (self.total == 0) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        writer.print("\n", .{}) catch {};
        writer.flush() catch {};
    }
};
