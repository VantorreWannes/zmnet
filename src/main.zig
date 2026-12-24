const std = @import("std");
const zmnet = @import("zmnet");

const dimensions = 65536;
const max_epochs = 128;
const train_percent = 80;

const Token = u32;
const Tokenizer = zmnet.tokenizers.WordTokenizer(Token);
const Counter = zmnet.counters.SignCounter(Token, f32, u32, dimensions);
const Embedding = zmnet.embedders.TokenEmbedding(Token, Counter, f32, dimensions);
const Predictor = zmnet.predictors.EmbeddingPredictor(Embedding);
const Accumulator = zmnet.accumulators.WeightAccumulator(f32, Predictor, dimensions);
const Dataset = zmnet.datasets.SignDataset(*const Embedding);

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
        .score => return error.NotImplemented,
    }
}

fn runTrain(
    allocator: std.mem.Allocator,
    io: std.Io,
    stdout: *std.Io.Writer,
    config: zmnet.cli.TrainConfig,
) !void {
    try stdout.print("collecting paths...\n", .{});
    try stdout.flush();

    var negative_future = io.async(zmnet.collectors.collectPaths, .{ allocator, io, config.negative.folder });
    var positive_future = io.async(zmnet.collectors.collectPaths, .{ allocator, io, config.positive.folder });

    const negative_paths = negative_future.await(io) catch |err| {
        _ = positive_future.cancel(io) catch {};
        return err;
    };
    defer freePaths(allocator, negative_paths);

    const positive_paths = try positive_future.await(io);
    defer freePaths(allocator, positive_paths);

    zmnet.collectors.sortPaths(negative_paths);
    zmnet.collectors.sortPaths(positive_paths);

    try stdout.print(
        "found {d} {s}, {d} {s}\n",
        .{ negative_paths.len, config.negative.label, positive_paths.len, config.positive.label },
    );
    try stdout.flush();

    const total = negative_paths.len + positive_paths.len;
    const results = try allocator.alloc(anyerror!Embedding, total);
    defer {
        for (results) |result| {
            if (result) |*emb| {
                var owned_emb = emb.*;
                owned_emb.deinit(allocator);
            } else |_| {}
        }
        allocator.free(results);
    }
    @memset(results, error.Canceled);

    var progress = EmbedProgress{ .writer = stdout, .total = total };
    var group: std.Io.Group = .init;
    defer group.cancel(io);

    for (negative_paths, 0..) |path, index| {
        group.async(io, embedFileTask, .{ io, allocator, path, &results[index], &progress });
    }
    for (positive_paths, 0..) |path, index| {
        group.async(io, embedFileTask, .{ io, allocator, path, &results[negative_paths.len + index], &progress });
    }
    try group.await(io);
    if (total > 0) {
        try stdout.print("\n", .{});
        try stdout.flush();
    }

    const owned = try allocator.alloc(Embedding, total);
    var loaded: usize = 0;
    defer {
        for (owned[0..loaded]) |*emb| emb.deinit(allocator);
        allocator.free(owned);
    }

    var dataset = Dataset.init();
    defer dataset.deinit(allocator);

    for (results, 0..) |*result, index| {
        const emb = try result.*;
        result.* = error.Canceled;
        owned[index] = emb;
        loaded += 1;

        const sign: zmnet.counters.Sign = if (index < negative_paths.len) .negative else .positive;
        try dataset.append(allocator, &owned[index], sign);
    }

    var prng = std.Random.DefaultPrng.init(0);
    const rng = prng.random();

    var split = try dataset.split(allocator, rng, train_percent);
    defer split[0].deinit(allocator);
    defer split[1].deinit(allocator);

    var predictor = try Predictor.init(allocator);
    defer predictor.deinit(allocator);

    try zmnet.trainers.train(
        Predictor,
        Accumulator,
        Dataset.Entry,
        allocator,
        &predictor,
        split[0].entries.items,
        rng,
        max_epochs,
        stdout,
    );

    const matrix = zmnet.evaluators.evaluate(Predictor, Dataset.Entry, predictor, split[1].entries.items);
    try zmnet.evaluators.printReport(stdout, matrix, config.negative.label, config.positive.label);
}

fn embedFileTask(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    out: *anyerror!Embedding,
    progress: *EmbedProgress,
) void {
    out.* = embedFile(allocator, io, path);
    progress.tick(io);
}

fn embedFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Embedding {
    const bytes = try zmnet.collectors.readAligned(allocator, io, path);
    defer allocator.free(bytes);

    const tokens = Tokenizer.tokenize(bytes);
    return Embedding.init(allocator, tokens);
}

fn freePaths(allocator: std.mem.Allocator, paths: [][]u8) void {
    for (paths) |path| allocator.free(path);
    allocator.free(paths);
}

const EmbedProgress = struct {
    writer: *std.Io.Writer,
    mutex: std.Io.Mutex = .init,
    completed: std.atomic.Value(usize) = .init(0),
    total: usize,

    fn tick(self: *EmbedProgress, io: std.Io) void {
        const done = self.completed.fetchAdd(1, .monotonic) + 1;
        if (done != self.total and done % 16 != 0) return;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const current = self.completed.load(.monotonic);
        self.writer.print("\rembedding: {d}/{d}", .{ current, self.total }) catch {};
        self.writer.flush() catch {};
    }
};
