const std = @import("std");
const zmnet = @import("zmnet");

const allocator = std.heap.wasm_allocator;

const dimensions = std.math.maxInt(u16);
const Token = u32;
const SampleWeight = f16;
const Counter = zmnet.counters.SignCounter(Token, f32, u32, dimensions);
const Embedding = zmnet.embedders.TokenEmbedding(Token, Counter, SampleWeight, dimensions);
const Predictor = zmnet.predictors.EmbeddingPredictor(Embedding);

const model_header_bytes = 24;

export fn alloc(len: usize) ?[*]u8 {
    const slice = allocator.alloc(u8, len) catch return null;
    return slice.ptr;
}

export fn free(ptr: [*]u8, len: usize) void {
    allocator.free(ptr[0..len]);
}

export fn modelNew() ?*anyopaque {
    const predictor = Predictor.init(allocator) catch return null;
    return boxPredictor(predictor);
}

export fn modelLoad(ptr: [*]const u8, len: usize) ?*anyopaque {
    var reader: std.Io.Reader = .fixed(ptr[0..len]);
    const predictor = zmnet.models.readPredictor(Predictor, allocator, &reader) catch return null;
    return boxPredictor(predictor);
}

export fn modelFree(handle: ?*anyopaque) void {
    const predictor = toPredictor(handle) orelse return;
    predictor.deinit(allocator);
    allocator.destroy(predictor);
}

export fn modelByteLen() usize {
    return model_header_bytes + dimensions * @sizeOf(f32);
}

export fn modelSave(handle: ?*anyopaque, out_ptr: [*]u8, out_len: usize) i32 {
    const predictor = toPredictor(handle) orelse return -1;
    var writer: std.Io.Writer = .fixed(out_ptr[0..out_len]);
    zmnet.models.writePredictor(Predictor, &writer, predictor.*) catch return -1;
    return @intCast(writer.buffered().len);
}

export fn modelScore(handle: ?*anyopaque, ptr: [*]const u8, len: usize) f32 {
    const predictor = toPredictor(handle) orelse return std.math.nan(f32);
    var sample = embedBytes(ptr[0..len]) catch return std.math.nan(f32);
    defer sample.deinit(allocator);
    return predictor.score(sample);
}

export fn modelPredict(handle: ?*anyopaque, ptr: [*]const u8, len: usize) i32 {
    const predictor = toPredictor(handle) orelse return 0;
    var sample = embedBytes(ptr[0..len]) catch return 0;
    defer sample.deinit(allocator);
    return switch (predictor.predict(sample)) {
        .positive => 1,
        .negative => -1,
    };
}

export fn modelLearn(
    handle: ?*anyopaque,
    ptr: [*]const u8,
    len: usize,
    positive: u8,
    class_weight: f32,
) i32 {
    const predictor = toPredictor(handle) orelse return -1;
    var sample = embedBytes(ptr[0..len]) catch return -1;
    defer sample.deinit(allocator);

    const label: zmnet.counters.Sign = if (positive != 0) .positive else .negative;
    return if (predictor.learn(sample, label, class_weight)) 1 else 0;
}

export fn modelThreshold(handle: ?*anyopaque) f32 {
    const predictor = toPredictor(handle) orelse return std.math.nan(f32);
    return predictor.threshold;
}

export fn modelSetThreshold(handle: ?*anyopaque, threshold: f32) void {
    const predictor = toPredictor(handle) orelse return;
    predictor.threshold = threshold;
}

fn toPredictor(handle: ?*anyopaque) ?*Predictor {
    const ptr = handle orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn boxPredictor(value: Predictor) ?*anyopaque {
    const boxed = allocator.create(Predictor) catch {
        var tmp = value;
        tmp.deinit(allocator);
        return null;
    };
    boxed.* = value;
    return boxed;
}

fn embedBytes(bytes: []const u8) !Embedding {
    var reader: std.Io.Reader = .fixed(bytes);
    return Embedding.init(allocator, &reader);
}