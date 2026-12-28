const std = @import("std");

inline fn isUnsignedInt(comptime Type: type) bool {
    const info = @typeInfo(Type);
    return info == .int and info.int.signedness == .unsigned;
}

pub fn WordTokenizer(comptime Word: type) type {
    if (!isUnsignedInt(Word)) @compileError("WordTokenizer requires an unsigned integer Word type, got: " ++ @typeName(Word));
    if (@bitSizeOf(Word) == 0) @compileError("Word bit size must be more than zero");
    const word_bytes = std.math.divCeil(usize, @bitSizeOf(Word), 8) catch unreachable;

    return struct {
        const Self = @This();

        index: usize,
        data: []const u8,

        pub inline fn init(slice: []const u8) Self {
            return .{ .index = 0, .data = slice };
        }

        pub inline fn next(self: *Self) ?Word {
            if (self.index + word_bytes > self.data.len) return null;
            const word = std.mem.readPackedInt(Word, self.data, self.index * 8, .little);
            self.index += 1;
            return word;
        }

        pub inline fn reset(self: *Self) void {
            self.index = 0;
        }
    };
}

test "WordTokenizer next" {
    {
        const Word = u16;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        var tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(0, next);
        }
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(null, next);
        }
    }

    {
        const Word = u32;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        var tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(0, next);
        }
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(null, next);
        }
    }

    {
        const Word = u64;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        var tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(0, next);
        }
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(null, next);
        }
    }

    {
        const Word = u128;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        var tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(0, next);
        }
        {
            const next = tokenizer.next();
            try std.testing.expectEqual(null, next);
        }
    }
}
