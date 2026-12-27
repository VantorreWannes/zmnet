const std = @import("std");
 
inline fn isUnsignedInt(comptime Type: type) bool {
    const info = @typeInfo(Type);
    return info == .int and info.int.signedness == .unsigned;
}

pub fn WordTokenizer(comptime Word: type) type {
    if (!isUnsignedInt(Word)) @compileError("WordTokenizer requires an unsigned integer Word type, got: " ++ @typeName(Word));
    if (@sizeOf(Word) == 0) @compileError("Word byte size must be more than zero");
    const word_size = @sizeOf(Word);

    return struct {
        const Self = @This();

        index: usize,
        data: []const u8,

        pub inline fn init(slice: []const u8) Self {
            return .{ .index = 0, .data = slice };
        }

        pub inline fn next(self: *Self) ?Word {
            if (self.index + word_size > self.data.len) return null;
            const word_bytes = self.data[self.index..][0..word_size];
            self.index += word_size;
            return std.mem.readInt(Word, word_bytes, .native);
        }

        pub inline fn reset(self: *Self) void {
            self.index = 0;
        }
    };
}

test "WordTokenizer init" {
    {
        const Word = u16;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        const tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        try std.testing.expectEqualSlices(u8, &data, tokenizer.data);
    }

    {
        const Word = u32;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        const tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        try std.testing.expectEqualSlices(u8, &data, tokenizer.data);
    }

    {
        const Word = u64;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        const tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        try std.testing.expectEqualSlices(u8, &data, tokenizer.data);
    }

    {
        const Word = u128;
        const Tokenizer = WordTokenizer(Word);
        const data: [@sizeOf(Word)]u8 = @splat(0);
        const tokenizer = Tokenizer.init(&data);
        try std.testing.expectEqual(0, tokenizer.index);
        try std.testing.expectEqualSlices(u8, &data, tokenizer.data);
    }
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
