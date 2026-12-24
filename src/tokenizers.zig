const std = @import("std");

pub fn WordTokenizer(comptime Token: type) type {
    const word_info = @typeInfo(Token);
    const word_size = @bitSizeOf(Token);

    if (word_info != .int or word_info.int.signedness != .unsigned)
        @compileError("WordTokenizer requires an unsigned integer Word type, got: " ++ @typeName(Token));
    if (word_size == 0)
        @compileError("Word bit size must be more than zero");

    return struct {
        const Self = @This();

        pub fn tokenize(bytes: []align(32) const u8) []const Token {
            const items = bytes.len / @sizeOf(Token);
            return std.mem.bytesAsSlice(Token, bytes[0 .. items * @sizeOf(Token)]);
        }
    };
}

test "tokenize" {
    const data: [257]u8 align(32) = @splat(0);
    {
        const Tokenizer = WordTokenizer(u16);
        const tokens = Tokenizer.tokenize(&data);
        try std.testing.expectEqual(128, tokens.len);
    }
    {
        const Tokenizer = WordTokenizer(u32);
        const tokens = Tokenizer.tokenize(&data);
        try std.testing.expectEqual(64, tokens.len);
    }
    {
        const Tokenizer = WordTokenizer(u64);
        const tokens = Tokenizer.tokenize(&data);
        try std.testing.expectEqual(32, tokens.len);
    }
    {
        const Tokenizer = WordTokenizer(u128);
        const tokens = Tokenizer.tokenize(&data);
        try std.testing.expectEqual(16, tokens.len);
    }
}
