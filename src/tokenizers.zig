const std = @import("std");

fn requireUnsignedInt(comptime Token: type) void {
    const info = @typeInfo(Token);
    if (info != .int or info.int.signedness != .unsigned) {
        @compileError("WordTokenizer requires an unsigned integer Word type, got: " ++ @typeName(Token));
    }
    if (@bitSizeOf(Token) == 0) {
        @compileError("Word bit size must be more than zero");
    }
}

pub fn WordTokenizer(comptime Token: type) type {
    requireUnsignedInt(Token);

    return struct {
        const Self = @This();

        pub const Stream = struct {
            window: Token = 0,
            seen: usize = 0,

            pub inline fn push(self: *Stream, byte: u8) ?Token {
                if (@sizeOf(Token) == 1) return @as(Token, byte);
                const shift = comptime @bitSizeOf(Token) - 8;
                self.window = (self.window >> 8) | (@as(Token, byte) << shift);
                self.seen += 1;
                return if (self.seen >= @sizeOf(Token)) self.window else null;
            }
        };

        bytes: []const u8,
        index: usize = 0,

        pub fn init(bytes: []const u8) Self {
            return .{ .bytes = bytes };
        }

        pub fn next(self: *Self) ?Token {
            const size = @sizeOf(Token);
            if (self.index + size > self.bytes.len) return null;
            const token = std.mem.readInt(Token, self.bytes[self.index..][0..size], .little);
            self.index += 1;
            return token;
        }
    };
}

test "stream matches slice tokenizer across chunk splits" {
    const data = [_]u8{ 1, 2, 3, 4, 5, 6 };
    var stream = WordTokenizer(u32).Stream{};
    var slice_tokenizer = WordTokenizer(u32).init(&data);

    for (data) |byte| {
        if (stream.push(byte)) |token| {
            try std.testing.expectEqual(slice_tokenizer.next(), token);
        }
    }
    try std.testing.expectEqual(@as(?u32, null), slice_tokenizer.next());
}
