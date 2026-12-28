const std = @import("std");

pub fn NumberHasher(comptime Data: type, comptime Hash: type, comptime seed: Data) type {
    const data_info = @typeInfo(Data);
    const hash_info = @typeInfo(Hash);
    const hash_size = @bitSizeOf(Hash);

    if (data_info != .int or data_info.int.signedness != .unsigned)
        @compileError("NumberHasher requires an unsigned integer Data type, got: " ++ @typeName(Data));
    if (hash_info != .int or hash_info.int.signedness != .unsigned)
        @compileError("NumberHasher requires an unsigned integer Hash type, got: " ++ @typeName(Hash));

    return struct {
        const PRIME: Hash = (fibonacciPrime(hash_size) ^ @as(Hash, seed)) | 1;
        const SHIFT = hash_size - hash_size;

        pub inline fn hash(data: Data) Hash {
            const mixed = @as(Hash, data) *% PRIME;
            const spread = if (hash_size >= 2) mixed ^ (mixed >> (hash_size / 2)) else mixed;
            return @truncate(spread >> SHIFT);
        }

        fn fibonacciPrime(comptime bits: comptime_int) comptime_int {
            const target: comptime_int = 5 << (2 * (bits - 1));
            var x: comptime_int = @as(comptime_int, 1) << (bits + 1);
            while (true) {
                const next = (x + target / x) >> 1;
                if (next >= x) break;
                x = next;
            }
            return (x - (@as(comptime_int, 1) << (bits - 1))) | 1;
        }
    };
}

test "hash" {
    {
        const Hasher = NumberHasher(u64, u16, 0);
        try std.testing.expectEqual(40503, Hasher.hash(1));
    }

    {
        const Hasher = NumberHasher(u64, u16, 1);
        try std.testing.expectEqual(40503, Hasher.hash(1));
    }
}
