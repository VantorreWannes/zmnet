const std = @import("std");

fn mix64(x: u64) u64 {
    var z = x +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn mixIntoU64(comptime Int: type, initial: u64, value: Int) u64 {
    if (@bitSizeOf(Int) <= 64) return mix64(initial ^ @as(u64, value));
    var acc = initial;
    var remaining = value;
    comptime var bits = @bitSizeOf(Int);
    inline while (bits > 0) : (bits -= 64) {
        acc = mix64(acc ^ @as(u64, @truncate(remaining)));
        if (bits > 64) remaining >>= 64;
    }
    return acc;
}

fn expandFromU64(comptime Hash: type, state: u64) Hash {
    if (@bitSizeOf(Hash) <= 64) return @truncate(state);
    var out: Hash = 0;
    var current = state;
    comptime var shift: comptime_int = 0;
    inline while (shift < @bitSizeOf(Hash)) : (shift += 64) {
        current = mix64(current);
        out |= @as(Hash, current) << shift;
    }
    return out;
}

pub fn NumberHasher(comptime Data: type, comptime Hash: type, comptime seed: Data) type {
    const data_info = @typeInfo(Data);
    const hash_info = @typeInfo(Hash);

    if (data_info != .int or data_info.int.signedness != .unsigned)
        @compileError("NumberHasher requires an unsigned integer Data type, got: " ++ @typeName(Data));
    if (hash_info != .int or hash_info.int.signedness != .unsigned)
        @compileError("NumberHasher requires an unsigned integer Hash type, got: " ++ @typeName(Hash));
    if (@bitSizeOf(Data) == 0 or @bitSizeOf(Hash) == 0)
        @compileError("Data and Hash bit sizes must be greater than zero");

    return struct {
        const seed_state: u64 = mixIntoU64(Data, 0, seed);

        pub inline fn hash(data: Data) Hash {
            return expandFromU64(Hash, mixIntoU64(Data, seed_state, data));
        }
    };
}

test "hash differs across seeds" {
    const First = NumberHasher(u64, u16, 0);
    const Second = NumberHasher(u64, u16, 1);

    try std.testing.expect(First.hash(1) != Second.hash(1));
    try std.testing.expect(First.hash(0) != Second.hash(0));
}

test "hash mixes high bits into low bits" {
    const Hasher = NumberHasher(u32, u32, 0);

    try std.testing.expect(Hasher.hash(0x00000001) & 0xFFFF != Hasher.hash(0x01000001) & 0xFFFF);
}

test "hash supports Hash larger than Data" {
    const SmallToLarge = NumberHasher(u16, u64, 0);
    const Wide = NumberHasher(u32, u128, 0);

    try std.testing.expect(SmallToLarge.hash(1) != SmallToLarge.hash(2));
    try std.testing.expect(Wide.hash(1) >> 64 != 0);
}