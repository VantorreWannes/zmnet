const std = @import("std");

const golden_gamma: u64 = 0x9E3779B97F4A7C15;
const mix_multiplier_1: u64 = 0xBF58476D1CE4E5B9;
const mix_multiplier_2: u64 = 0x94D049BB133111EB;

fn mix64(value: u64) u64 {
    var mixed = value +% golden_gamma;
    mixed = (mixed ^ (mixed >> 30)) *% mix_multiplier_1;
    mixed = (mixed ^ (mixed >> 27)) *% mix_multiplier_2;
    return mixed ^ (mixed >> 31);
}

fn mixIntoU64(comptime Int: type, initial: u64, value: Int) u64 {
    if (@bitSizeOf(Int) <= 64) return mix64(initial ^ @as(u64, value));

    var state = initial;
    var remaining = value;
    comptime var bits = @bitSizeOf(Int);
    inline while (bits > 0) : (bits -= 64) {
        state = mix64(state ^ @as(u64, @truncate(remaining)));
        if (bits > 64) remaining >>= 64;
    }
    return state;
}

fn expandFromU64(comptime Hash: type, state: u64) Hash {
    if (@bitSizeOf(Hash) <= 64) return @truncate(state);

    var output: Hash = 0;
    var current = state;
    comptime var shift: comptime_int = 0;
    inline while (shift < @bitSizeOf(Hash)) : (shift += 64) {
        current = mix64(current);
        output |= @as(Hash, current) << shift;
    }
    return output;
}

fn requireUnsignedInt(comptime Int: type, comptime role: []const u8) void {
    const info = @typeInfo(Int);
    if (info != .int or info.int.signedness != .unsigned) {
        @compileError("NumberHasher requires an unsigned integer " ++ role ++ " type, got: " ++ @typeName(Int));
    }
    if (@bitSizeOf(Int) == 0) {
        @compileError(role ++ " bit size must be greater than zero");
    }
}

pub fn NumberHasher(comptime Data: type, comptime Hash: type, comptime seed: Data) type {
    requireUnsignedInt(Data, "Data");
    requireUnsignedInt(Hash, "Hash");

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