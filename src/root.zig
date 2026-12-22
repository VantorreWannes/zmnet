const std = @import("std");

pub fn FingerprintId(comptime size: usize) type {
    if (size == 0) @compileError("size must be > 0");

    return struct {
        const Fingerprint = @This();

        pub const Sign = enum(i2) {
            positive = 1,
            negative = -1,

            pub fn fromBool(boolean: bool) Sign {
                return if (boolean) .positive else .negative;
            }
        };

        values: [size]Sign,

        pub fn init(random: std.Random) Fingerprint {
            var values: [size]Sign = undefined;
            for (&values) |*value| value.* = Sign.fromBool(random.boolean());
            return .{ .values = values };
        }

        pub fn permuted(self: Fingerprint) Fingerprint {
            var values: [size]Sign = undefined;
            values[0] = self.values[size - 1];
            @memcpy(
                values[1..],
                self.values[0 .. size - 1],
            );
            return .{ .values = values };
        }

        pub const Row = struct {
            values: [size]isize,

            pub fn init() Row {
                return .{ .values = @splat(0) };
            }

            pub fn add(self: *Row, fingerprint: Fingerprint) void {
                for (&self.values, fingerprint.values) |*count, current| count.* += @backingInt(current);
            }

            pub fn isEmpty(self: Row) bool {
                for (self.values) |r| if (r != 0) return false;
                return true;
            }
        };

        pub const Accumulator = struct {
            counts: [size]isize,

            pub fn init() Accumulator {
                return .{ .counts = @splat(0) };
            }

            pub fn addSum(self: *Accumulator, fingerprint: Fingerprint, sign: Sign) void {
                for (&self.counts, fingerprint.values) |*count, current| {
                    count.* += @backingInt(current) * @backingInt(sign);
                }
            }

            pub fn addProduct(self: *Accumulator, fingerprint: Fingerprint, row: Row) void {
                for (&self.counts, fingerprint.values, row.values) |*count, fingerprint_value, row_value| {
                    count.* += @backingInt(fingerprint_value) * row_value;
                }
            }

            pub fn dotProduct(self: *const Accumulator, fingerprint: Fingerprint) isize {
                var total: isize = 0;
                for (self.counts, fingerprint.values) |count, value| {
                    total += count * @backingInt(value);
                }
                return total;
            }

            pub fn finish(self: *const Accumulator) Fingerprint {
                var out: Fingerprint = undefined;
                for (self.counts, &out.values, 0..) |count, *value, index| {
                    value.* = if (count > 0 or (count == 0 and index % 2 == 0)) .positive else .negative;
                }
                return out;
            }
        };

        pub const PairMap = struct {
            values: [256][256]bool,

            pub fn init(bytes: []const u8) PairMap {
                var values: [256][256]bool = @splat(@as([256]bool, @splat(false)));
                if (bytes.len >= 2) {
                    for (bytes[0 .. bytes.len - 1], bytes[1..]) |first, second| values[first][second] = true;
                }
                return .{ .values = values };
            }

            pub fn contains(self: *const PairMap, first: u8, second: u8) bool {
                return self.values[first][second];
            }
        };

        pub const Alphabet = struct {
            base: [256]Fingerprint,
            shifted: [256]Fingerprint,

            pub fn init(allocator: std.mem.Allocator, random: std.Random) !*Alphabet {
                const self = try allocator.create(Alphabet);
                for (&self.base, &self.shifted) |*base_value, *shifted_value| {
                    base_value.* = Fingerprint.init(random);
                    shifted_value.* = base_value.permuted();
                }
                return self;
            }

            pub fn deinit(self: *Alphabet, allocator: std.mem.Allocator) void {
                allocator.destroy(self);
            }
        };

        pub const ByteEncoder = struct {
            alphabet: *Alphabet,

            pub fn init(allocator: std.mem.Allocator, random: std.Random) !ByteEncoder {
                return .{ .alphabet = try Alphabet.init(allocator, random) };
            }

            pub fn deinit(self: *ByteEncoder, allocator: std.mem.Allocator) void {
                self.alphabet.deinit(allocator);
            }

            pub fn encode(self: *const ByteEncoder, bytes: []const u8) Fingerprint {
                const pairs = PairMap.init(bytes);
                return self.encodePairs(&pairs);
            }

            pub fn encodePairs(self: *const ByteEncoder, pairs: *const PairMap) Fingerprint {
                var accumulator = Accumulator.init();
                for (&self.alphabet.base, 0..) |*base, first| {
                    const row = self.buildRow(pairs, @intCast(first));
                    if (row.isEmpty()) continue;

                    accumulator.addProduct(base.*, row);
                }
                return accumulator.finish();
            }

            fn buildRow(self: *const ByteEncoder, pairs: *const PairMap, first: u8) Row {
                var row = Row.init();
                for (&self.alphabet.shifted, 0..) |*shifted, second| {
                    if (pairs.contains(first, @intCast(second))) row.add(shifted.*);
                }
                return row;
            }
        };
    };
}
