const std = @import("std");

fn validateWord(comptime Word: type) void {
    const info = @typeInfo(Word);
    if (info != .int or info.int.signedness != .unsigned)
        @compileError("Word must be an unsigned integer.");
    if (info.int.bits == 0 or info.int.bits % 8 != 0)
        @compileError("Word must contain a multiple of 8 bits.");
}

fn validateSize(comptime size: usize) void {
    if (size == 0) @compileError("size must be > 0.");
}

fn validatePowerOfTwo(comptime value: usize) void {
    if (value == 0 or !std.math.isPowerOfTwo(value))
        @compileError("value must be a non-zero power of two.");
}

pub const Sign = enum(i2) {
    negative = -1,
    positive = 1,

    pub fn fromBool(is_positive: bool) Sign {
        return if (is_positive) .positive else .negative;
    }

    pub fn asInt(self: Sign) isize {
        return @backingInt(self);
    }

    pub fn multiply(self: Sign, other: Sign) Sign {
        return @fromBackingInt(@intCast(@backingInt(self) * @backingInt(other)));
    }
};

fn signOnTie(index: usize) Sign {
    return if (index % 2 == 0) .positive else .negative;
}

fn majoritySign(count: isize, index: usize) Sign {
    if (count > 0) return .positive;
    if (count < 0) return .negative;
    return signOnTie(index);
}

fn buildByteToSignsTable() [256][8]Sign {
    @setEvalBranchQuota(10_000);
    var table: [256][8]Sign = undefined;
    for (&table, 0..) |*entry, byte_value| {
        var bits: u8 = @intCast(byte_value);
        for (entry) |*sign| {
            sign.* = Sign.fromBool((bits & 1) == 1);
            bits >>= 1;
        }
    }
    return table;
}

const byte_to_signs: [256][8]Sign = buildByteToSignsTable();

fn writeFullRandomBlock(destination: *[64]Sign, random_word: u64) void {
    const random_bytes: [8]u8 = @bitCast(random_word);
    inline for (0..8) |byte_index| {
        destination[byte_index * 8 ..][0..8].* = byte_to_signs[random_bytes[byte_index]];
    }
}

fn writePartialRandomBlock(destination: []Sign, random_word: u64) void {
    const random_bytes: [8]u8 = @bitCast(random_word);
    var offset: usize = 0;
    for (random_bytes) |random_byte| {
        if (offset >= destination.len) return;
        const copy_len = @min(destination.len - offset, 8);
        @memcpy(destination[offset..][0..copy_len], byte_to_signs[random_byte][0..copy_len]);
        offset += copy_len;
    }
}

pub fn WordReader(comptime Word: type) type {
    validateWord(Word);
    const bytes_per_word = @divExact(@bitSizeOf(Word), 8);

    return struct {
        pub fn countWords(bytes: []const u8) usize {
            return bytes.len / bytes_per_word;
        }

        pub fn readWordAt(bytes: []const u8, word_index: usize) Word {
            const byte_offset = word_index * bytes_per_word;
            return std.mem.readInt(Word, bytes[byte_offset..][0..bytes_per_word], .little);
        }
    };
}

pub fn WordPair(comptime Word: type) type {
    validateWord(Word);

    return struct {
        const Self = @This();

        first: Word,
        second: Word,

        pub fn lessThan(_: void, left: Self, right: Self) bool {
            if (left.first != right.first) return left.first < right.first;
            return left.second < right.second;
        }
    };
}

fn findGroupEnd(comptime Word: type, pairs: []const WordPair(Word), start_index: usize) usize {
    const group_first = pairs[start_index].first;
    var end_index = start_index + 1;
    while (end_index < pairs.len and pairs[end_index].first == group_first) {
        end_index += 1;
    }
    return end_index;
}

pub const BytePairSet = struct {
    second_bytes_by_first: [256]u256 = @splat(0),

    pub fn collectFromBytes(bytes: []const u8) BytePairSet {
        var set: BytePairSet = .{};
        if (bytes.len < 2) return set;

        for (bytes[0 .. bytes.len - 1], bytes[1..]) |first, second| {
            set.second_bytes_by_first[first] |= @as(u256, 1) << second;
        }
        return set;
    }

    pub fn hasPairsFor(self: *const BytePairSet, first_byte: usize) bool {
        return self.second_bytes_by_first[first_byte] != 0;
    }
};

pub fn PairSet(comptime Word: type) type {
    validateWord(Word);
    const Reader = WordReader(Word);
    const Pair = WordPair(Word);

    return struct {
        const Self = @This();

        seen_pairs: std.AutoHashMapUnmanaged(Pair, void) = .empty,

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.seen_pairs.deinit(allocator);
        }

        pub fn insert(self: *Self, allocator: std.mem.Allocator, pair: Pair) !void {
            try self.seen_pairs.put(allocator, pair, {});
        }

        pub fn collectFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Self {
            var set: Self = .{};
            errdefer set.deinit(allocator);

            const word_count = Reader.countWords(bytes);
            if (word_count < 2) return set;

            for (0..word_count - 1) |index| {
                const pair: Pair = .{
                    .first = Reader.readWordAt(bytes, index),
                    .second = Reader.readWordAt(bytes, index + 1),
                };
                try set.insert(allocator, pair);
            }
            return set;
        }

        pub fn toSortedSlice(self: *const Self, allocator: std.mem.Allocator) ![]Pair {
            const pairs = try allocator.alloc(Pair, self.seen_pairs.count());
            var iterator = self.seen_pairs.keyIterator();
            for (pairs) |*destination| {
                destination.* = iterator.next().?.*;
            }
            std.mem.sort(Pair, pairs, {}, Pair.lessThan);
            return pairs;
        }
    };
}

pub fn Fingerprint(comptime size: usize) type {
    validateSize(size);

    return struct {
        const Self = @This();

        values: [size]Sign,

        pub fn init(values: [size]Sign) Self {
            return .{ .values = values };
        }

        pub fn fillFromRandom(self: *Self, random: std.Random) void {
            var offset: usize = 0;
            while (offset + 64 <= size) : (offset += 64) {
                writeFullRandomBlock(self.values[offset..][0..64], random.int(u64));
            }
            if (offset < size) {
                writePartialRandomBlock(self.values[offset..], random.int(u64));
            }
        }

        pub fn fromRandom(random: std.Random) Self {
            var fingerprint: Self = undefined;
            fingerprint.fillFromRandom(random);
            return fingerprint;
        }

        pub fn permuted(self: *const Self) Self {
            var values: [size]Sign = undefined;
            values[0] = self.values[size - 1];
            @memcpy(values[1..], self.values[0 .. size - 1]);
            return .{ .values = values };
        }

        pub fn boundWith(self: *const Self, other: *const Self) Self {
            var values: [size]Sign = undefined;
            for (&values, self.values, other.values) |*result, left, right| {
                result.* = left.multiply(right);
            }
            return .{ .values = values };
        }

        pub fn dotProduct(self: *const Self, other: *const Self) isize {
            var total: isize = 0;
            for (self.values, other.values) |left, right| {
                total += left.asInt() * right.asInt();
            }
            return total;
        }
    };
}

pub fn WordHasher(comptime Word: type, comptime size: usize) type {
    validateWord(Word);
    validateSize(size);
    const Fp = Fingerprint(size);

    return struct {
        pub fn hashWord(seed: u64, word: Word) u64 {
            return std.hash.Wyhash.hash(seed, std.mem.asBytes(&word));
        }

        pub fn createPrng(hash: u64) std.Random.DefaultPrng {
            return std.Random.DefaultPrng.init(hash);
        }

        pub fn fillFromHash(destination: *Fp, hash: u64) void {
            var prng = createPrng(hash);
            destination.fillFromRandom(prng.random());
        }

        pub fn fillFor(destination: *Fp, seed: u64, word: Word) void {
            fillFromHash(destination, hashWord(seed, word));
        }
    };
}

pub fn ByteFingerprintCache(comptime size: usize) type {
    validateSize(size);
    const Fp = Fingerprint(size);
    const Hasher = WordHasher(u8, size);

    return struct {
        const Self = @This();

        fingerprints: [256]Fp,

        pub fn init(allocator: std.mem.Allocator, seed: u64) !*Self {
            const self = try allocator.create(Self);
            for (&self.fingerprints, 0..) |*destination, byte_value| {
                Hasher.fillFor(destination, seed, @intCast(byte_value));
            }
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.destroy(self);
        }

        pub fn get(self: *const Self, byte_value: u8) *const Fp {
            return &self.fingerprints[byte_value];
        }
    };
}

pub fn DirectMappedFingerprintCache(comptime Word: type, comptime size: usize, comptime slot_count: usize) type {
    validateWord(Word);
    validateSize(size);
    validatePowerOfTwo(slot_count);
    const Fp = Fingerprint(size);
    const Hasher = WordHasher(Word, size);

    const CacheEntry = struct {
        word: ?Word,
        fingerprint: Fp,
    };

    return struct {
        const Self = @This();

        seed: u64,
        entries: [slot_count]CacheEntry,

        pub fn init(allocator: std.mem.Allocator, seed: u64) !*Self {
            const self = try allocator.create(Self);
            self.seed = seed;
            for (&self.entries) |*entry| {
                entry.word = null;
            }
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.destroy(self);
        }

        fn slotIndexFor(hash: u64) usize {
            return @intCast(hash & (slot_count - 1));
        }

        pub fn getOrCreate(self: *Self, word: Word) *const Fp {
            const hash = Hasher.hashWord(self.seed, word);
            const entry = &self.entries[slotIndexFor(hash)];
            if (entry.word != word) {
                Hasher.fillFromHash(&entry.fingerprint, hash);
                entry.word = word;
            }
            return &entry.fingerprint;
        }
    };
}

pub fn RowAccumulator(comptime size: usize) type {
    validateSize(size);
    const Fp = Fingerprint(size);

    return struct {
        const Self = @This();

        counts: [size]isize,

        pub fn init() Self {
            return .{ .counts = @splat(0) };
        }

        pub fn addShiftedFingerprint(self: *Self, fingerprint: *const Fp) void {
            self.counts[0] += fingerprint.values[size - 1].asInt();
            for (self.counts[1..], fingerprint.values[0 .. size - 1]) |*count, value| {
                count.* += value.asInt();
            }
        }
    };
}

pub fn Accumulator(comptime size: usize) type {
    validateSize(size);
    const Fp = Fingerprint(size);
    const ShiftedRow = RowAccumulator(size);

    return struct {
        const Self = @This();

        counts: [size]isize,

        pub fn init() Self {
            return .{ .counts = @splat(0) };
        }

        pub fn addScaled(self: *Self, fingerprint: *const Fp, sign: Sign) void {
            const scale = sign.asInt();
            for (&self.counts, fingerprint.values) |*count, value| {
                count.* += value.asInt() * scale;
            }
        }

        pub fn addProduct(self: *Self, fingerprint: *const Fp, row: *const ShiftedRow) void {
            for (&self.counts, fingerprint.values, row.counts) |*count, value, row_count| {
                count.* += value.asInt() * row_count;
            }
        }

        pub fn dotProduct(self: *const Self, fingerprint: *const Fp) isize {
            var total: isize = 0;
            for (self.counts, fingerprint.values) |count, value| {
                total += count * value.asInt();
            }
            return total;
        }

        pub fn toFingerprint(self: *const Self) Fp {
            var values: [size]Sign = undefined;
            for (self.counts, &values, 0..) |count, *out, index| {
                out.* = majoritySign(count, index);
            }
            return Fp.init(values);
        }
    };
}

pub fn ByteEncoder(comptime size: usize) type {
    validateSize(size);
    const Fp = Fingerprint(size);
    const Cache = ByteFingerprintCache(size);
    const ShiftedRow = RowAccumulator(size);
    const Acc = Accumulator(size);

    return struct {
        const Self = @This();

        cache: *Cache,

        pub fn init(allocator: std.mem.Allocator, seed: u64) !Self {
            return .{ .cache = try Cache.init(allocator, seed) };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.cache.deinit(allocator);
        }

        fn sumShiftedTargetsFor(self: *const Self, second_bytes_mask: u256) ShiftedRow {
            var row = ShiftedRow.init();
            const mask_parts: [4]u64 = @bitCast(second_bytes_mask);
            for (mask_parts, 0..) |part, part_index| {
                var remaining_bits = part;
                while (remaining_bits != 0) : (remaining_bits &= remaining_bits - 1) {
                    const second_byte: u8 = @intCast(part_index * 64 + @ctz(remaining_bits));
                    row.addShiftedFingerprint(self.cache.get(second_byte));
                }
            }
            return row;
        }

        pub fn encode(self: *const Self, allocator: std.mem.Allocator, bytes: []const u8) !Fp {
            _ = allocator;
            const pairs = BytePairSet.collectFromBytes(bytes);
            var accumulator = Acc.init();

            for (0..256) |first_byte| {
                if (!pairs.hasPairsFor(first_byte)) continue;
                const row = self.sumShiftedTargetsFor(pairs.second_bytes_by_first[first_byte]);
                accumulator.addProduct(self.cache.get(@intCast(first_byte)), &row);
            }
            return accumulator.toFingerprint();
        }
    };
}

pub fn WordEncoder(comptime Word: type, comptime size: usize) type {
    validateWord(Word);
    validateSize(size);
    const Fp = Fingerprint(size);
    const Pair = WordPair(Word);
    const Pairs = PairSet(Word);
    const Cache = DirectMappedFingerprintCache(Word, size, 512);
    const ShiftedRow = RowAccumulator(size);
    const Acc = Accumulator(size);

    return struct {
        const Self = @This();

        cache: *Cache,

        pub fn init(allocator: std.mem.Allocator, seed: u64) !Self {
            return .{ .cache = try Cache.init(allocator, seed) };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.cache.deinit(allocator);
        }

        fn sumShiftedTargetsForGroup(self: *const Self, group: []const Pair) ShiftedRow {
            var row = ShiftedRow.init();
            for (group) |pair| {
                row.addShiftedFingerprint(self.cache.getOrCreate(pair.second));
            }
            return row;
        }

        fn accumulateGroup(self: *const Self, group: []const Pair, accumulator: *Acc) void {
            const row = self.sumShiftedTargetsForGroup(group);
            const first_fingerprint = self.cache.getOrCreate(group[0].first);
            accumulator.addProduct(first_fingerprint, &row);
        }

        pub fn encode(self: *const Self, allocator: std.mem.Allocator, bytes: []const u8) !Fp {
            var pairs = try Pairs.collectFromBytes(allocator, bytes);
            defer pairs.deinit(allocator);

            const sorted_pairs = try pairs.toSortedSlice(allocator);
            defer allocator.free(sorted_pairs);

            var accumulator = Acc.init();
            var start_index: usize = 0;
            while (start_index < sorted_pairs.len) {
                const end_index = findGroupEnd(Word, sorted_pairs, start_index);
                self.accumulateGroup(sorted_pairs[start_index..end_index], &accumulator);
                start_index = end_index;
            }
            return accumulator.toFingerprint();
        }
    };
}

pub fn Encoder(comptime Word: type, comptime size: usize) type {
    validateWord(Word);
    validateSize(size);
    return if (Word == u8) ByteEncoder(size) else WordEncoder(Word, size);
}

pub fn PerceptronClassifier(comptime size: usize) type {
    validateSize(size);
    const Fp = Fingerprint(size);
    const Acc = Accumulator(size);

    return struct {
        const Self = @This();

        weights: Acc,

        pub fn init() Self {
            return .{ .weights = Acc.init() };
        }

        pub fn predict(self: *const Self, fingerprint: *const Fp) Sign {
            return if (self.weights.dotProduct(fingerprint) > 0) .positive else .negative;
        }

        pub fn updateOnMistake(self: *Self, fingerprint: *const Fp, actual: Sign) bool {
            if (self.predict(fingerprint) == actual) return false;
            self.weights.addScaled(fingerprint, actual);
            return true;
        }
    };
}
