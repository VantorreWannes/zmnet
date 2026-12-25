# zmnet

Grep by example.

zmnet is a small binary classifier written in pure Zig. When regex stops being enough and an LLM is overkill, you give it a folder of positive examples and a folder of negative examples, and it produces a single ~260 KB model file. From there you can run it offline on any CPU with no dependencies, no GPU, and no network.

Because it works directly on raw bytes, it does not care what your data is. Executables, scripts, logs, bytecode, and plain text all go through the same pipeline. A model is just one portable file you can copy around, share, or keep feeding new data to later.

## Build

```sh
zig build --release=fast
zig build test
```

## Usage

```sh
./zig-out/bin/zmnet train <positive_dir> <negative_dir> --model model.zmn
./zig-out/bin/zmnet find <path | -> --model model.zmn
```

`--model` can go before or after the positional arguments.

Training splits your files into train (70%), calibration (15%), and test (15%) sets, calibrates the decision threshold automatically, and prints metrics on the untouched test split before saving the model. If the file passed to `--model` already exists, zmnet loads it first and continues training from there.

Finding behaves like a Unix filter. Pass a file, a directory (walked recursively, regular files only), or `-` to read from stdin. Matches are printed to stdout, one per line, and the process exits `0` if anything matched or `1` if nothing did. That makes it easy to chain models together or drop zmnet straight into pipes, conditionals, and `xargs`:

```sh
./zig-out/bin/zmnet find ./incoming --model keep.zmn | xargs -r ./process.sh

cat build.log | ./zig-out/bin/zmnet find - --model known_issue.zmn && echo "matched"

./zig-out/bin/zmnet find ./files --model first.zmn \
  | xargs -r -I{} ./zig-out/bin/zmnet find {} --model second.zmn
```
