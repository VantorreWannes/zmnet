# zmnet

A small linear classifier in Zig that separates two folders of files (for example benign and malicious) using adjacent byte pairs and a perceptron.

## What it does

1. Reads every file in two labeled folders.
2. Extracts the set of adjacent byte pairs `(first, second)` from each file.
3. Maps each byte value to a random sign fingerprint of dimension 8192 and combines them per pair.
4. Trains a perceptron on an 80/20 train/eval split.
5. Prints a confusion matrix, accuracy, precision, recall, F1, and MCC.

Note: it does not parse or match regexes or rule sets. It only looks at raw byte pair transitions.

## Building

Requires a Zig toolchain matching the APIs in the source.

```sh
zig build --release=fast
```

## Usage

```sh
zmnet --negative <neg_label> <neg_folder> --positive <pos_label> <pos_folder>
```

Example:

```sh
zmnet --negative benign ./samples/benign --positive malicious ./samples/malicious
```

Both flags are required. Folders are walked recursively and only regular files are read.
