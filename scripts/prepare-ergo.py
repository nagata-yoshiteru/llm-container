#!/usr/bin/env python3
"""Assemble a llama.cpp Ergo GGUF from ggml-org dense weights and antirez experts."""
import argparse
import hashlib
import os
import struct
import tempfile
from dataclasses import dataclass
from math import prod
from pathlib import Path

SOURCE = "Ergo-IQ2_XXS-Q2_K.gguf"
DENSE = "Ergo-MXFP4-00007-of-00007.gguf"
OUTPUT = "Ergo-IQ2_XXS-Q2_K-llama.gguf"
HEADER_HASH = "eb7f5d4cd96bf77bdf9f6606baa3dbdc1cd51f93a11b7295bd2979432fac575f"


# Entries give (weights per GGML block, bytes per block).
BLOCK_LAYOUT = {0: (1, 4), 30: (1, 2), 16: (256, 66), 10: (256, 84)}  # F32, BF16, IQ2_XXS, Q2_K


def unpack(stream, fmt):
    fmt = struct.Struct("<" + fmt)
    return fmt.unpack(stream.read(fmt.size))


def string(stream):
    return stream.read(unpack(stream, "Q")[0])


def skip_value(stream, kind, count=1):
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if kind in widths:
        stream.seek(widths[kind] * count, 1)
    elif kind == 8:
        for _ in range(count):
            stream.seek(unpack(stream, "Q")[0], 1)
    elif kind == 9 and count == 1:
        element, length = unpack(stream, "IQ")
        skip_value(stream, element, length)
    else:
        raise ValueError(f"Unsupported GGUF field type {kind}")


@dataclass
class Tensor:
    name: bytes
    shape: tuple
    kind: int
    offset: int

    def size(self):
        block, width = BLOCK_LAYOUT[self.kind]
        if self.shape[0] % block:
            raise ValueError(f"Invalid block dimensions for {self.name!r}")
        return prod(self.shape) // block * width


def align(offset, alignment=32):
    return (offset + alignment - 1) // alignment * alignment


def read_header(stream):
    if stream.read(4) != b"GGUF":
        raise ValueError("Expected GGUF")
    version, tensor_count, field_count = unpack(stream, "IQQ")
    if version != 3:
        raise ValueError(f"Unsupported GGUF version {version}")
    fields = []
    alignment = 32
    for _ in range(field_count):
        start = stream.tell()
        key = string(stream)
        kind, = unpack(stream, "I")
        if key == b"general.alignment":
            alignment, = unpack(stream, "I")
        else:
            skip_value(stream, kind)
        end = stream.tell()
        if not key.startswith(b"split.") and key != b"general.file_type":
            stream.seek(start)
            fields.append(stream.read(end - start))
    tensors = []
    for _ in range(tensor_count):
        name = string(stream)
        rank, = unpack(stream, "I")
        shape = unpack(stream, "Q" * rank)
        kind, offset = unpack(stream, "IQ")
        tensors.append(Tensor(name, shape, kind, offset))
    return fields, tensors, align(stream.tell(), alignment)


def copy_tensor(source, target, offset, length):
    source.seek(offset)
    while length:
        data = source.read(min(length, 16 << 20))
        if not data:
            raise EOFError("Truncated tensor payload")
        target.write(data)
        length -= len(data)


def assemble(model, cache):
    output = model / OUTPUT
    with (
        (cache / "ref").open("rb") as ref,
        (cache / DENSE).open("rb") as dense,
        (model / SOURCE).open("rb") as quant,
    ):
        if hashlib.file_digest(ref, "sha256").hexdigest() != HEADER_HASH:
            raise ValueError("Unexpected reference header")
        if os.fstat(quant.fileno()).st_size != 368112467968 or os.fstat(dense.fileno()).st_size != 46974267968:
            raise ValueError("Expected the complete pinned GGUF downloads")
        ref.seek(0)
        fields, _, _ = read_header(ref)
        _, dense_tensors, dense_base = read_header(dense)
        _, quant_tensors, quant_base = read_header(quant)
        experts = {f"blk.{i}.ffn_{p}_exps.weight".encode(): t
                   for i in range(1, 64) for p, t in (("up", 16), ("down", 10))}
        selected = [(dense, dense_base, t) for t in dense_tensors]
        for tensor in quant_tensors:
            if tensor.name in experts:
                if tensor.kind != experts.pop(tensor.name):
                    raise ValueError(f"Unexpected quantization for {tensor.name!r}")
            elif tensor.name != b"output_norm.weight":
                continue
            selected.append((quant, quant_base, tensor))
        names = {t.name for _, _, t in selected}
        if experts or len(selected) != 1149 or len(names) != len(selected):
            raise ValueError("Incomplete or duplicate Ergo tensors")
        directory = bytearray()
        offset = 0
        for source, base, t in selected:
            if base + t.offset + t.size() > os.fstat(source.fileno()).st_size:
                raise ValueError(f"Truncated source for {t.name!r}")
            directory += struct.pack("<Q", len(t.name)) + t.name
            directory += struct.pack("<I", len(t.shape)) + struct.pack("<" + "Q" * len(t.shape), *t.shape)
            directory += struct.pack("<IQ", t.kind, offset)
            offset = align(offset + t.size())
        header = b"GGUF" + struct.pack("<IQQ", 3, len(selected), len(fields)) + b"".join(fields) + directory
        expected_size = align(len(header)) + offset
        if output.exists() and output.stat().st_size == expected_size:
            with output.open("rb") as existing:
                if existing.read(len(header)) == header:
                    print(f"Already assembled: {output}")
                    return
        print(f"Assembling {expected_size / 2**30:.1f} GiB in {model}", flush=True)
        with tempfile.NamedTemporaryFile(dir=model, prefix=OUTPUT + ".", delete=False) as tmp:
            try:
                tmp.write(header)
                for source, base, t in selected:
                    tmp.write(bytes(align(tmp.tell()) - tmp.tell()))
                    copy_tensor(source, tmp, base + t.offset, t.size())
                tmp.flush()
                os.fsync(tmp.fileno())
                os.replace(tmp.name, output)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    assemble(args.model, args.cache)
