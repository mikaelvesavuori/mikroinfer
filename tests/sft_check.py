#!/usr/bin/env python3
"""Reference side of tests/sft_check.c — independent implementation of the
format using only struct + json. Prints "count N" then one line per tensor in
header order:
  tensor <name> ndim D shape ... numel N fnvh H fnvt H"""

import json
import struct
import sys

FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1

def fnv1a(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return h

def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        names = [k for k in header if k != "__metadata__"]
        print(f"count {len(names)}")
        for name in names:
            t = header[name]
            shape = t["shape"]
            numel = 1
            for d in shape:
                numel *= d
            begin, end = t["data_offsets"]
            assert end - begin == numel * 4, f"span mismatch for {name}"
            assert t["dtype"] == "F32"
            f.seek(8 + header_len + begin)
            raw = f.read(end - begin)
            head = raw[:4096]
            tail = raw[-4096:]
            print(f"tensor {name} ndim {len(shape)} shape {' '.join(map(str, shape))} numel {numel} fnvh {fnv1a(head)} fnvt {fnv1a(tail)}")

if __name__ == "__main__":
    main()
