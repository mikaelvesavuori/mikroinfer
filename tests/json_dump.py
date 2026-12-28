#!/usr/bin/env python3
"""Canonical JSON dump matching tests/json_dump.c, for cross-checking src/json.c
against Python's json module (the reference used by the Eye artifact tooling).

Canonical form: sorted object keys, no insignificant whitespace, minimal
string escaping, numbers as exact hex doubles.
"""

import json
import math
import sys

def dump(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):  # json.load keeps ints as ints; coerce to f64 hex
        v = float(v)
    if isinstance(v, float):
        if v == 0:
            return ("-0x0.0p+0" if math.copysign(1.0, v) < 0 else "0x0.0p+0")
        return v.hex()
    if isinstance(v, str):
        out = ['"']
        for ch in v:
            o = ord(ch)
            if ch == '"':
                out.append('\\"')
            elif ch == "\\":
                out.append("\\\\")
            elif ch == "\b":
                out.append("\\b")
            elif ch == "\f":
                out.append("\\f")
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif o < 0x20:
                out.append("\\u%04x" % o)
            else:
                out.append(ch)
        out.append('"')
        return "".join(out)
    if isinstance(v, list):
        return "[" + ",".join(dump(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(
            dump(k) + ":" + dump(v[k]) for k in sorted(v)
        ) + "}"
    raise TypeError(f"unhandled type {type(v)}")

def main():
    path = sys.argv[1]
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        v = json.loads(data)  # strict: rejects NaN/Infinity/trailing garbage
    except Exception as e:
        print(f"parse error: {e}", file=sys.stderr)
        sys.exit(1)
    print(dump(v))

if __name__ == "__main__":
    main()
