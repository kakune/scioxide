#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate real derivatives and complex φ values via Kummer's M function."""

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
import struct

from mpmath import mp

ROOT = Path(__file__).resolve().parents[2] / "crates"
HEADER = """# mpmath 1.3.0 hyp1f1, 100 and 160 decimal digits, nearest-even IEEE hex
# derivative m = m! M(m+1, k+m+1, z)/(k+m)!, exact binary inputs
"""


def bits(x: float, width: int) -> int:
    return int.from_bytes(struct.pack(">f" if width == 32 else ">d", x), "big")


def number(raw: int, width: int) -> float:
    return struct.unpack(">f" if width == 32 else ">d", raw.to_bytes(width // 8, "big"))[0]


def rounded(x: mp.mpf, width: int) -> int:
    """Round directly to the destination spacing, including gradual underflow."""
    precision, floor = (24, -149) if width == 32 else (53, -1074)
    exponent = max(floor, mp.frexp(x)[1] - precision)
    # mpmath has no negative zero. Apply the sign after rounding the magnitude.
    units = mp.nint(mp.ldexp(abs(x), -exponent))
    magnitude = float(mp.ldexp(units, exponent))
    return bits(-magnitude if x < 0 else magnitude, width)


def points(k: int, width: int) -> list[float]:
    radius = k / 2 if width == 32 else k + 1
    boundaries = [0.125, 1.0, 2.0, 4.0, 8.0, 16.0, radius, 0.01 if k == 1 else 0.5]
    values = {0.0, 1e-30, 1e-8, 0.001, 0.1, 0.75, 1.5, 2.5, 3.5, 6.0, 8.0, 20.0, 50.0, 80.0}
    # Large roundoff in the differentiated forward recurrence near its switch.
    values.update([3.4375, 4.4375, 5.75, 6.375, 7.0625, 7.3125, 8.625, 10.875, 15.125])
    for b in boundaries:
        if b:
            values.update(number(bits(b, width) + i, width) for i in (-1, 0, 1))
    values.update(-x for x in sorted(values))
    # Sample negative derivative transitions, including high-error points
    # found by scanning binary64 inputs at multiples of 1/1024.
    if k:
        values.update(-j / 8 for j in range(9, 81))
        values.update(-j / 4 for j in range(41, 69))
        difficult = (4436, 6400, 7847, 8220, 9481, 10776, 10900, 12442, 13384, 16387, 16626, 18352)
        values.update(-j / 1024 for j in difficult)
    values.update([-1e6, -1e30, -1e150] if width == 64 else [-1e6, -1e30])
    if width == 64:
        values.update([math.nextafter(700, 0), 700.0, math.nextafter(700, 701), 709.0 + 6 * k])
    else:
        values.add(88.0 + 4 * k)
    return sorted({number(bits(x, width), width) for x in values})


def references(width: int, k: int, x: float, y: float, digits: int) -> list[int]:
    with mp.workdps(digits):
        z = mp.mpc(x, y) if y else mp.mpf(x)
        if y:
            v = mp.hyp1f1(1, k + 1, z) / math.factorial(k)
            return [rounded(v.real, width), rounded(v.imag, width)]
        return [
            rounded(mp.hyp1f1(m + 1, k + m + 1, z) * math.factorial(m) / math.factorial(k + m), width)
            for m in range(3)
        ]


def fixtures() -> tuple[str, str]:
    core = [HEADER + "# width k re im value_re value_im"]
    ad = [HEADER + "# width k x first second"]
    for width in (32, 64):
        for k in range(7):
            for x in points(k, width):
                for y in (0.0, 0.75) if abs(x) < 10 else (0.0,):
                    result = references(width, k, x, y, 160)
                    if references(width, k, x, y, 100) != result:
                        raise ValueError(f"unstable rounding at {width=} {k=} {x=} {y=}")
                    prefix = f"{width} {k} {bits(x, width):x}"
                    core.append(f"{prefix} {bits(y, width):x} {result[0]:x} {result[1] if y else 0:x}")
                    if not y:
                        ad.append(f"{prefix} {result[1]:x} {result[2]:x}")
    return "\n".join(core) + "\n", "\n".join(ad) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify both committed fixtures")
    mode.add_argument("--write", action="store_true", help="Replace both committed fixtures")
    args = parser.parse_args(argv)
    for crate, data in zip(("scioxide-core", "scioxide-ad"), fixtures(), strict=True):
        path = ROOT / crate / "tests/data/phi.txt"
        if args.write:
            path.write_text(data, encoding="utf-8")
        elif not path.is_file() or path.read_text(encoding="utf-8") != data:
            raise SystemExit(f"stale reference data in {path}")


if __name__ == "__main__":
    main()
