"""Check the rounding, sampling and file handling of the φ reference generator."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mpmath import mp
from scripts.generators import phi


class PhiReferences(unittest.TestCase):
    def test_subnormal_halfway_cases_round_to_even(self) -> None:
        for width, floor in ((32, -149), (64, -1074)):
            half = mp.ldexp(mp.mpf(1), floor - 1)
            for n, expected in ((1, 0), (2, 1), (3, 2), (5, 2), (7, 4)):
                self.assertEqual(phi.rounded(n * half, width), expected)
                self.assertEqual(phi.rounded(-n * half, width), (1 << (width - 1)) | expected)

    def test_switches_and_immediate_neighbors(self) -> None:
        for width in (32, 64):
            for k in range(1, 7):
                points = phi.points(k, width)
                self.assertEqual(points, sorted(set(points)))
                self.assertIn(0.0, points)
                radius = k / 2 if width == 32 else k + 1
                for switch in (0.125, 1.0, 2.0, 4.0, 8.0, 16.0, radius):
                    for offset in (-1, 0, 1):
                        x = phi.number(phi.bits(switch, width) + offset, width)
                        self.assertIn(x, points)
                        self.assertIn(-x, points)

    def test_real_and_complex_reference_precision(self) -> None:
        for width in (32, 64):
            expected = [phi.bits(x, width) for x in (1.0, 0.5, 1.0 / 3.0)]
            self.assertEqual(phi.references(width, 1, 0.0, 0.0, 100), expected)
            for k, x, y in ((0, 0.0, 0.75), (2, -8.0, 0.0), (6, 0.125, 0.75)):
                self.assertEqual(
                    phi.references(width, k, x, y, 100),
                    phi.references(width, k, x, y, 160),
                )

    def test_explicit_mode_required_before_generation(self) -> None:
        with patch.object(phi, "fixtures") as generate, redirect_stderr(StringIO()):
            for argv in ([], ["--write", "--check"], ["--w"]):
                with self.assertRaises(SystemExit) as error:
                    phi.main(argv)
                self.assertEqual(error.exception.code, 2)
            generate.assert_not_called()

    def test_check_never_overwrites_stale_data(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch.object(phi, "ROOT", Path(directory)),
            patch.object(phi, "fixtures", return_value=("core", "ad")),
        ):
            for crate in ("scioxide-core", "scioxide-ad"):
                (phi.ROOT / crate / "tests/data").mkdir(parents=True)
            phi.main(["--write"])
            phi.main(["--check"])
            path = phi.ROOT / "scioxide-ad/tests/data/phi.txt"
            path.write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "scioxide-ad"):
                phi.main(["--check"])
            self.assertEqual(path.read_text(encoding="utf-8"), "stale")
