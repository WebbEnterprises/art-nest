"""Synthetic tensor-only tests. No loading models, training, inference or network."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import numpy as np

from art_nest.__main__ import hatch
from art_nest.merge import inventory, fingerprint, fp, DT, digest
from examples.make_fixture import create_family, write_fixture


def values(path):
    _, _, tensors = inventory(path)
    file, offset, dt, shape, size = tensors["fixture.weight"]
    a = np.memmap(file, mode="r", dtype=DT[dt][0], offset=offset, shape=tuple(shape))
    return fp(a, dt).copy()


class NestTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def family(self, dtype="F32"):
        f = self.root / dtype
        create_family(f, dtype)
        return [f / n for n in ("base", "parent-a", "parent-b")]

    def test_add_average_precision_receipts(self):
        for dtype in ("F32", "F16", "BF16"):
            paths = self.family(dtype)
            before = [fingerprint(x) for x in paths]
            for method, expected in [("add", [2, 5, 3, 4]), ("average", [1.5, 3.5, 3, 4])]:
                with self.subTest(dtype=dtype,method=method):
                    out = self.root / (dtype + method)
                    receipt = hatch(*paths, out, method, attested=True)
                    np.testing.assert_array_equal(values(out), expected)
                    self.assertEqual(receipt["method"], method)
                    self.assertEqual(receipt["parameters"], 4)
                    self.assertEqual(receipt["changed"], 2)
                    self.assertEqual(receipt["overlap"], 1)
                    self.assertEqual(receipt["opposing"], 1)
                    self.assertEqual(receipt["meaning_test"], "not run")
                    self.assertEqual(receipt["child_sha256"], digest(out / "model.safetensors"))
                    self.assertEqual(json.loads((out / "nest-lineage.json").read_text()), receipt)
                    self.assertEqual([fingerprint(x) for x in paths], before)

    def test_tokenizer_and_shape_mismatch_no_child(self):
        paths = self.family()
        for label, vals, tok in [("wrong-tok", [1, 2, 3, 4], "mismatch"), ("wrong-shape", [1, 2], "fictional-tokenizer-v1")]:
            bad = self.root / label
            write_fixture(bad, vals, tokenizer=tok)
            out = self.root / (label + "-out")
            with self.assertRaises(ValueError):
                hatch(paths[0], paths[1], bad, out, "add", attested=True)
            self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob(".nest-pending-*")), [])

    def test_existing_target_and_no_attestation(self):
        paths = self.family()
        out = self.root / "existing"
        out.mkdir()
        sentinel = out / "preserve"
        sentinel.write_text("do not overwrite")
        with self.assertRaises(FileExistsError):
            hatch(*paths, out, "add", attested=True)
        self.assertEqual(sentinel.read_text(), "do not overwrite")
        with self.assertRaises(ValueError):
            hatch(*paths, self.root / "unauthorized", "add", attested=False)

    def test_invalid_weights_and_duplicate_parent_no_release(self):
        paths = self.family()
        bad = self.root / "bad"
        write_fixture(bad, [1, 2, np.nan, 4])
        out = self.root / "nonfinite"
        with self.assertRaises(ValueError):
            hatch(paths[0], paths[1], bad, out, "add", attested=True)
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            hatch(paths[0], paths[0], paths[1], self.root / "duplicate", "add", attested=True)
        with self.assertRaises(ValueError):
            hatch(*paths, paths[0] / "inside", "add", attested=True)

    def test_publish_collision_preserved(self):
        paths = self.family()
        out = self.root / "late-collision"
        from art_nest import __main__ as cli
        real_publish = cli._publish_noreplace
        def collide(source, destination):
            destination.mkdir()
            (destination / "preserve").write_text("another caller")
            return real_publish(source, destination)
        with mock.patch.object(cli, "_publish_noreplace", side_effect=collide):
            with self.assertRaises(OSError):
                hatch(*paths, out, "add", attested=True)
        self.assertEqual((out / "preserve").read_text(), "another caller")
        self.assertEqual(list(self.root.glob(".nest-pending-*")), [])

    def test_source_symlink_denied(self):
        paths = self.family()
        alias = self.root / "link"
        try:
            alias.symlink_to(paths[0], target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlink not permitted on this host")
        with self.assertRaises(ValueError):
            hatch(alias, paths[1], paths[2], self.root / "linked", "add", attested=True)


if __name__ == "__main__":
    unittest.main()
