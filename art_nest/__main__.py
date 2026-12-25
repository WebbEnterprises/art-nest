"""Portable, local-only no-overwrite CLI for ART Nest task arithmetic."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile

from .merge import merge, inventory, digest, signature


def _inside(a, b):
    return a == b or b in a.parents


def _input(value):
    path = Path(value).expanduser()
    if path.is_symlink():
        raise ValueError("Input symlinks are not accepted.")
    return path.resolve(strict=True)


def _publish_noreplace(source, destination):
    # Same-filesystem staging; Windows os.rename refuses existing targets.
    # Linux RENAME_NOREPLACE refuses a destination created after preflight.
    # Unsupported platforms fail closed rather than risk overwriting a checkpoint.
    if os.name == "nt":
        os.rename(source, destination)
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            raise OSError("Atomic no-replace directory rename unavailable.")
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        if fn(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return
    raise OSError("No-replace publication is supported on Linux and Windows only.")


def hatch(base, mom, dad, out, method, *, attested, progress=lambda *a: None):
    if attested is not True:
        raise ValueError("Attest common base lineage and rights to all inputs before hatching.")
    paths = [_input(value) for value in (base, mom, dad)]
    if len(set(paths)) != 3:
        raise ValueError("Select three distinct model folders.")
    if any(_inside(a, b) for a in paths for b in paths if a != b):
        raise ValueError("Input checkpoint folders must not contain each other.")
    requested = Path(out).expanduser()
    if os.path.lexists(requested):
        raise FileExistsError("Output already exists; refusing to overwrite.")
    destination = requested.parent.resolve(strict=True) / requested.name
    if not destination.parent.is_dir() or any(_inside(destination, path) or _inside(path, destination) for path in paths):
        raise ValueError("Output must be separate from all source checkpoints.")
    with tempfile.TemporaryDirectory(prefix=".nest-pending-", dir=destination.parent) as temp:
        pending = Path(temp) / "child"
        receipt = merge(*paths, pending, method, progress)
        if receipt["child_sha256"] != digest(pending / "model.safetensors"):
            raise ValueError("Saved child digest differs from receipt.")
        if signature(inventory(pending)) != signature(inventory(paths[0])):
            raise ValueError("Saved child signature differs from base.")
        _publish_noreplace(pending, destination)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local-only ART Nest: merge two full-precision checkpoints around their shared base.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--mom", "--parent-a", dest="mom", required=True)
    parser.add_argument("--dad", "--parent-b", dest="dad", required=True)
    parser.add_argument("--out", required=True, help="New directory, must not exist.")
    parser.add_argument("--method", choices=["add", "average"], required=True)
    parser.add_argument("--attest-shared-base", action="store_true", help="I have permission to use all three models, and both parents share this exact base.")
    args = parser.parse_args(argv)
    if not args.attest_shared_base:
        parser.error("--attest-shared-base is required")
    try:
        receipt = hatch(args.base, args.mom, args.dad, args.out, args.method, attested=True)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Nest did not release a child: {exc}\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
