"""Create tiny fictional numeric fixtures, not pretrained or inference-capable models."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np

# Explicit little-endian bytes; the tiny fixture is intentionally not a real model.
def write_fixture(p, values, dtype="F32", tokenizer="fictional-tokenizer-v1"):
    p = Path(p)
    p.mkdir()
    (p / "config.json").write_text(json.dumps({"model_type": "nest_numeric_fixture", "hidden_size": len(values)}), encoding="utf-8")
    (p / "tokenizer.json").write_text(json.dumps({"fixture": tokenizer, "not_a_real_tokenizer": True}), encoding="utf-8")
    a = np.asarray(values, dtype="<f4")
    if dtype == "BF16":
        bits = a.view(np.uint32)
        a = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
    elif dtype == "F16":
        a = a.astype("<f2")
    elif dtype != "F32":
        raise ValueError("Unsupported fixture dtype")
    data = a.tobytes()
    header = json.dumps({"fixture.weight": {"dtype": dtype, "shape": [len(values)], "data_offsets": [0, len(data)]}}, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    (p / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)


def create_family(root, dtype="F32"):
    root = Path(root)
    root.mkdir()
    write_fixture(root / "base", [1, 2, 3, 4], dtype)
    write_fixture(root / "parent-a", [2, 2, 4, 4], dtype)
    write_fixture(root / "parent-b", [1, 5, 2, 4], dtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="A new directory for three numerical fixtures")
    parser.add_argument("--dtype", choices=["F32", "F16", "BF16"], default="F32")
    args = parser.parse_args()
    create_family(args.directory, args.dtype)
