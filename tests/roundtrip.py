"""Exercise the public CLI using only generated NIfTI-1 data."""
import gzip
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CLI = Path(__file__).resolve().parents[1] / "slicecast.py"


def volume(unsigned):
    shape = (64, 20, 16, 32)
    head = bytearray(368)
    struct.pack_into("<i", head, 0, 348)
    struct.pack_into("<8h", head, 40, 4, *shape[::-1], 1, 1, 1)
    struct.pack_into("<hh", head, 70, 512 if unsigned else 4, 16)
    struct.pack_into("<8f", head, 76, *([1.] * 8))
    struct.pack_into("<f", head, 108, len(head))
    head[344:348] = b"n+1\0"
    head[348] = 1
    struct.pack_into("<ii8s", head, 352, 16, 6, b"example")
    array = np.random.default_rng(123).integers(-50, 51, shape, dtype=np.int16)
    array[1] = array[0]
    array[2] = array[0]
    array[2, :, 1, 1] += 1
    if unsigned:
        array = (array.astype(np.int32) + 32768).astype("<u2")
        array[0, 0, 0, :2] = [0, 65535]
    return bytes(head) + array.astype("<u2" if unsigned else "<i2").tobytes() + b"tail"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "input.nii.gz"
        cases = [(mode, False) for mode in "RJVIQWGH"] + [("R", True)]
        for i, (mode, unsigned) in enumerate(cases):
            expected = volume(unsigned)
            src.write_bytes(gzip.compress(expected))
            stream = root / f"{i}.sc"
            restored = root / f"{i}.nii"
            subprocess.run([sys.executable, CLI, "encode", src, stream, "--mode", mode], check=True)
            subprocess.run([sys.executable, CLI, "decode", stream, restored, "--threads", "1"],
                           check=True)
            if restored.read_bytes() != expected:
                raise AssertionError(f"Round trip failed for {mode}")
        damaged = bytearray(stream.read_bytes())
        damaged[50] ^= 1
        stream.write_bytes(damaged)
        out = root / "invalid.nii"
        result = subprocess.run([sys.executable, CLI, "decode", stream, out], capture_output=True)
        if result.returncode == 0 or b"CRC mismatch" not in result.stderr or out.exists():
            raise AssertionError("Corrupt stream was not rejected")
    print("All modes passed, including a uint16 range test and a corruption check.")


if __name__ == "__main__":
    main()
