"""Lossless compression of 4D integer NIfTI-1 volumes."""
import argparse
import gzip
import hashlib
import math
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HEAD = struct.Struct("<4s5IQ")
DESC = struct.Struct("<4sBBq32s")
SIDE = struct.Struct("<4sI")
MODES = "RJVIQWGH"
TYPES = {4: (3, "<i2"), 512: (2, "<u2")}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def header(data):
    check(len(data) >= 352 and data[344:348] == b"n+1\0"
          and struct.unpack_from("<i", data)[0] == 348, "Expected little-endian NIfTI-1")
    dims = struct.unpack_from("<8h", data, 40)
    shape = dims[4:0:-1]  # T, Z, Y, X in C order
    check(dims[0] == 4 and all(1 <= d <= 4096 for d in shape)
          and 64 <= shape[0] <= 512 and min(shape[2:]) >= 8
          and math.prod(shape) <= 150_000_000, "Unsupported volume dimensions")
    code, bits = struct.unpack_from("<hh", data, 70)
    check(code in TYPES and bits == 16, "Expected int16 or uint16")
    start = struct.unpack_from("<f", data, 108)[0]
    check(start.is_integer() and 352 <= start <= len(data), "Invalid voxel offset")
    return shape, TYPES[code], int(start)


def native(work, shape, threads, mode=None):
    exe = "dec_core.exe" if mode is None else "enc_core.exe"
    cmd = [str(ROOT / exe), *map(str, shape), str(threads)]
    if mode is not None:
        cmd.append(mode)
    subprocess.run(cmd, cwd=work, check=True, stdout=subprocess.DEVNULL)


def magic(mode):
    return b"NIC2" if mode == "J" else b"JTC1"


def encode(source, target, threads, mode):
    raw = source.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    shape, (tag, dtype), start = header(raw)
    end = start + 2 * math.prod(shape)
    check(end <= len(raw), "Truncated voxel array")
    voxels = np.frombuffer(raw, dtype, math.prod(shape), start).reshape(shape)
    lo = int(voxels.min())
    meta = (DESC.pack(b"ARY1", tag, 0, lo, hashlib.sha256(voxels).digest())
            + SIDE.pack(b"NII1", start) + raw[:start] + raw[end:])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with (work / "input").open("wb") as f:
            for frame in voxels:
                (frame.astype(np.int32) - lo).astype("<u2").tofile(f)
        native(work, shape, threads, mode)
        body = (work / ("body_" + mode)).read_bytes()
    head = HEAD.pack(magic(mode), *shape, len(meta), len(body))
    crc = 0
    with target.open("xb") as f:
        for block in (head, body, meta):
            f.write(block)
            crc = zlib.crc32(block, crc)
        f.write(struct.pack("<I", crc))


def decode(source, target, threads):
    raw = memoryview(source.read_bytes())
    check(len(raw) >= HEAD.size + 4, "Truncated stream")
    sig, t, z, y, x, side, size = HEAD.unpack_from(raw)
    check(size >= 3 and side >= DESC.size + SIDE.size
          and len(raw) == HEAD.size + size + side + 4, "Invalid lengths")
    check(zlib.crc32(raw[:-4]) == struct.unpack_from("<I", raw, -4)[0], "CRC mismatch")
    body = raw[HEAD.size:HEAD.size + size]
    mode = chr(body[2])
    check(mode in MODES and sig == magic(mode), "Unknown stream format")
    meta = raw[HEAD.size + size:-4]
    desc, tag, axis, lo, digest = DESC.unpack_from(meta)
    kind, offset = SIDE.unpack_from(meta, DESC.size)
    data = meta[DESC.size + SIDE.size:]
    shape, (expected, dtype), start = header(data)
    check(desc == b"ARY1" and axis == 0 and kind == b"NII1" and tag == expected
          and offset == start and shape == (t, z, y, x), "Inconsistent metadata")
    limits = np.iinfo(dtype)
    check(limits.min <= lo <= limits.max, "Invalid voxel minimum")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "body").write_bytes(body)
        native(work, shape, threads)
        values = np.fromfile(work / "output", dtype="<u2").reshape(shape)
    check(int(values.max()) + lo <= limits.max, "Voxel overflow")
    voxels = np.empty(shape, dtype=dtype)
    for i, frame in enumerate(values):
        voxels[i] = frame.astype(np.int32) + lo
    check(hashlib.sha256(voxels).digest() == digest, "Voxel checksum mismatch")
    with target.open("xb") as f:
        f.write(data[:start])
        voxels.tofile(f)
        f.write(data[start:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("encode", "decode"):
        cmd = commands.add_parser(action)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--threads", type=int, default=4)
        if action == "encode":
            cmd.add_argument("--mode", choices=list(MODES), default="R")
    args = parser.parse_args()
    try:
        check(1 <= args.threads <= 32, "Expected 1 to 32 threads")
        check(not args.output.exists(), "Output already exists")
        if args.action == "encode":
            encode(args.input, args.output, args.threads, args.mode)
        else:
            check(args.output.suffix.lower() == ".nii", "Decode to an uncompressed .nii file")
            decode(args.input, args.output, args.threads)
        print(f"{args.output.name} ({args.output.stat().st_size} bytes)")
    except (OSError, ValueError, EOFError, zlib.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
