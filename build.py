"""Build both native SliceCast executables."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(decoder):
    compiler = os.getenv("CXX", "g++")
    flags = [
        "-std=c++20", "-O3", "-march=x86-64-v3", "-ffp-contract=off",
        "-fno-math-errno", "-pthread", "-Wall", "-Wextra", "-Wshadow", "-Wvla",
    ]
    if os.name == "nt":
        flags.append("-static")
    if decoder:
        flags.append("-DBUILD_DECODER")
    output = "dec_core.exe" if decoder else "enc_core.exe"
    subprocess.run([compiler, *flags, "driver.cpp", "-o", output], cwd=ROOT, check=True)


if __name__ == "__main__":
    build(decoder=False)
    build(decoder=True)
