# SliceCast

SliceCast is a lossless research codec for 4D fMRI. It fits a temporal trend
at each voxel and learns a shared correction from previously decoded slices.
The encoder and decoder compute the same weights independently. The temporal
model is in [core/online.hpp](core/online.hpp), and [core/engine.hpp](core/engine.hpp)
combines it with the local predictor and residual coder.

## Build and run

Use Python 3.10+, NumPy, a C++20 compiler (`g++` on PATH or set `CXX`), and
an x86-64-v3 CPU with AVX2 and FMA. Tested on Windows with MinGW-w64 GCC 16.2.
Use matching encoder and decoder builds. Floating-point reproducibility across
toolchains and architectures has not been established.

```sh
python -m pip install numpy
python build.py
python tests/roundtrip.py
python slicecast.py encode scan.nii.gz scan.sc
python slicecast.py decode scan.sc restored.nii
```

The test generates synthetic inputs locally. The CLI refuses to overwrite files.
Use `--threads 1` through `--threads 4` to control concurrency across slice groups.

## Input and output

- Single-file little-endian NIfTI-1 (`.nii` or `.nii.gz`), four dimensions,
  stored int16 or uint16. This release covers the long-series profile only.
- 64–512 frames, X and Y at least 8, each dimension at most 4096, up to
  150 million voxels. The volume is processed in memory.
- Decoding restores the uncompressed `.nii` byte for byte, including its header,
  extensions and trailing bytes. The original gzip wrapper is discarded.
- Use trusted files only. Headers can contain identifying information.
  Temporary files and compressed streams are unencrypted. No anonymization is performed.

## Encoder modes

The default is `--mode R`. Each invocation encodes one mode. The decoder reads it
from the stream. Sampled modes use up to 512 raster sites per slice.

| Mode | Temporal features and training history |
| --- | --- |
| R | V plus a learned correction, with previous statistics weighted by 0.75 at each update |
| J | Local predictor without the added trend or correction |
| V | J plus linear temporal extrapolation |
| I | Like R, trained on the immediately preceding slice only |
| Q | Like I, distributing 512 samples over four previous slices after warmup |
| W | Like R, with detrended, time-permuted training traces |
| G | Like I, using every in-plane site |
| H | Like R, using every in-plane site |

Released under the [MIT License](LICENSE).
