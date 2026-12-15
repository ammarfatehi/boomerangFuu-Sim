# Rooms v1 observation reference

`v1_rooms.npz` contains only the numeric `observations` array. It records reset and 300 steps for six seats with 179 float32 inputs each. The reference was captured from unmodified release commit `bcf7a5b` on Ubuntu 24.04 ARM64 (glibc), with Rust 1.100.1 in release mode and NumPy 2.5.5. The SHA-256 of the uncompressed little-endian array is `f0022e26918645a2ac06f7185b7587582a8f444ec62afd69f4240499d1a01e2d`.

The previous reference was only a hash (`1d779ee0d2f38e6f578e3e164ebee4256981f449668da7105406edc64369714a`). It cannot identify which element differs. On the same ARM64 host, the glibc and musl builds differ by at most 1.1920929e-7. The test uses an absolute tolerance of 1e-6 across builds and requires exact bytes for default vs explicit v1 on the same build.

To inspect a candidate baseline, build the release with maturin and run this from the repository root. Review differences before replacing the fixture.

```python
import runpy
import numpy as np

test = runpy.run_path("tests/test_obs_v2.py")
observations = test["_rollout"](test["_make"](1))
np.savez_compressed("candidate.npz", observations=observations)
```
