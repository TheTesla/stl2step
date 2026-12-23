# Notes for AI assistants

`stl2step` reverse engineers STL meshes into STEP. Read
`docs/en/algorithm.md` before changing the core, `docs/en/development.md` for
structure and commands.

## Commands

```bash
maturin develop --release     # after every change of Rust code
python -m pytest -q           # about 2.5 minutes, most of it OpenCASCADE
cargo test --release
ruff check . && ruff format --check .
python benchmarks/run.py --no-verify   # face counts and times only
```

## Rules

* Repository language is English. Every page in `docs/en` and `README.md` has a
  German counterpart; change both.
* The core must not depend on a CAD kernel. OpenCASCADE is only for
  verification and for generating examples.
* Special before general, exact before tolerant. Do not loosen the exact stage
  to rescue a noisy part; improve the tolerant stage.
* A change of recognition needs both mesh types: CAD meshes (`examples/stl`,
  few exact rings) and iso-surface meshes (reference parts, scattered points,
  stray vertices). Improving one has repeatedly broken the other.
* Judge results by `--verify` and face counts, not by the face count alone.
  A face that OpenCASCADE cannot mesh is a defect of the converter.
* `tests/resources` and `experiments` belong to the author.

## Known weak points

* Blends between surfaces fall into many freeform patches.
* Single triangles remain along truncated sharp edges of iso-surface meshes.
* `Torus` and `BSpline` faces with contours touching themselves are sometimes
  invalid for OpenCASCADE.
