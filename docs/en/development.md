# Development

```
crates/stl2step/       core and command line program (only dependency: rayon)
crates/stl2step-py/    Python module stl2step._core (PyO3, stable ABI)
stl2step/              Python package: API, CLI, verification, implicit search
examples/generate.py   writes examples/stl and their true measures (needs OCP)
benchmarks/            benchmark script, list of reference parts, results
tests/                 pytest suite
```

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin && maturin develop --release --extras dev,verify
make test lint
```

Run `maturin develop --release` again after changing Rust code. Debug builds are much slower.


## Benchmark

```bash
python benchmarks/run.py --reference DIRECTORY
```

`benchmarks/reference_set.json` selects one representative per family of parts.
The parts are not included in the repository.

## Development aids

`cargo run --release --example NAME -- part.stl` with `regions` (list of
surfaces), `gaps` (contours off their surface), `crossings`, `singles`
(unrecognised triangles and their neighbours), `profile`, `worst`, `colour`.
