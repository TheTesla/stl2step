# Entwicklung

```
crates/stl2step/       Kern und Kommandozeilenprogramm (Abhängigkeit: nur rayon)
crates/stl2step-py/    Python-Modul stl2step._core (PyO3, stabile ABI)
stl2step/              Python-Paket: API, CLI, Prüfung, implizite Suche
examples/generate.py   erzeugt examples/stl und die wahren Maße (braucht OCP)
benchmarks/            Benchmark-Skript, Liste der Referenzteile, Ergebnisse
tests/                 pytest-Tests
```

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin && maturin develop --release --extras dev,verify
make test lint
```

Nach Änderungen am Rust-Code `maturin develop --release` wiederholen. Debug-Builds
sind viel langsamer.

## Benchmark

```bash
python benchmarks/run.py --reference VERZEICHNIS
```

`benchmarks/reference_set.json` wählt je Teilefamilie einen Vertreter. Die Teile
selbst sind nicht im Repository.

## Entwicklungshilfen

`cargo run --release --example NAME -- teil.stl` mit `regions` (Liste der
Flächen), `gaps` (Konturen neben ihrer Fläche), `crossings`, `singles` (nicht
erkannte Dreiecke und ihre Nachbarn), `profile`, `worst`, `colour`.
