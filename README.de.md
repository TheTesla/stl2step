<!--
SPDX-FileCopyrightText: 2025 Stefan Helmert <stefan@entroserv.de>

SPDX-License-Identifier: AGPL-3.0-or-later
-->

# stl2step – Reverse Engineering von STL-Netzen nach STEP

*[English version](README.md)*

Die meisten Konverter schreiben jedes STL-Dreieck als eigene STEP-Fläche.
`stl2step` ermittelt, aus welchen Flächen die Dreiecke entstanden sind, und
schreibt diese: Aus einem Flansch mit 9172 Dreiecken werden 20 Flächen (Ebenen,
Zylinder, Kegel, ein Torus) mit exakten Radien.

![STL-Netz mit 28425 Dreiecken neben den daraus erkannten STEP-Flächen](docs/images/spirobrixx_cube.png)

*Ein schwieriger Fall, `tests/resources/spirobrixx_cube.stl`: Aus 28425 Dreiecken
werden 1580 Flächen. Wände, verrundete Kanten und Ecken werden erkannt; die
verdrehten Öffnungen zerfallen noch in 901 Freiformflächen und 544 einzelne
Dreiecke, und die Prüfung besteht dieses Teil noch nicht.*

* **Flächen** vom Speziellen zum Allgemeinen: Ebene, Zylinder, Kegel, Kugel,
  Torus, elliptischer Zylinder, Ellipsoid, Extrusion, Rotationsfläche,
  Schraubfläche (Gewinde), Freiform (B-Spline)
* **Konturen** in derselben Reihenfolge: Strecke, Kreis, Ellipse,
  zusammengesetzte Konturen, Spline
* **Muster**: Gewinde mit Steigung, Gangzahl und Drehsinn, Zähnezahlen, Kreis-
  und Reihenmuster
* **Konstruktionsgeometrie**: Achsen, Mittelpunkte, radiale und axiale Skizzen
  der Gewinde, Teilkreise
* **Toleranz**, die kleine Abweichungen zugunsten weniger, aussagekräftiger
  Flächen zulässt
* **Prüfung** gegen das STL mit OpenCASCADE: Volumen, Oberfläche, Abstände
* **Implizite Geometrie**: findet eigene parametrische Funktionen (Stil von
  xyzcad oder fuzzyometry) im Netz und exportiert ein xyzcad-Modell
* Schneller Kern in Rust; nutzbar als Python-Paket, Kommandozeilenprogramm und
  Crate

## Installation

Das Paket enthält Rust-Code. Aus einem Checkout, mit einer
[Rust-Toolchain](https://rustup.rs):

```bash
pip install .            # Konverter
pip install '.[verify]'  # mit Prüfung durch OpenCASCADE
```

## Benutzung

```bash
stl2step teil.stl                       # schreibt teil.step
stl2step teil.stl -t 0.05 --verify      # 0,05 mm zulassen, Ergebnis prüfen
```

```python
from stl2step import Options, convert_file

pfad, ergebnis = convert_file("teil.stl", options=Options(tolerance=0.05))
print(ergebnis.report.surfaces)         # {'plane': 3, 'cylinder': 9, ...}
```

## Dokumentation

* [Benutzung](docs/de/benutzung.md) – Optionen, Toleranz, Prüfung, Grenzen
* [Funktionsweise](docs/de/algorithmus.md) – jeder Schritt mit Formeln und
  Schwellen
* [Implizite Geometrien](docs/de/implizit.md)
* [Entwicklung](docs/de/entwicklung.md) – Aufbau, Tests, Benchmark
* [Paper (englisch)](docs/paper/paper.md) – Methode, Messungen, Stand der
  Technik

## Stand

Netze aus CAD-Systemen werden in allen [Beispielen](examples/stl) vollständig
erkannt. Bei Iso-Flächen-Netzen mit verrundeten, verschliffenen Formen ist das
Ergebnis unterschiedlich gut: Gewinde und Ebenen werden exakt gefunden,
Übergänge werden zu Freiformflächen, viele Teile überschreiten örtlich eine
Abstandsgrenze, und bei einigen meldet OpenCASCADE noch ungültige Flächen. Von 17
solchen Teilen bestehen zwei die Prüfung. Siehe
[Messungen](docs/paper/paper.md#4-results); im Zweifel `--verify` benutzen.

## Autor und Lizenz

Stefan Helmert <stefan@entroserv.de>, AGPL-3.0-or-later
