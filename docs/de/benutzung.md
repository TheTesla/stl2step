# Benutzung

```bash
stl2step [Optionen] teil.stl [weitere.stl ...]
```

| Option | Bedeutung |
|---|---|
| `-o PFAD` | Ausgabedatei, bei mehreren Eingaben ein Verzeichnis |
| `-t MM` | größte zugelassene Abweichung |
| `-a GRAD` | größter Winkel zwischen Facetten einer glatten Fläche (31) |
| `--only ARTEN` | Flächenarten, durch Komma getrennt, z. B. `plane,cylinder` |
| `--no-construction` | keine Achsen und Mittelpunkte |
| `--verify` | STEP-Datei zurücklesen und mit dem Netz vergleichen |
| `--max-volume-error %`, `--max-area-error %`, `--max-distance MM` | Grenzen für `--verify` |
| `-q` | nur Fehler ausgeben |

Rückgabewerte: 0 Erfolg, 1 unlesbare Eingabe oder gescheiterte Umwandlung,
2 gescheiterte Prüfung oder falsche Argumente.

Das Rust-Programm (`cargo run --release -- teil.stl`) kennt dieselben Optionen,
aber keine Prüfung.

## Toleranz

Echte Flächen passen im Rahmen des Rundungsrauschens der Datei, unabhängig von
der eingestellten Toleranz. Sie werden deshalb zuerst und exakt gesucht; die
Toleranz gilt nur für die übrigen Dreiecke.

* **Ohne `-t`** wird nur Rundungsrauschen zugelassen. Bleiben glatte Bereiche
  ohne erkennbare Fläche übrig, wird für sie eine Toleranz aus der
  Facettengröße (Sehnenhöhe) abgeleitet. Der Bericht nennt den Wert.
* **Mit `-t`** den Wert so groß wählen wie die Details, die entfallen dürfen,
  bei Scans etwas über dem Rauschen. Größere Werte ergeben weniger Flächen und
  kürzere Dateien.

Schließen benachbarte Facetten einer groben gekrümmten Fläche mehr als 31 Grad
ein, `-a` erhöhen; werden flache Kanten verschliffen, `-a` verringern.

## Prüfung

`--verify` benötigt `pip install 'stl2step[verify]'`. Verglichen werden

* Volumen und Oberfläche,
* der Abstand der STL-Ecken und Dreiecksmitten zu den STEP-Flächen,
* der Abstand von Punkten der STEP-Flächen zu den STL-Dreiecken,
* die Gültigkeit des Körpers laut OpenCASCADE.

Das Netz selbst weicht von der wahren Form ab, weil seine Dreiecke Sehnen
gekrümmter Flächen sind. Die voreingestellten Grenzen berücksichtigen diese
geschätzte Sehnenhöhe.

## Python

```python
from stl2step import Options, convert
from stl2step.stlio import read_stl

ergebnis = convert(read_stl("teil.stl"), Options(tolerance=0.01))
ergebnis.step       # Text der STEP-Datei
ergebnis.report     # Anzahlen, Abweichung, Zeit je Stufe
ergebnis.surfaces   # Art, Bezeichnung, Ursprung, Achse, Parameter
ergebnis.region     # Flächenindex je Dreieck von ergebnis.mesh
```

## Grenzen

* STL enthält keine Einheit; geschrieben werden Millimeter.
* Eine Fläche wird nur gefunden, wenn das Netz sie zeigt: Zwei Facetten eines
  Zylinders sind zwei Ebenen.
* Übergänge ohne gemeinsame Bewegung werden zu Freiformflächen. Netze, die
  scharfe Kanten abschneiden, hinterlassen dort einzelne Dreiecke.
* Offene Netze ergeben ein Flächenmodell, keinen Körper.
