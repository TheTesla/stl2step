# Implizite Geometrien

`stl2step.implicit` sucht im Netz nach Geometrien, die als Funktionen definiert
sind, und macht aus einem Netz ein implizites Modell.

## Geometrie definieren

Eine Funktion erhält ein Argument `p = (x, y, z, par)`, wie in xyzcad. Der Typ
des Ergebnisses bestimmt den Stil:

* eine Zahl, innen negativ und auf der Fläche null (fuzzyometry, SDF). Ein
  exakter Abstand ist nicht nötig;
* ein bool, innen wahr (xyzcad).

```python
import numpy as np
from stl2step import convert_file
from stl2step.implicit import Choice, Shape, compose, search

def gewinde(p):
    x, y, z, (radius, tiefe, steigung) = p
    r = (x**2 + y**2) ** 0.5
    return r - radius - tiefe * np.cos(np.arctan2(y, x) - 2 * np.pi * z / steigung)

form = Shape(gewinde, radius=(3, 10), tiefe=(0.1, 1), steigung=5)
```

| Parameter | Bedeutung |
|---|---|
| `steigung=5` | fest |
| `radius=(3, 10)` | wird innerhalb der Grenzen angepasst |
| `radius=(3, 6, 10)` | wird angepasst, Beginn bei 6 |
| `zaehne=Choice(range(7, 12))` | jeder Wert wird probiert |

`pose` nennt die freien Bewegungen, voreingestellt sind alle: `"xyz"`
Verschiebungen, `"abc"` Drehungen um die eigenen Achsen. `pose=""` lässt die
Geometrie, wo sie ist.

Mit numba übersetzte und array-fähige Funktionen sind schnell. Andere werden
Punkt für Punkt aufgerufen. Boolesche Funktionen brauchen etwa 20 Auswertungen
je Punkt und sind langsamer als vorzeichenbehaftete.

## Suchen

```python
_, ergebnis = convert_file("schraube.stl")
for m in search(ergebnis, [form], tolerance=0.01):
    print(m.params, m.origin, m.axis, m.rms, m.deviation, m.outward)
    stueck = m.trimmed(ergebnis.mesh)   # Dreiecke der beschnittenen Geometrie
```

Die Startlagen stammen von den Achsen, die der Konverter erkannt hat. Die
Anpassung ist robust, die Geometrie darf nur einen Teil des Netzes abdecken.
`outward` ist falsch, wenn das Material außen liegt, wie bei einem
Gewindeloch. `min_share` (2 % der Fläche) bestimmt den kleinsten Treffer,
`starts` die Zahl der Startwerte.

## Vollständiges Modell

```python
koerper = compose(ergebnis, treffer)    # Treffer und erkannte Flächen
print(koerper.agreement)                # Anteil übereinstimmender Punkte
open("modell.py", "w").write(koerper.source())
```

Das Modul enthält `model_function(p) -> bool` für xyzcad samt den
Hilfsfunktionen der eigenen Geometrie. Die boolesche Verknüpfung entsteht durch
eine gierige Suche und ist ein Vorschlag; `agreement` prüfen. Bewegungs- und
Freiformflächen des Konverters werden nicht übernommen, dafür eigene Geometrien
angeben.

Vollständiges Beispiel: [`examples/implicit_screw.py`](../../examples/implicit_screw.py).
