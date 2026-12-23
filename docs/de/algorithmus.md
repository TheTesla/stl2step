# Funktionsweise

Der Konverter geht vom Speziellen zum Allgemeinen, bei Flächen wie bei
Konturen. Einstieg: `convert` in `crates/stl2step/src/pipeline.rs`.

1. **Netz** (`mesh.rs`): Ecken verschmelzen, Orientierung reparieren, Nachbarn
   und Körper bestimmen, genaue Normalen schätzen.
2. **Spezielle Flächen, exakt** (`segment.rs`): zuerst große Ebenen, dann
   Zylinder, Kegel, Kugel, Torus, elliptischer Zylinder und Ellipsoid.
   Kandidaten wachsen von Startdreiecken aus und werden nach kleinsten
   Quadraten verfeinert. Die Toleranz ist das Zehnfache des Rundungsrauschens.
3. **Bewegungsflächen** (`general.rs`): Die Normalen von Extrusionen, Rotations-
   und Schraubflächen gehören zu einem linearen Geradenkomplex. Lokale Stücke
   schlagen Bewegungen vor, das Netz stimmt ab. Danach werden die Punkte entlang
   der Bewegung in eine Ebene geschoben, wo ein Spline das Profil beschreibt.
   Zuerst wird strikt angepasst, bei Netzen mit Ausreißern danach robust.
4. **Tolerante Stufe**, nur wenn glatte Bereiche übrig sind oder eine Toleranz
   gesetzt ist: Zufallstreffer werden aufgelöst, benachbarte Facetten vereinigt,
   solange die Beschreibung kürzer wird (Minimum Description Length,
   `merge.rs`), Bewegungsflächen erneut gesucht, abgeschnittene Kanten
   geschlossen. Verwendet wird die steifste Freiformfläche innerhalb der
   Toleranz.
5. **Konturen** (`brep.rs`, `curve.rs`): Punkte zwischen zwei Bereichen werden
   auf den Schnitt beider Flächen geschoben; dann werden Strecke, Kreis,
   Ellipse, zusammengesetzte Kontur und Spline probiert. Konturen, die sich
   kreuzen, entstehen mit weniger Freiheit neu.
6. **STEP** (`step.rs`): AP214-Datei mit Körpern, gemeinsamen Kanten und
   Konstruktionsgeometrie. Ein CAD-Kern ist nicht beteiligt.

## Wichtige Regeln

* *Exakt vor tolerant.* Ein echter Zylinder passt tausendmal besser als die
  Benutzertoleranz. Wird alles locker angepasst, entstehen beliebige Ellipsoide.
* *Belege.* Flächen mit vielen Parametern passen zufällig auf kleine Stücke. Sie
  brauchen natürliche Grenzen und genügend Dreiecke.
* *Kürzer ist besser.* Eine Fläche ersetzt andere nur, wenn sie weniger Zahlen
  braucht als die ersetzten.
* *Jeder Punkt liegt auf seiner Fläche.* Dreiecke, deren Rand sich nicht auf
  ihre Fläche schieben lässt, werden wieder freigegeben.
