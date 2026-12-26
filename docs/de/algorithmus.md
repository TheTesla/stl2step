# Funktionsweise

Der Konverter geht vom Speziellen zum Allgemeinen, bei Flächen wie bei
Konturen. Diese Seite beschreibt jeden Schritt mit Formeln und Schwellen.
Einstieg: `convert` in `crates/stl2step/src/pipeline.rs`.

1. [Netz](#1-netz)
2. [Spezielle Flächen, exakt](#2-spezielle-flächen)
3. [Bewegungsflächen](#3-bewegungsflächen)
4. [Tolerante Stufe](#4-tolerante-stufe)
5. [Konturen](#5-konturen)
6. [Muster](#6-muster)
7. [STEP](#7-step)
8. [Prüfung](#8-prüfung)

Grundregeln:

* *Exakt vor tolerant.* Ein echter Zylinder passt tausendmal genauer als die
  Toleranz des Benutzers. Wer alles großzügig anpasst, erhält beliebige
  Ellipsoide.
* *Belege.* Flächen mit vielen Parametern passen zufällig auf kleine Flecken.
  Sie brauchen genug verschiedene Positionen und natürliche Grenzen.
* *Kürzer ist besser.* Eine Fläche ersetzt andere nur, wenn sie weniger Zahlen
  braucht als die ersetzten.
* *Jede Kontur liegt auf ihren Flächen.* Wo das nicht gelingt, bleiben Facetten.

## Zeichen

| Zeichen | Bedeutung | Wert |
|---|---|---|
| ε | Rundungsrauschen | 3·10⁻⁷ · max(Diagonale des Hüllquaders, halbe größte Koordinate) |
| t | Toleranz | exakte Stufe: 10 ε oder die Toleranz des Benutzers, falls kleiner; tolerante Stufe: siehe [4](#4-tolerante-stufe) |
| α | größter Winkel zwischen Facetten einer glatten Fläche | 31°, Option `-a` |
| **n**ᵢ, Aᵢ, hᵢ | Normale, Fläche und kleinste Höhe von Dreieck i | |
| *glatte Kante* | Winkel zwischen beiden Facetten | ≤ 1,05 α |

Eine *Facette* ist eine zusammenhängende Menge koplanarer Dreiecke (innerhalb
2 ε). Ein *Gebiet* ist eine Menge von Dreiecken mit gemeinsamer Fläche.

## 1 Netz

`mesh.rs`

* Ecken mit weniger als ε Abstand werden über ein Gitter verschmolzen.
* Dreiecke ohne Höhe (≤ ε) haben keine Normale. Ihre längste Kante wird
  wiederholt gekippt, bis sie verschwunden sind.
* Nachbarn ergeben sich durch Sortieren der Kanten. Kanten mit mehr als zwei
  Dreiecken gelten als offen.
* Die Orientierung wird von Dreieck zu Dreieck weitergegeben. Das Vorzeichen des
  Volumens richtet dann jeden Körper aus; ein Körper innerhalb einer ungeraden
  Anzahl anderer ist ein Hohlraum und zeigt nach innen.
* Jedes Dreieck erhält zusätzlich eine über glatte Nachbarn gemittelte Normale.
  Sie nähert die Normale der Fläche besser an als die Facettennormale und dient
  der Bewegungssuche in Schritt 3.

## 2 Spezielle Flächen

`segment.rs`, `surface.rs`. Reihenfolge: Ebene, Zylinder, Kegel, Kugel, Torus,
elliptischer Zylinder, Ellipsoid.

**Sichere Ebenen.** Eine Facette ist ohne Wettbewerb eine Ebene, wenn

* ihre konvexe Hülle mindestens fünf Ecken hat (Facetten von Zylindern und
  Kegeln haben drei oder vier),
* ihre Fläche mindestens das Vierfache der mittleren Fläche ihrer glatten
  Nachbarn beträgt,
* ihre Ecken nicht alle auf zwei parallelen Randlinien liegen
* und die Krümmung der Umgebung auf ihr sichtbar wäre: Die Pfeilhöhe
  *mittlere Krümmung · Fläche / 8* muss mindestens 20 ε betragen.

**Ganze Flecken.** Für jedes zusammenhängende glatte Gebiet werden die Arten in
obiger Reihenfolge versucht. Die erste, die alle Dreiecke enthält und belegt
ist, gewinnt.

**Wettbewerb.** Die übrigen Dreiecke dienen als Startpunkte, die größten
zuerst, je 64 parallel. Für jeden Startpunkt

1. werden Umgebungen von 2, 12 und 40 Dreiecken mit Zylinder, Kegel, Kugel,
   Torus und Ellipsoid angepasst, Streifen von Facetten beiderseits des Starts
   mit Zylinder, Kegel und elliptischem Zylinder;
2. wächst jede Anpassung: Dreiecke werden durch Fluten ergänzt, die Fläche wird
   neu angepasst, bis sich nichts mehr ändert (höchstens 12 Runden);
3. gewinnt das größte Ergebnis; eine allgemeinere Art muss aber das 1,15-Fache
   an Dreiecken einer spezielleren abdecken.

Doppelt gekrümmte Arten kommen zuerst, denn ein einzelnes Band eines Torus ist
für sich ein perfekter Kegel.

**Anpassung.** Eine algebraische Lösung liefert Startwerte (Achse aus den
Normalen, Kreis oder Quadrik nach linearen kleinsten Quadraten).
Levenberg–Marquardt minimiert dann Σ d(**p**)² über Lage und Formparameter. d ist
der vorzeichenbehaftete Abstand; bei elliptischen Flächen und Schraubflächen ist
es F/|∇F|. Höchstens 1500 Punkte nehmen teil, aber alle müssen innerhalb t
liegen.

**Zugehörigkeit.** Ein Dreieck gehört zu einer Fläche, wenn

* seine drei Ecken innerhalb t liegen,
* seine Normale um weniger als 1,3 α (höchstens 0,7 rad) von der Flächennormale
  abweicht, bei Ebenen um weniger als 0,02 rad, zuzüglich asin(2t / hᵢ) für
  flache Dreiecke,
* und sich die Fläche zwischen den Ecken um weniger als 1,08 α dreht.

**Belege.** Drei beliebige koaxiale Ringe liegen immer auf einem Torus. Gezählt
werden deshalb *verschiedene* Positionen, nicht Punkte:

| Art | Bedingung |
|---|---|
| Zylinder, Kegel | 5 Winkel oder 4 mit gleichem Abstand |
| Kugel | 7 Punkte |
| Torus | 4 Winkel um die Achse und 5 um das Rohr oder 4 mit gleichem Abstand |
| elliptischer Zylinder | 11 Winkel |
| Ellipsoid | 14 Punkte, 5 Positionen je Achse, davon 3 mit verschiedenem Betrag |

## 3 Bewegungsflächen

`general.rs`. Extrusion, Rotationsfläche und Schraubfläche werden durch eine
starre Bewegung in sich selbst überführt.

**Bewegung finden.** Ein Punkt **p** bewegt sich mit der Geschwindigkeit
**m** + **d** × **p**. Diese muss überall tangential sein:

> **n**·**m** + (**p** × **n**)·**d** = 0

Das ist linear in den sechs Unbekannten (ein *linearer Geradenkomplex*). Mit
**q**ᵢ = **p**ᵢ × **n**ᵢ und den Summen C = Σ **n** **n**ᵀ, B = Σ **q** **n**ᵀ,
A = Σ **q** **q**ᵀ bleibt nach Einsetzen von **m** = −C⁻¹Bᵀ**d** ein
3 × 3-Eigenwertproblem:

> (A − B C⁻¹ Bᵀ) **d** = λ **d**

**d** zum kleinsten λ ist die Achse, **d** × **m** ein Punkt darauf und
**d**·**m** die Verschiebung je Radiant. Verschiebung null ergibt eine
Rotationsfläche. Eine Extrusion braucht keine Achse und zeigt sich allein in den
Normalen: Der kleinste Eigenwert von C liegt unter 0,003 des mittleren.

**Abstimmung.** 24 Startpunkte schlagen Bewegungen aus Umgebungen von 150, 1000
und 6000 Dreiecken vor, dazu kommt eine aus dem ganzen Netz. Je Bewegung bleiben
nur Dreiecke, bei denen der Sinus zwischen Fläche und Geschwindigkeit unter 0,3
liegt, dann 0,2 … 0,02, jeweils mit neuer Schätzung. Danach sinkt die Grenze auf
das 2,2-Fache des mittleren Fehlers (Median), bis hinab zu 0,002: Echte
Mitglieder häufen sich bei null, Übergänge verteilen sich gleichmäßig. Höchstens
acht verschiedene Bewegungen bleiben, die mit den meisten Stimmen zuerst.

**Profil.** Verschiebt man alle Punkte entlang der Bewegung in eine Ebene,
entsteht das Profil: (x, y) bei Extrusionen, (√(x²+y²), z) bei Rotationsflächen
und bei Schraubflächen mit w Radiant je Millimeter

> x′ = x cos wz + y sin wz,  y′ = y cos wz − x sin wz.

Mehrere Profile können eine Bewegung teilen, etwa Gewinde und Bohrung einer
hohlen Schraube. Die Ebene wird in Zellen von 1/90 ihrer Ausdehnung geteilt;
Zellen mit weniger als 20 % der üblichen Füllung zählen nicht, zusammenhängende
Zellen bilden einen *Zweig*.

Die Punkte eines Zweigs werden geordnet und durch einen kubischen
Hermite-Spline beschrieben. Er beginnt mit 2 Knoten (geschlossen 5) und wird
halbiert, wo ein Punkt weiter als 0,8 t entfernt ist. Zuerst kommt eine strenge
Anpassung. Sie gilt, wenn sich die Punkte in Ringen wiederholen wie bei
CAD-Netzen. Sonst folgt eine robuste: Punkte, die weiter als das Vierfache des
örtlichen Medians von ihren Nachbarn abweichen, entfallen, und von mehreren
Splines innerhalb der Toleranz wird der steifste genommen.

**Verfeinerung.** Ein Fehler der Steigung wächst mit der Entfernung. Bewegung und
Profil werden deshalb abwechselnd an einer Scheibe von 3 %, dann 10 %, 30 % und
90 % der Punkte verbessert.

**Annahme.** Mindestens 12 Dreiecke, Schraubflächen 60; in der toleranten Stufe
250 bei Schraub- und 80 bei Rotationsflächen. Jede Profilposition muss im
Mittel zweimal vorkommen, sonst wäre jeder Fleck geeignet.

### Iso-Flächen-Netze

`pipeline.rs`, `blend.rs`, `pair.rs`. Ein aus einem impliziten Modell berechnetes
Netz hat ein Gitter der Weite g. Seine Ecken sind exakt, seine Kanten gekappt,
und zwischen den Ecken ist nichts bekannt. Diese Schritte laufen nur, wenn ein
solches Gitter gefunden wird.

1. **Gemeinsame Achsen und Ecken.** Achsen sicherer Flächen werden an den übrigen
   Dreiecken als Zylinder, Kegel und Torus versucht. Wo sich die Achsen dreier
   gleicher Verrundungen treffen, liegt eine Kugel.
2. **Schärfen.** Dreiecke über einer Kante gehen an die nächstgelegene Fläche,
   gemessen am Schwerpunkt und an den Grenzen zu den Nachbarn.
3. **Vervollständigen.** Das Profil einer Bewegungsfläche wird schrittweise
   verlängert, solange Ecken es bestätigen, bis zum geschlossenen Profil. Die
   Knoten dürfen dabei nicht doppelt so dicht werden; das wäre das Zeichen einer
   Ecke. Neue Ecken dürfen eine Viertelzelle neben dem verlängerten Profil liegen,
   aber nur, wo noch nichts bekannt ist: Anderswo gehörten sie zu einer
   Verrundung, die tangential wegführt. Ein eben geschlossenes Profil kürzt über
   die Lücke ab und wird dort noch einmal angepasst.
4. **Andernorts.** Eine sichere Fläche kann hinter dem weitergehen, was sie
   unterbricht: Ein Gewinde zwischen zwei Schlüsselflächen besteht aus getrennten
   Gebieten. Achse und Steigung folgen aus einem Gebiet nur so genau, wie es
   reicht. Deshalb nehmen Gebiete innerhalb von 16 t, 8 t, 4 t und 2 t an einer
   neuen Anpassung teil. Was an anderen Stellen mindestens ein Viertel
   hinzugewinnt, ist keine Vermutung mehr und wird nie aufgelöst.

   Zähne, Wellen und Nuten wiederholen sich innerhalb eines Profils. Die Ecken
   jedes Zahns liegen an anderen Stellen; aufeinandergedreht beschreiben sie das
   Profil gemeinsam um ein Vielfaches genauer. Die Teilezahl ist die größte, bei
   der jede Drehung wieder auf das Profil trifft; die Mitte folgt aus den
   Abweichungen der gedrehten Kopien.
5. **Verrundungen zwischen zwei Flächen.** Die Höhen *a* und *b* über zwei
   bekannten Flächen dienen als Koordinaten. Eine Verrundung mit dem Radius r ist

   > (a + r)² + (b + r)² = r²

   wie auch immer sich ihre Kante durch den Raum windet. Jede Ecke liefert daher
   einen Radius, r = −(a + b) + √(2ab), und der häufigste gilt. Höhen über einem
   gewellten Profil können entlang des Radius oder senkrecht zum Profil gemeint
   sein; genommen wird das Maß, bei dem sich mehr Ecken innerhalb von 3 % auf
   einen Radius einigen.

   Eine Verrundung muss keine rollende Kugel sein. Der Abstand l vom Mittelpunkt
   ist ein bikubisches Feld über dem Weg entlang der Kante und dem Winkel
   θ = atan2(b + r, a + r). Das Feld beginnt mit Zellen von 4 r und wird um 0,7
   verfeinert, solange das mehr Ecken beschreibt, aber nie unter den Abstand der
   Ecken. Zu kleine Zellen treffen jede Ecke und dazwischen nichts. Ein
   verfeinertes Feld muss daher ein Fünftel der Ecken vorhersagen, die es nicht
   kennt: Höchstens 5 % davon, zuzüglich zweier Standardabweichungen, dürfen es
   verfehlen. Dem ersten Feld, zu dem es kein gröberes gibt, genügt die Mehrheit. Bis zu 40 % dürfen entfallen, denn an den Enden kann eine dritte Fläche
   mitwirken. Gewinde wiederholen sich nach ihrer Steigung, geschlossene Profile
   nach einem Teil einer Umdrehung; alle Wiederholungen werden gemeinsam
   angepasst. Passt weniger als die Hälfte der Dreiecke, ist es keine solche
   Verrundung.
6. **Übergänge um eine Achse** nehmen den Rest: ein Feld über dem Winkel um die
   Achse einer bekannten Fläche und dem Winkel um eine Leitlinie, die einer Welle
   folgen darf.

## 4 Tolerante Stufe

`pipeline.rs`, `merge.rs`. Sie läuft, wenn eine Toleranz angegeben ist oder glatte
Gebiete mit mindestens 20 Facetten übrig sind. Im zweiten Fall ist t das
90-%-Quantil der Sehnenhöhe *Winkel · Abstand / 8* benachbarter Facetten: Eine
Fläche genauer zu beschreiben als ihre Facetten ist sinnlos. t muss größer als
12 ε sein.

Die Schritte in ihrer Reihenfolge:

1. **Auflösen.** Gekrümmte Gebiete, die mitten in einem unerkannten glatten
   Bereich enden, sind Zufall. Sie werden freigegeben, wenn mehr als 30 % ihres
   Randes so beschaffen sind (2 % unter 40 Dreiecken). Große Gebiete (300
   Dreiecke, Bewegungsflächen 60) bleiben.
2. **Vereinigen.** Jede Facette beginnt als Ebene. Zwei Nachbarn werden vereint,
   wenn eine gemeinsame Ebene oder Freiformfläche weniger Zahlen braucht als
   beide zuvor (*minimale Beschreibungslänge*). Eine Fläche kostet 18 für
   Topologie und Konturen zuzüglich ihrer Parameter: Ebene 6, Zylinder 8, Kegel
   9, Kugel 7, Torus 10, elliptischer Zylinder 11, Ellipsoid 13,
   Bewegungsflächen 10 + 4 je Knoten, Freiform 10 + Zahl der Stützhöhen. In
   jeder Runde werden die lohnendsten unabhängigen Paare vereint. Am Ende werden
   für jedes Ergebnis die speziellen Arten versucht.
3. **Freiformflächen** sind bikubische B-Spline-Höhenfelder über der mittleren
   Ebene. Das Gitter wird verfeinert, bis alle Punkte innerhalb t liegen. Von
   drei Glättungsstufen wird die steifste passende genommen; sonst entstünden
   Wellen, wo Daten fehlen. Je Unbekannte sind etwa zwei Punkte nötig.
4. **Bewegungsflächen** werden wie in Schritt 3 mit t erneut gesucht.
5. **Aufnehmen.** Eine Fläche übernimmt kleinere Nachbarn, die ganz auf ihr
   liegen.
6. **Spezialisieren.** Extrusionen ab 200 Dreiecken sind oft Wände mit
   verrundeten Kanten. Häufungen im Histogramm der Normalen (180 Klassen) werden
   zu Ebenen; was dazwischen liegt, mehr als 23° von allen Ebenennormalen
   entfernt, wird als Zylinder versucht. Die Aufteilung gilt, wenn Ebenen und
   Zylinder 35 % der Fläche abdecken.
7. **Kanten schließen.** Iso-Flächen-Netze kappen scharfe Kanten. Ein Dreieck
   dort geht an eine der angrenzenden Flächen, wenn diese sich innerhalb von 0,7
   seiner mittleren Kantenlänge schneiden. Die Kontur wird später auf diesen
   Schnitt geschoben.
8. **Krümel.** Gebiete bis 6 Dreiecke gehen innerhalb 4 t an den Nachbarn mit dem
   längsten gemeinsamen Rand (12 t, wenn es nur einen gibt). Dreiecke mit zwei
   Nachbarn eines anderen Gebiets wechseln innerhalb t dorthin.
9. **Inseln.** Kleine Bereiche (1 %), die eine Fläche ab 2000 Dreiecken umschließt,
   gehen in ihr auf, wenn sie innerhalb 6 t auf ihr liegen, auch exakt erkannte
   Ebenen. Schmale Streifen entlang eines Profils sind zufällig eben, und ihre
   Konturen berühren sich fast selbst.
10. **Freigeben.** Dreiecke, deren Rand sich nicht bis auf 8 t an ihre Fläche
   schieben lässt, werden wieder Ebenen.

Zum Schluss werden Achsen und Maße auf die kürzeste Dezimalzahl innerhalb des
Anpassungsfehlers gerundet, und Gebiete derselben Fläche teilen sich ein Modell.

Ohne tolerante Stufe (alles erkannt oder t zu klein) werden übrige glatte
Bereiche nur mit Freiformflächen bedeckt, die bis zur Passung halbiert werden;
alle anderen Dreiecke werden Ebenen.

## 5 Konturen

`brep.rs`, `curve.rs`

**Punkte.** Eine Kontur ist eine Folge von Netzecken zwischen denselben zwei
Gebieten; sie endet, wo ein drittes beginnt. Jeder Punkt wandert auf den Schnitt
seiner Flächen. Newton-Schritte kleinster Verschiebung lösen

> (Σ **n**ₖ**n**ₖᵀ + 10⁻⁴ I) Δ**p** = −Σ dₖ **n**ₖ

Die Dämpfung wirkt nur, wo sich Flächen tangential berühren. Ein Punkt, der
weiter als eine mittlere Kantenlänge wandern müsste, bleibt liegen.

**Kurven.** Genommen wird die erste, die alle Punkte trifft und auf beiden
Flächen bleibt:

1. Strecke,
2. Kreis um eine aus den Flächen bekannte Achse,
3. zwischen Ebenen: Zusammensetzung aus Strecken, Kreis- und Ellipsenbögen und
   Splines. Die längste Strecke ab dem aktuellen Punkt konkurriert mit dem
   längsten Kreis- und Ellipsenbogen, die 1,15-mal so weit reichen müssen,
4. beliebiger Kreis, beliebige Ellipse,
5. Spline durch zusätzliche Punkte auf dem Schnitt, getrennt an Ecken über
   1,3 α.

Wo sich die Flächen tangential berühren (Normalen auf mehr als der Hälfte der
Punkte innerhalb 14°), ist die Kontur des Netzes gezackt und ihre Lage kaum
bestimmt. Dort darf sie seitlich bis zu 0,6 Kantenlängen wandern, um eine
einfachere Kurve zu werden.

Eine Verrundung endet, wo sie ihre Seitenfläche berührt. Beide Flächen haben dort
dieselbe Tangentialebene, ihr Schnitt sagt also nichts, aber die Linie ist
bekannt: Die Höhe über der Seitenfläche ist am größten bei tan(θ − θ₀) = l′/l mit
θ₀ = 0 oder 90°. Konturpunkte wandern auf den nächsten Punkt dieser Linie. Ihre
Richtung hat kein Vorzeichen, deshalb einigen sich benachbarte Punkte auf eines.
Punkte, an denen die Kontur hin und her läuft, entfallen, sofern dabei keine
Lücke entsteht.

**Reparatur.** Konturen einer Fläche dürfen sich nicht kreuzen und ihre Fläche
nicht um mehr als 8 t verlassen. Andernfalls werden sie mit weniger Freiheit neu
gebaut: ohne Glättung, dann als Polygonzug auf dem Schnitt, dann als Netzkanten.
Die Prüfung tastet jede Kurve zu ihren Enden hin feiner ab (der letzte Schritt
wird sechsmal halbiert), denn zwei unabhängig angenäherte Kurven kreuzen sich gern
ein zweites Mal direkt neben einer spitzen Ecke.
Dasselbe geschieht, wo eine Kontur auf sich selbst zurückläuft; eine Ecke, die auf
fast tangentialen Flächen weggerutscht ist, kehrt zuerst an ihren Platz im Netz
zurück.
Zum Schluss werden Kanten unter 3 t zu einem Punkt zusammengezogen, bis 6 t, wo
die Kontur zurückklappt; CAD-Kerne sehen dort sonst eine Kreuzung. Kantenpaare,
die innerhalb 3 t zu einer Spitze und zurück laufen, werden vereint.

Als gescheitert gelten dann noch Kreuzungen, Nadeln, die dünner sind als die
Toleranzbereiche ihrer Kanten, und Abstände von 25 t (5 t bei speziellen Flächen
bis 60 Dreiecke). Die angrenzenden Dreiecke gehen an einen Nachbarn, auf den sie
innerhalb 4 t passen, sonst werden sie Ebenen, und der Aufbau beginnt erneut,
höchstens fünfmal. Ab dem zweiten Mal werden scheiternde Flächen bis 60 Dreiecke
ganz aufgegeben.
Das Zerlegen hilft nicht immer. Deshalb zählt die Runde mit den wenigsten
Kreuzungen, unter gleichen die mit den wenigsten Flächen.

Auf Iso-Flächen-Netzen lässt sich nichts beurteilen, was kleiner ist als eine
Zelle: Abweichungen der Kontur und Streifen neben allen Flächen sind nur dann
Fehler, wenn sie breiter sind. Für Krümel bis 60 Dreiecke gilt als Grenze außerdem
das halbe Verhältnis von Fläche zu Umfang, etwa ein Viertel ihrer Breite.

## 6 Muster

`pattern.rs`. Muster ändern die Flächen nicht. Sie sagen, welche
zusammengehören und nach welcher Regel sie sich wiederholen.

**Gewinde.** Schraubflächen mit gleicher Achse und Steigungshöhe gehören zu einem
Gewinde.

* Steigungshöhe L = 2π / w; positives Vorzeichen bedeutet rechtsgängig.
* Gangzahl: das größte n ≤ 12, bei dem eine Verschiebung um L / n entlang der
  Achse 70 % des Gewindes auf sich selbst abbildet. Die Teilung ist L / n.
* Außen- oder Innengewinde: Vorzeichen der mittleren radialen Normale.
* Die *radiale Skizze* ist der Querschnitt auf halber Höhe. Die *axiale Skizze*
  ist die Linie in einer Ebene durch die Achse. Folgt man dem Querschnitt in
  Polarkoordinaten (r, φ), ist sie (r, z) mit

  > z = (φ₀ − φ) / w

  Dreht und verschiebt man eine der beiden Skizzen entlang der Achse, entsteht
  das Gewinde. Beide stehen als benannte Kurven in der STEP-Datei.

**Zyklische Profile.** Ein geschlossenes Extrusionsprofil wird um seinen
Schwerpunkt um 360°/n gedreht. Das größte n ≤ 200, bei dem es innerhalb 3 t
bleibt, ist die Zähnezahl.

**Symmetrien des Netzes.** Rändel und Zahnräder aus Iso-Flächen-Netzen zerfallen
in Gebiete, die nie genau gleich sind. Deshalb wird das Netz selbst geprüft: 2800
gleichmäßig verteilte Punkte werden um jede Hauptachse bewegt, ein Suchbaum
liefert ihren Abstand zum Netz. Ein Punkt passt unter max(3 t, 0,08 · mittlere
Kantenlänge).

* Punkte, die auch bei beliebigen kleinen Drehungen passen, sagen nichts aus und
  entfallen. Mindestens 20 % der übrigen müssen einem Ergebnis zustimmen.
* Drehungen um 360°/n für n = 2 … 180. Unter denen mit 90 % der besten Wertung
  zählt das größte n. Der halbe Winkel darf nicht ebenso passen.
* Schraubungen: Für eine Drehung um 0,35 rad wird die Verschiebung gesucht und
  mit Drehungen bis 2,57 rad verfeinert.

**Anordnungen.** Verglichen werden Flächen gleicher Art, Maße und Größe (5 %).
Drei oder mehr in gleichen Winkeln um eine erkannte Achse bilden ein Kreismuster;
Lücken sind bis zur Hälfte der Plätze erlaubt. Drei oder mehr in gleichen
Abständen bilden eine Reihe. Die STEP-Datei erhält den Teilkreis oder die Linie.

## 7 STEP

`step.rs` schreibt AP214-Text ohne CAD-Kern.

* Volumenkörper (`MANIFOLD_SOLID_BREP`) für geschlossene Körper, auch mit
  Hohlräumen; sonst Flächenmodelle. Benachbarte Flächen teilen ihre Kanten.
* Ebene, Zylinder, Kegel, Kugel und Torus werden als solche geschrieben,
  elliptische Zylinder, Extrusionen und Rotationsflächen als Bewegungsflächen,
  Ellipsoide als rationale B-Splines, Schraub- und Freiformflächen als
  B-Splines.
* Eine Schraubfläche wird durch Querschnitt × Höhe beschrieben. Lässt sie rund
  um die Achse eine Lücke von 0,3 rad, etwa bei einem abgeflachten Gewinde, dann
  durch axiale Skizze × Winkel. Ihre Kontur würde sonst einmal je Umdrehung die
  Naht des geschlossenen Querschnitts kreuzen.
* Die Nähte von Rotationsflächen werden in Lücken der Fläche gedreht. Liegt ein Pol
  einer Kugel am Rand der Fläche, bekommt die Kugel eine andere Achse.
* Konstruktionsgeometrie: Achsen, Mittelpunkte, Skizzen, Teilkreise und Reihen
  als benanntes `GEOMETRIC_CURVE_SET`.

## 8 Prüfung

`stl2step/verify.py`. OpenCASCADE liest die Datei zurück und vernetzt sie.
Verglichen werden Volumen, Oberfläche, Abstände in beiden Richtungen und
Gültigkeit. Jede Fläche muss eine Kontur haben, darstellbar sein und darf nicht
über das Teil hinausragen. Die Grenzen folgen aus der Sehnenhöhe des Netzes,
siehe [Benutzung](benutzung.md#prüfung).

## Herkunft der Ideen

Geradenkomplex, Wachstum von Grundformen und Beschreibungslänge sind bekannte
Verfahren; das [Paper](../paper/paper.md) nennt die Quellen.
