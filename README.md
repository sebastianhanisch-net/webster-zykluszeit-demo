# Zykluszeit an der Ampel: Websters Formel gegen das abgestimmte Raster – Streamlit-Demo

Stück 5 der Reihe „Verkehrsfluss“ im Portfolio von Sebastian Hanisch (Operations Research und Machine Learning).
Websters Zykluszeit (nach dem Verkehrsingenieur F. V. Webster, 1958; nicht zu verwechseln mit dem Webster-Verfahren der Sitzverteilung) ist die Lehrbuchantwort auf die Frage, wie lange eine Ampel für einen vollen Umlauf brauchen soll. Die Demo misst auf **erfundenen Kreuzungen**, wie weit die
mittlere Wartezeit bei dieser Zykluszeit vom besten **abgestimmten Raster** abweicht, wie gut die Lehrbuch-Formel die Simulation trifft und, im zweiten Reiter, was eine **Grüne Welle** an einer Straße mit mehreren Kreuzungen
bringt: Fahrzeit-Regel gegen das Optimierungsmodell MAXBAND, **bei gleicher Abstimmung der Versätze**. Verwandte Demos im Portfolio, nur benannt: `mm1-queue-demo`, `mg1-kingman-demo` (die M/D/1-Wartezeit ist ihr Sonderfall mit
Bedienzeit-Streuung null), `volles-netz-demo`, `bunching-demo`.

## Kernfrage

Liegt Websters Zykluszeit nahe am besten Zyklus, den man durch Ausprobieren findet, und wovon hängt die Antwort ab? Und: Wie viel bringt es, an einer Straße die Versätze nach der Fahrzeit oder mit MAXBAND zu setzen, wenn beide
gleich sorgfältig abgestimmt sind? Alle Antworten sind **Modellbefunde auf den eigenen Generatoren dieser Demo**, keine Aussagen über echte Kreuzungen.

## Modell

* **Kreuzung:** 2 oder 3 Phasen, Verlustzeit l = 6 s je Phasenwechsel (Annahme; L = P·l), Grünzeiten proportional zu den kritischen Flussverhältnissen. Je Phase gibt es 1 oder 2 Fahrstreifengruppen (je 50 %); eine ist kritisch (Strom q = y_p·s),
  die andere hat 35 bis 100 % davon. Die Anteile der Phasen an Y sind zufällig (Gewichte gleichverteilt in [0,5; 1,5], auf Summe 1 normiert, nach unten bei 0,15 begrenzt und neu normiert).
  **Sättigungsfluss je Gruppe** (Annahme der Demo, `wzz_signal.make_instance`): s = 0,5·n·(1 − 0,5·r_L − 0,15·r_R) Fz/s mit n = 1 oder 2 Fahrstreifen (n = 2 mit Wahrscheinlichkeit 0,4), Linksabbiegeranteil r_L gleichverteilt in [0; 0,25]
  und Rechtsabbiegeranteil r_R in [0; 0,15]; 0,5 Fz/s je Fahrstreifen sind 1800 Fz/h. Bei drei Phasen ist die dritte eine Linksabbiegerphase mit einem Fahrstreifen und s = 0,45 Fz/s. Folgezeit h = 1/s je Gruppe (2 s nur bei einem Fahrstreifen ohne Abbieger).
  Websters Zykluszeit C0 = (1,5·L + 5)/(1 − Y), nur für Y < 1; kürzester stabiler Zyklus C_min = L/(1 − Y); C0/C_min = 1,5 + 5/L; **0,5·C0 liegt genau für L > 10 s unter C_min**, bei l = 6 s (L ≥ 12) also immer.
  Allgemein liegt f·C0 über C_min genau für f > 1/(1,5 + 5/L): bei l = 6 s für f > 0,52 (P = 2, L = 12) bzw. f > 0,56 (P = 3, L = 18); 0,7·C0 ist bei l = 6 s also immer stabil.
  **„Instabil“** heißt in den Tabellen und Verdikten C ≤ C_min (Flag `stable` in `wzz_raster.py`, aus der Formel; gleichwertig mit einem Auslastungsgrad der kritischen Gruppen von mindestens 1). Die Simulation hat keinen eigenen Test dafür
  (etwa ein Wachstum der Schlange bis zum Horizont): die Spalte „instabil“ folgt der Formel.
  **Phasenlage und Anfangszustand:** Das Grünfenster von Phase 1 beginnt bei t = 0, die Fenster der weiteren Phasen folgen im Abstand der Verlustzeit l; die Warteschlangen sind bei t = 0 leer, die Fahrzeuge der ersten 900 s zählen nicht (Einschwingzeit).
* **Wartezeit** = Bedienbeginn minus Ankunft, Mittel über alle Fahrzeuge aller Gruppen mit Ankunft in [900; 7200] s. Ohne Brems- und Beschleunigungsverlust, keine HCM-„control delay“. FIFO je Gruppe; die Folgezeit läuft nur im Grünfenster („Grünuhr“).
  Die eigene Folgezeit des Fahrzeugs zählt nicht in die Wartezeit, das Warten auf die Folgezeiten der Fahrzeuge davor schon.
* **Formeln** (je Gruppe berechnet, dann mit dem Strom q gewichtet über die Gruppen gemittelt; fehlt, wenn eine Gruppe x = q/(s·λ) ≥ 0,98 hat, λ = Grünanteil g/C der Gruppe): gleichmäßiger Term d1; zufälliger Term d2 = x²/(2q(1 − x)) (die M/D/1-Wartezeit:
  bei Dauergrün, λ = 1, genau diese; für λ < 1 hat d2 dieselbe Gestalt mit der Kapazität s·λ); Dreiterm-Form nach Websters Näherung d1 + d2 − 0,65·(C/q²)^(1/3)·x^(2+5λ); 0,9·(d1 + d2); HCM-Form d1 + 900·T·[(x − 1) + √((x − 1)² + 8·k·I·x/(c·T))]
  mit T = 2 h, k = 0,5, I = 1 und c = Kapazität in Fz/h (ohne Progressionsfaktor und ohne Anfangswarteschlange). Die Dreiterm-Form steht so bei Neumann und Oertel (2015), d2, der Faktor 0,9 und die HCM-Form stehen in den NPTEL-Kursunterlagen (siehe „Quellen“); die Demo prüft ihre Rechnung, nicht die Formeln.
* **Grüne Welle:** Straße mit 4 bis 10 Kreuzungen (Messreihen: 6 bis 10), Zykluszeit 60 bis 120 s, Wunschgeschwindigkeit v·(1 + σ·ξ), Folgezeit 2 s. Welten: W0 nur Hauptstraße; W1 mit Abbiegern und Nebenstraßen (Zufluss und Abbiegerate im Gleichgewicht);
  W2 wie W1 mit Streckenrauschen. **MAXBAND** ist hier vereinfacht, in Anlehnung an die Darstellung bei Cabezas und García (arXiv 1805.03982), als gemischt-ganzzahliges Programm (HiGHS über `scipy.optimize.milp`) eigen formuliert: eine einzelne Straße ohne Linksabbiegerphasen, feste Zykluszeit und Geschwindigkeit (dort: Straßennetz, Zykluszeit und Geschwindigkeit in Grenzen frei, Linksabbiegerphasen wählbar).
  Die Bandbreite wird unabhängig vom Modell auf einem Raster von Startzeiten nachgemessen. Der Aufbau steht im 📐-Expander der App.
* **Straßenmodell** (aus `wzz_arterial.py`, alles Annahmen der Demo): ein Basisabstand von 200 bis 700 m, je Strecke mal 0,7 bis 1,3; mittlere Wunschgeschwindigkeit v = 11 bis 16 m/s, je Fahrzeug v·(1 + σ·ξ) mit ξ standardnormal, begrenzt auf 0,5·v bis 1,5·v
  (σ = 0,04 bis 0,15 in der Hauptmessung); Zykluszeit 60 bis 120 s in Stufen von 10 s; Grün der Hauptstraße g = 45 bis 65 % von C − 8 s (8 s je Zyklus gehören der Nebenstraße); Zufluss der Hauptstraße je Richtung Poisson mit 35 bis 100 % von 0,7·0,5·g/C Fz/s.
  Die Fahrzeit zur nächsten Kreuzung ist Abstand ÷ Geschwindigkeit (kein Beschleunigen, kein Auffahren); an jeder Kreuzung wird nach der Ankunftszeit neu geordnet (Überholen ist möglich). Bedient wird im Fenster [φ_k, φ_k + g) je Zyklus, FIFO, Folgezeit 2 s;
  ein Halt ist eine Wartezeit über 2,5 s. W1: je Fahrzeug und Kreuzung Austritt mit der Wahrscheinlichkeit ρ = 0,08 bis 0,20; die Nebenstraße einer Kreuzung liefert je Richtung einen Poisson-Zufluss gleich ρ·(0,8 bis 1,2) mal dem Zufluss der Hauptstraße,
  bedient im Fenster der Länge C − g − 8 s ab g + 4 s nach dem Fensterbeginn der Hauptstraße, danach Einfahrt in die Hauptstraße. W2: dazu Streckenrauschen, die Geschwindigkeit je Strecke mal (1 + s·ξ) mit s = 0,05 bis 0,12 (nicht unter 0,3·v). Je Lauf 3600 s, Ankünfte
  ab 300 s zählen. Die Zufallsgrößen hängen am Fahrzeug: jeder Versatz-Satz sieht dieselben Fahrzeuge (gemeinsame Zufallszahlen).
* **Quellen:** Zykluszeitformel (1,5·L + 5)/(1 − Y): Henry, R. D.: *Signal Timing on a Shoestring*, FHWA-HOP-07-006, 2005, Abschnitt „Webster's Equation“ (dort für zufällige Ankünfte und feste Steuerung, nicht nahe der Kapazität).
  Dreiterm-Form: Neumann, T., Oertel, R.: *Structural properties and graphical implications of Webster's delay formula*, 2015, Gleichung 1 (Manuskriptfassung, elib.dlr.de/95529). d1, d2, Faktor 0,9 und HCM-Form (d2 = 900·T·[…] mit k = 0,5 bei fester Steuerung und I = 1 für die Einzelkreuzung): NPTEL, Modul 7, Lecture 35 *Signalized Intersection Delay Models*.
  Nach diesen Texten gehen die Formeln auf F. V. Webster, *Traffic signal settings*, Road Research Technical Paper 39, 1958, zurück. MAXBAND: Cabezas, X., García, S.: *A Heuristic Algorithm for Traffic Light Synchronization Based on the MAXBAND Model*, arXiv 1805.03982; das Modell geht nach dieser Arbeit auf Little (1966) und Little, Kelson, Gartner (1981) zurück.
  Robertson-Dispersion: Farzaneh, M.: *Modeling Traffic Dispersion*, Dissertation, Virginia Tech, 2005 (Abschnitt zu Robertsons Rekursion, Tabelle mit den Werten des TRANSYT-7F-Handbuchs).
* **Alle Daten sind erfunden:** Kreuzungen und Straßen entstehen aus Zufalls-Seeds (eigener SplitMix64, `wzz_rng.py`).

## Methodik

* **Raster als Gegner:** 22 absolute Zykluszeiten von 20 bis 500 s; je Kreuzung wird der beste auf **12 Kalibrier-Zufalls-Seeds** gewählt und auf **20 anderen** gemessen, gepaart (gemeinsame Zufallszahlen). Varianten: Raster bis 120 s, bis 240 s, bis 500 s; Vielfache f·C0.
  Der Anteil der gewählten Zyklen an der Rasterobergrenze steht in jeder Zelle.
* **Straße:** Abstimmung auf 5, Messung auf 12 anderen Zufalls-Seeds; Regeln: simultan, alternierend, Fahrzeit-Regel (Versatz gleich Fahrzeit), Fahrzeit-Regel abgestimmt (Richtung und Geschwindigkeitsfaktor 0,7 bis 1,3), Zufallssuche (bester von 40 Versatz-Sätzen),
  MAXBAND mit der Mittelgeschwindigkeit und MAXBAND abgestimmt (dasselbe Faktorraster wie die Fahrzeit-Regel). Bezug aller Prozentzahlen: das **Zufall-Mittel** (Mittel über 24 zufällige Versatz-Sätze). Zähleinheit: Wartezeit je Kreuzungsdurchfahrt.
* **Messreihen:** 240 Kreuzungen (Y = 0,30 bis 0,95, gleichverteilt), 80 Kreuzungen mit Y = 0,85 bis 0,95, 80 Kreuzungen mit Pulk-Ankünften (Y = 0,30 bis 0,85, dasselbe Zykluszeit-Raster wie die Hauptreihe), 60 Straßen, jede in allen drei Welten gemessen (180 Messzeilen;
  „von 60“ heißt je Welt), je 30 Straßen mit σ = 0,25 und 0,40 (Welten W0 und W1). **Pulk-Ankünfte** (Pulkgröße 3): Die Pulks kommen selbst Poisson-verteilt (Rate q/3), jeder Pulk hat 1 + Poisson(2) Fahrzeuge, also im Mittel 3, im Abstand 2 s;
  der mittlere Strom q bleibt gleich. Zufalls-Seeds ab 21561210, getrennt von Vormessung und Plänen. Die Rohzeilen stehen in `data/raw_*.jsonl`, die Tabellen in `data/wzz_tables.json`; `tools/wzz_make_tables.py` misst, baut und prüft (`--check`, `recheck`).
* **Vorab festgelegte Kriterien** stehen im Kopf von `tools/wzz_make_tables.py` (R1 bis R6, W1 bis W5), geschrieben vor den Läufen.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen der Befundtabelle stehen in `tests/test_claims.py` in der erwarteten Schreibweise; sie sind dort aus einer zweiten, unabhängigen Auswertung der Rohzeilen (`tests/claims_own.py`) abgeleitet. Annahmen (l = 6 s, Sättigungsfluss) und die Zahlen des Plans in „Befunde und Korrekturen“ prüft kein Test an den Messdaten.

| Frage | Befund (Modell, erfundene Daten) |
|---|---|
| Webster gegen das beste Raster (Raster bis 500 s, 240 Kreuzungen, Y = 0,30 bis 0,95) | Höchstens 5 % über dem auf den Kalibrier-Seeds gewählten Raster-Zyklus bei **221 von 240**, Median **+1,5 %**; bei Y < 0,9: 216 von 224; der gewählte Zyklus ist nicht das wahre Optimum, die Verhältnisse sind deshalb eher zu klein als zu groß |
| Hohe Auslastung | Y ≥ 0,9: **5 von 16** (31 %) innerhalb 5 % (n = 16 ist klein), Median **+6,7 %**; Zusatzreihe (80 Kreuzungen, Y = 0,85 bis 0,95): bei Y ≥ 0,9 sind es 15 von 39, also 38 %, Median +6,8 %; über alle 80 Median +3,3 %; Websters Zyklus über 300 s bei 11 von 240 der Hauptreihe |
| Vorzeichen hängt am Raster (nur bei 0,8 ≤ Y < 0,9 gemessen) | Bei 0,8 ≤ Y < 0,9: Raster bis 120 s: Median **−6,5 %** (besser bei 19 von 27, gewählter Zyklus bei 20 von 27 am Rand 120 s); Raster bis 240 s: Median **+2,3 %** (Rand 3 von 34). Die Nenner unterscheiden sich, weil bei 7 der 34 Kreuzungen das Raster bis 120 s keinen stabilen Zyklus hat und sie dort fehlen: die beiden Vorzeichen gelten nicht für dieselben Kreuzungen |
| Raster bei Y ≥ 0,9 | Raster bis 120 s: bei **16 von 16** Kreuzungen kein stabiler Raster-Zyklus, kein Vergleich möglich; bis 240 s bei 2 von 16 keiner, bei den übrigen 14 Median **+6,1 %** (6 von 14 innerhalb 5 %); bis 500 s Median +6,7 %. Eine Abhängigkeit von der Rasterobergrenze ist deshalb nur für 0,8 ≤ Y < 0,9 gemessen |
| Lage des Optimums (Verhältnisse je Kreuzung, Median über 240 Kreuzungen) | Bester Raster-Zyklus ÷ C0: im Median **0,895** (ein Faktor, kein Wartezeit-Verhältnis); Wartezeit bei f·C0 ÷ Wartezeit bei C0 (Websters Zykluszeit C0 ist der Nenner): f = 0,85 **0,987** (im Median besser als C0), 1,15 **1,056**, 0,7 **1,132**, 1,3 **1,130**, 2 **1,549**; 0,5·C0 bei **240 von 240** instabil (Folge der Formel: 0,5·C0 liegt unter C_min, sobald L > 10 s, und bei l = 6 s ist L ≥ 12; keine Messung eines Schlangenwachstums); bester Faktor 0,85 bei 159 von 240 (der Faktor ist auf den Mess-Seeds selbst gewählt, also optimistisch) |
| Websters Zyklus über 120 s | **58 von 240** |
| Formel gegen Simulation (Poisson, 240 Kreuzungen der Hauptreihe) | Dreiterm-Form ÷ Simulation im Median über die Kreuzungen **1,060**, HCM-Form **1,170**. Je Kreuzung: mittlere Formelwartezeit (über die Gruppen mit dem Strom gewichtet) ÷ simulierte mittlere Wartezeit je Fahrzeug (Mittel über 20 Mess-Seeds), beide bei Websters Zykluszeit (andere Zähleinheit: die HCM-Form enthält Brems- und Beschleunigungsverlust, die Simulation nicht) |
| Pulk-Ankünfte (80 Kreuzungen, Y = 0,30 bis 0,85) | Dreiterm-Form ÷ Simulation **0,595** (Median über die 80 Kreuzungen, gleiche Rechnung wie oben mit Pulk-Ankünften; 40 % zu klein); Websters Zyklus im Median **+7,2 %** über dem Raster, bei 22 von 80 höchstens 5 %; bester Faktor über 1 bei **78 von 80**, bester Raster-Zyklus im Median **1,33**·C0 |
| Grüne Welle: Senkung gegen das Zufall-Mittel (Median), W0 / W1 / W2 | MAXBAND abgestimmt **39,0 % / 29,0 % / 28,8 %**; Fahrzeit-Regel abgestimmt 31,6 % / 25,4 % / 24,3 %; Zufallssuche (40) 28,1 % / 20,4 % / 19,4 % |
| MAXBAND gegen Fahrzeit-Regel, beide abgestimmt (gepaart, s je Durchfahrt) | Fahrzeit minus MAXBAND **+1,91 ± 0,32 s** / **+1,14 ± 0,22 s** / **+1,07 ± 0,20 s**; MAXBAND besser bei 50 von 60 / 46 von 60 / 49 von 60 |
| MAXBAND gegen die Zufallssuche | MAXBAND besser bei 55 von 60 in allen drei Welten |
| Fahrzeit-Regel gegen Zufallssuche (abgestimmt; Fahrzeit minus Zufallssuche, negativ = Fahrzeit-Regel wartet kürzer) | **+0,09 ± 0,32 s** / **−0,16 ± 0,23 s** / **−0,20 ± 0,22 s**; Fahrzeit-Regel besser bei 30 von 60 / 37 von 60 / 37 von 60: im Mittel nicht zu unterscheiden |
| Beitrag der Abstimmung | Abstimmung senkt MAXBAND um **2,13 s** / **1,78 s** / **1,75 s**; ohne Abstimmung ist MAXBAND gegen die abgestimmte Fahrzeit-Regel nicht besser: Fahrzeit minus MAXBAND **−0,22 ± 0,28 s** / **−0,64 ± 0,22 s** / **−0,68 ± 0,22 s** |
| Pulkauflösung (W0, relativer Gewinn der Fahrzeit-Regel, Kreuzung 1 → 5) | σ 0,04 bis 0,15: **0,880 → 0,820** (Rückgang 7 %); σ = 0,25: **0,711 → 0,593** (17 %); σ = 0,40: **0,542 → 0,450** (17 %); der Verlauf ist nicht monoton: bis Kreuzung 4 beträgt der Rückgang 6 %, 22 % und 39 % (σ 0,04 bis 0,15, 0,25 und 0,40), Kreuzung 5 liegt bei σ = 0,25 und 0,40 über Kreuzung 4 |
| W0, σ = 0,40 | Fahrzeit minus Zufallssuche **+0,83 ± 0,34 s** (Fahrzeit-Regel besser bei 11 von 30; rund 2,4 Standardfehler); σ = 0,25: **+0,45 ± 0,46 s** (16 von 30), nicht von null zu unterscheiden; in W1 bei beiden σ nicht zu unterscheiden |
| MAXBAND bei hoher Streuung (W0) | Fahrzeit minus MAXBAND **+2,10 ± 0,45 s** (σ = 0,25, MAXBAND besser bei 26 von 30), **+1,94 ± 0,41 s** (σ = 0,40, 25 von 30); je ein Gleichstand (eine Straße mit identischen Versätzen in beiden Regeln) |

Die Vergleichszahlen der Grünen Welle gelten **nur bei gleicher Abstimmung** der Geschwindigkeit: MAXBAND mit der Mittelgeschwindigkeit allein ist nicht besser als die abgestimmte Fahrzeit-Regel.

**Prozent gegen Sekunden (Grüne Welle).** Die Prozentzeile nennt je Regel den Median über die 60 Straßen von Wartezeit ÷ Zufall-Mittel; die Differenz zweier solcher Mediane ist weder der Median noch das Mittel der Differenzen je Straße. Die Sekundenzeilen sind
Mittel der gepaarten Differenzen ± Standardfehler. Gepaarte relative Differenz je Straße, (Wartezeit Regel A − Wartezeit Regel B) ÷ Zufall-Mittel der Straße, W0 / W1 / W2: Fahrzeit minus MAXBAND im Mittel **+11,4 % / +6,9 % / +6,6 %** (Median +5,0 % / +2,3 % / +2,5 %);
Fahrzeit minus Zufallssuche im Mittel **+0,5 % / −1,0 % / −1,2 %** (Median −0,7 % / −3,5 % / −3,6 %). Das mittlere Zufall-Mittel ist 17,1 / 16,5 / 16,5 s; die Sekundenzeilen passen dazu (z. B. W1: 1,14 s ÷ 16,5 s = 6,9 %). Dass das Verhältnis von Sekunden zu Prozentpunkten
in den beiden Vergleichen um etwa den Faktor 10 auseinanderliegt (W1: MAXBAND gegen Fahrzeit-Regel 3,6 Prozentpunkte = 29,0 % − 25,4 % gegen 1,14 s; Fahrzeit-Regel gegen Zufallssuche 5,0 Prozentpunkte = 25,4 % − 20,4 % gegen −0,16 s), kommt aus dem Vergleich zweier Mediane gegen das Mittel der
gepaarten Differenzen, nicht aus einem festen Umrechnungsfaktor: Median und Mittel der gepaarten Differenzen weichen voneinander ab (zweite Zeile: Median −3,5 %, Mittel −1,0 %).

## Ehrliche Grenzen

* Alle Zahlen sind Modellbefunde auf eigenen Generatoren (erfundene Kreuzungen und Straßen, 2 oder 3 Phasen, l = 6 s, Folgezeit h = 1/s je Gruppe); sie gelten nicht für echte Kreuzungen.
* Das Modell hat **keinen Anlaufverlust** über die Verlustzeit hinaus; Websters Zyklus war deshalb in keiner der 240 Kreuzungen instabil. Mit anderen Annahmen zur Verlustzeit ändern sich die Zahlen.
* Ab Y ≥ 0,9 hängt das Ergebnis am Horizont von 7200 s; Y ist gleichverteilt gezogen (eine Annahme).
* Die Formeln (Dreiterm-Form, 0,9·(d1 + d2), HCM-Form) sind nach den unter „Quellen“ genannten Texten übernommen; die Demo prüft ihre Rechnung, nicht ihre Güte an echten Daten. MAXBAND ist eine vereinfachte Eigenformulierung.
* **MAXBAND verlangt in beiden Richtungen ein Band** (auch der Breite 0) bei fester Zykluszeit. Das ist genau dann möglich, wenn die Punkte 2·t_i mod 1 (t_i = Fahrzeit bis Kreuzung i in Zyklen) in einen Bogen der Länge 2g/C passen
  (`tests/test_maxband.py`). Sonst meldet HiGHS „unzulässig“, und die Straße hat bei diesem Geschwindigkeitsfaktor kein MAXBAND-Ergebnis: in den 60 Straßen der Hauptreihe bei 1 von 420 Straße-Faktor-Paaren je Welt (60 Straßen · 7 Faktoren; gezählt in W0, je Welt ein Paar, also 3 von 1260 über die drei Welten; eine Straße), in den 30 Straßen der σ-Reihen bei 2 von 210 (wieder eine Straße; bei ihr fehlt auch die Mittelgeschwindigkeit, MAXBAND ohne Abstimmung zählt dort 29 Straßen).
  Die App zeigt dann „kein Ergebnis“.
* **Strom entlang der Straße:** In W0 liegt die Zahl der Durchfahrten je Kreuzung bei allen Straßen zwischen 0,92 und 1,18 der Zahl an der ersten Kreuzung. In W1 und W2 liegen **5 von 60 Straßen** außerhalb (kleinster und größter Wert: 0,89 und 1,24). Die Hauptvergleiche
  ändern sich ohne diese 5 Straßen nicht (MAXBAND besser als die Fahrzeit-Regel bei 42 von 55 Straßen in W1 und 45 von 55 in W2).
* Die Pulkauflösung ist mäßig und hängt von der Endkreuzung ab: bei σ = 0,25 und 0,40 sinkt der relative Gewinn der Fahrzeit-Regel zwischen Kreuzung 1 und 5 um 17 %, nicht um ein Viertel (das vorab festgelegte Kriterium), zwischen Kreuzung 1 und 4 aber um 22 % und 39 %; der Verlauf entlang der Straße ist nicht monoton (Kreuzung 5 liegt über Kreuzung 4). Bei σ ≤ 0,15 sinkt er um 7 % (klein, aber gepaart über die Straßen deutlich von null verschieden).
* Robertsons Dispersion ist ein Rechenbeispiel ohne Messung: α = 0,35 (mittlere Reibung) und β = 0,8 (im Programm TRANSYT fest) sind nach Farzaneh (2005) die Werte des TRANSYT-7F-Handbuchs; die dort berichtete Beziehung β = 1/(1 + α) gäbe zu α = 0,35 dagegen β = 20/27.
* Nicht modelliert: Fußgänger, Spurwechsel, Haltestellen, Parken, zeitlich veränderliche Ströme, mehr als 3 Phasen, Brems- und Beschleunigungsverlust.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (`PLAN-05`) nannte Erwartungen aus einer Vormessung mit anderen Zufalls-Seeds. Neu gemessen mit den Bausteinen der Demo (Zufalls-Seeds ab 21561210). **Geänderte Aussagen zuerst:**

1. **Fahrzeit-Regel gegen Zufallssuche:** Plan „nicht besser als eine Zufallssuche“ (35 und 34 von 60). Gemessen: im Mittel nicht zu unterscheiden (alle Differenzen innerhalb von 1 Standardfehler), aber in W1 und W2 ist die Fahrzeit-Regel bei 37 von 60 (62 %) besser; die vorab
   festgelegte Linie (höchstens 60 %) ist knapp verfehlt. Die Aussage lautet deshalb „im Mittel nicht zu unterscheiden“, nicht „nicht besser“. In W0 ist bei σ = 0,40 die Suche besser (Fahrzeit-Regel besser bei 11 von 30, rund 2,4 Standardfehler), wie im Plan; bei σ = 0,25 und in W1 ist kein Unterschied zu erkennen.
2. **MAXBAND ohne Abstimmung:** Plan „nur etwa so gut wie die abgestimmte Fahrzeit-Regel (MAXBAND besser in 40 von 60, +0,38 ± 0,30 s)“. Gemessen: MAXBAND mit Mittelgeschwindigkeit liegt in W0 gleichauf (−0,22 ± 0,28 s) und in W1 und W2 **hinter** der abgestimmten
   Fahrzeit-Regel (−0,64 ± 0,22 und −0,68 ± 0,22 s). Der Vorteil von MAXBAND entsteht erst bei gleicher Abstimmung.
3. **Pulkauflösung:** Plan „Rückgang etwa ein Fünftel bei σ = 0,25 und 0,40“. Gemessen 17 % (relativer Gewinn, W0, Kreuzung 1 gegen 5); das Kriterium „mindestens ein Viertel“ ist dort nicht erreicht, bei Kreuzung 4 wäre es bei σ = 0,40 erreicht (Verlauf nicht monoton). Bei σ ≤ 0,15 sinkt der Gewinn um 7 %, nicht gar nicht.
4. **MAXBAND-Zahlen:** Plan −43 % / −29 % (MAXBAND), −33 % / −23 % (Fahrzeit-Regel) für W0 / W1; gemessen **−39,0 % / −29,0 %** und **−31,6 % / −25,4 %**. Gepaarte Differenz zur Fahrzeit-Regel +1,91 ± 0,32 / +1,14 ± 0,22 s statt +2,23 ± 0,36 / +1,39 ± 0,26 s;
   MAXBAND besser bei 50 / 46 von 60 statt 55 / 52. Das vorab festgelegte Kriterium (besser bei mindestens 60 % und mehr als 2 Standardfehler) ist in allen drei Welten erfüllt.
5. **Webster gegen Raster:** Plan 210 von 240, Y ≥ 0,9: 5 von 26, Median +8,8 %; gemessen **221 von 240**, Y ≥ 0,9: **5 von 16**, Median **+6,7 %** (Zusatzreihe: 15 von 39, +6,8 %). Der Median über alle Kreuzungen (+1,5 %) und die Lage des Optimums (0,895·C0, Plan 0,891) halten.
6. **Vorzeichen am Raster:** Plan 0,971 mit Raster bis 120 s (n = 22, 16 besser, Rand 21 von 22); gemessen **0,935** (n = 27, 19 besser, Rand 20 von 27); mit Raster bis 240 s +2,3 % (Plan +2,7 %), Rand 3 von 34 (unter 10 %).
7. **Pulk-Ankünfte:** Plan (alte Seeds, nicht neu gemessen) Formel ÷ Simulation 0,60, bester Faktor 1,3 bei 39 von 80; neu gemessen 0,595 und **bester Faktor über 1 bei 78 von 80**, bester Raster-Zyklus 1,33·C0.
8. **Webster-Zyklus über 120 s:** Plan 71 von 240 und 19 über 300 s; gemessen 58 und 11.
9. **Strom entlang der Straße:** das vorab festgelegte Band 0,92 bis 1,18 gilt in W0 für alle Straßen, in W1 und W2 für 55 von 60 (siehe Ehrliche Grenzen).
10. **MAXBAND ohne Ergebnis:** In einzelnen Fällen ist das Modell unzulässig; der Plan kannte das nicht. Erste Vermutung (Solver-Fehler) war falsch: die Bogen-Bedingung erklärt es und ist getestet. Folge: Pfad „kein Ergebnis“ in Messung, Verdikt und App.
11. **Verlustzeit und halbe Zykluszeit:** 0,5·C0 ist bei l = 6 s in allen 240 Kreuzungen instabil (Plan: ebenfalls). Bei L = P·l unter 10 s (z. B. P = 2 und l ≤ 4 s) ist es stabil, bei P = 3 und l = 4 s (L = 12 s) nicht.

## Tests

497 Tests (lokal rund 60 s mit Python 3.14, gemessen 56 s), in vier Schichten:

* **Orakel** (`test_oracle_webster_zykluszeit.py`, `oracle_signal.py`): Die Wartezeit der Grünuhr gegen eine Schleife in exakter Bruchrechnung (`fractions`) auf 25 Mini-Instanzen, das Kreuzungsmittel gegen die Definition „Bedienbeginn minus Ankunft“, der zufällige Term der Formel gegen die simulierte M/D/1-Bedienstelle, MAXBAND gegen die Aufzählung aller ganzzahligen Versatz-Sätze auf einer kleinen Straße. Von Hand gerechnete Beispiele stehen in `test_signal.py` (A, B, D) und `test_maxband.py` (F).
* **Bausteine und Randfälle** (`test_signal.py`, `test_arrivals.py`, `test_maxband.py`, `test_robertson.py`, `test_edge_cases.py`, `test_verdicts.py`): Zufallsströme, Zyklus- und Grünzeitregeln, Bogen-Bedingung des Modells MAXBAND (Zulässigkeit genau dann, wenn die Punkte in einen Bogen passen), Reglergrenzen, Grenzfälle der Verdikte (bis genau 1,05 gilt als innerhalb; Zellen mit weniger als 10 Kreuzungen werden nicht gedeutet).
* **Aussagen und eingefrorene Messung** (`test_claims.py`, `claims_own.py`, `test_frozen_tables.py`): jede Zahl der Tabellen gegen eine zweite, unabhängige Auswertung der Rohzeilen (nur NumPy); die Zahlen der Befundtabelle stehen in der erwarteten Schreibweise in dieser README (nicht geprüft: Annahmen und Zahlen des Plans); die Verdikte der App nennen dieselben Zahlen; die vor den Läufen festgelegten Kriterien R1 bis R6 und W1 bis W5 ausgewertet; Vollständigkeit und Prüfung der Tabellen (`tools/wzz_make_tables.py --check`); Neu-Rechnen einzelner Zeilen mit dem Zufalls-Seed der Messung im Band.
* **Oberfläche** (`test_app.py`, `test_layout.py`, `test_presets.py`, `test_footer.py`, `test_modul_frisch.py`, `test_copies.py`, `test_runtime_imports.py`): AppTest mit Klick auf jeden Knopf und jeden Regler an seinen Grenzen, Vergleichsknopf der Straße, Kreuzung ohne stabilen Raster-Zyklus, Presets setzen jeden Regler, Fußzeile, unveränderte Kopien von `wzz_rng.py` und `modul_frisch.py`, Bibliotheken in `requirements.txt`.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App: zwei Reiter, Regler, Experimente, Verdikte |
| `wzz_signal.py` | Kreuzung: Websters Regeln, Grünuhr, Wartezeit, Formeln, Generator |
| `wzz_arrivals.py` | Zufallsströme (SplitMix64 als Zähler), Poisson- und Pulk-Ankünfte |
| `wzz_raster.py` | Messreihe Webster gegen Raster, Auswertung der Messzeilen |
| `wzz_arterial.py` | Straße: Generator, Simulation, Versatz-Regeln, Rastermessung der Bandbreite |
| `wzz_maxband.py` | MAXBAND als gemischt-ganzzahliges Programm |
| `wzz_welle.py` | Messung einer Straße (alle Regeln), gepaarte Vergleiche, Gewinn je Kreuzung |
| `wzz_robertson.py` | Robertson-Dispersion als Rechenbeispiel |
| `wzz_blocks.py`, `wzz_tables.py` | Blöcke der Messreihen, Tabellen aus den Rohzeilen, Prüfung |
| `wzz_evaluation.py` | Live-Rechnungen und alle Verdikte als reine Funktionen |
| `wzz_visualization.py`, `wzz_layout.py`, `wzz_presets.py`, `wzz_constants.py` | Grafiken, fester Kopf, Presets und Permalink, Konstanten |
| `wzz_rng.py`, `modul_frisch.py` | unveränderte Kopien (Zufallsgenerator, Neuladen von Hilfsmodulen; Kopier-Test) |
| `tools/wzz_make_tables.py` | misst die Blöcke, baut und prüft die Tabellen; Entscheidungskriterien im Kopf |
| `data/raw_*.jsonl`, `data/wzz_tables.json` | Rohzeilen der Messungen und eingefrorene Tabellen |
| `tests/` | Tests (siehe oben); `oracle_signal.py` ist das Brute-Force-Orakel in Bruchrechnung, `claims_own.py` die zweite Auswertung |

## Bewusst nicht umgesetzt

* Kein PDF-Export (die Demo hat kein einzelnes Ergebnis, das man ausdrucken würde).
* Keine Messung der Robertson-Dispersion (nur ein Rechenbeispiel; α hängt nach dem TRANSYT-7F-Handbuch von der Reibung auf der Strecke ab).
* Kein Anlaufverlust, keine Fußgänger, keine veränderlichen Ströme, keine Netze (ein Folgestück der Reihe ist noch nicht veröffentlicht).
* Kein Variieren der Zykluszeit im MAXBAND-Modell (die Zykluszeit ist fest; in der Darstellung bei Cabezas und García ist sie in einem Intervall frei).

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

Die Tests: `pip install -r requirements-dev.txt`, dann `pytest tests -q` (lokal mit Python 3.14, die CI läuft mit 3.12). Die Messreihen neu zu rechnen dauert Stunden (`python tools/wzz_make_tables.py measure <Block>`); die App liest nur die eingefrorenen Tabellen.

Gebaut mit Streamlit, Plotly, NumPy und SciPy (HiGHS).

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
