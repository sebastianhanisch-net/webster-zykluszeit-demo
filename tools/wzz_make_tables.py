"""Erzeuger der eingefrorenen Messtabellen von „Zykluszeit an der Ampel“ (`data/raw_*.jsonl` → `data/wzz_tables.json`).

Aufruf (Test-venv, immer `OMP_NUM_THREADS=1`, `< /dev/null`; höchstens ein Rechenprozess zur Zeit):
  wzz_make_tables.py measure <block> [--max-seconds S]   misst einen Block und hängt Zeilen an (setzt nach Abbruch fort)
      Blöcke: main, hoch, pulk (Kreuzungen); welle, sigma025, sigma040 (Straßen)
  wzz_make_tables.py build                               bildet die Tabellen aus den Rohzeilen und schreibt `data/wzz_tables.json`
  wzz_make_tables.py --check                             prüft, dass die Datei der Tabellen genau aus den Rohzeilen folgt (Exit-Code 1 sonst)
  wzz_make_tables.py recheck [--n N]                     rechnet N Rohzeilen je Block neu und vergleicht (Band 1e-6 relativ); fängt Generator- und Simulationsänderungen

Die Rohzeilen sind die Messung; sie hängen nur vom Zufalls-Seed und vom Code ab. Neu gerechnet weichen sie plattformabhängig höchstens in der letzten Binärstelle ab (np.log, np.cos),
darum prüft `recheck` ein Band und nie bitgleich.

======================================================================================================================================
ENTSCHEIDUNGSKRITERIEN, VOR DEN LÄUFEN FESTGELEGT (2026-12-08; die Zahlen des Plans sind Erwartungen aus einer Vormessung mit anderen Generatoren, keine Ergebnisse)
======================================================================================================================================
Gleiche Bedingungen: Abstimmen auf 12 Kalibrier-Seeds (Kreuzung) bzw. 5 (Straße), Messen auf 20 bzw. 12 andere Seeds, gepaart (gemeinsame Zufallszahlen). Zufalls-Seeds der Messreihen
ab `SEED_BASE` = 21561210 (21061210 + 100000·5), nie die Seeds der Vormessung oder der Pläne. Alle Zahlen sind Modellbefunde auf eigenen Generatoren (erfundene Daten).
Zähleinheit Kreuzung: mittlere Wartezeit je Fahrzeug (s), Ankunft in [900; 7200] s. Zähleinheit Straße: Wartezeit je Durchfahrt (s), Ankunft ab 300 s.
Das Raster der Gegner (22 Zykluszeiten 20 bis 500 s) ist das der Nachmessung des Plans; der Anteil der Abstimmungen an der Rasterober- und -untergrenze steht in jeder Zelle.

R1 „Webster liegt nahe am abgestimmten Raster“ (Raster bis 500 s): bestätigt, wenn bei mindestens 90 % der Kreuzungen mit Y < 0,9 das Verhältnis W(Webster)/W(bestes Raster) höchstens 1,05 ist.
   Sonst wird die Aussage geändert (nicht das Kriterium).
R2 „Das Vorzeichen hängt an der Rasterobergrenze“ (Y 0,8 bis 0,9): erklärt, wenn der Median des Verhältnisses mit Raster ≤ 120 s unter 1 liegt UND mit Raster ≤ 240 s mindestens 1 ist UND der
   Randanteil an der Obergrenze des Rasters ≤ 240 s in der Zelle unter 10 % liegt. Ist der Randanteil bei ≤ 240 s ab 10 %, steht „am Rand“ im Verdikt.
R3 „Ab Y ≥ 0,9 ist Webster klar schlechter“: bestätigt, wenn der Median des Verhältnisses (Raster bis 500 s) über 1,05 liegt.
R4 Flachheit: bestätigt, wenn der Median von W(0,85·C0)/W(C0) unter 1 liegt UND die von 0,7·C0 und 1,3·C0 je über 1,05 UND 0,5·C0 bei mindestens 95 % der Kreuzungen instabil ist.
R5 Formel gegen Simulation bei C0: die Dreiterm-Form liegt im Median zwischen 0,95 und 1,15 (Formel ÷ Simulation, x < 0,98); sonst wird die Aussage geändert.
R6 Pulk-Ankünfte (Pulkgröße 3): die Dreiterm-Form liegt im Median unter 0,8 (Formel ÷ Simulation) UND bei der Mehrzahl der Kreuzungen ist ein Faktor über 1,0 der beste der Faktoren.
W1 „MAXBAND mit gleich abgestimmter Geschwindigkeit ist besser als die abgestimmte Fahrzeit-Regel“: bestätigt (je Welt W0 und W1 getrennt), wenn MAXBAND bei mindestens 60 % der Straßen besser ist
   UND die gepaarte mittlere Differenz mehr als 2 Standardfehler beträgt. Ebenso gegen die Zufallssuche.
W2 „Die abgestimmte Fahrzeit-Regel ist nicht besser als eine Zufallssuche mit 40 Auswertungen“: erfüllt, wenn die Fahrzeit-Regel bei höchstens 60 % der Straßen besser ist (Suche besser in mindestens 40 %).
W3 „Die Abstimmung ist bei MAXBAND der größere Teil des Gewinns“: erfüllt, wenn der mittlere Gewinn durch die Abstimmung (MAXBAND mit Mittelgeschwindigkeit minus abgestimmt) größer ist als der Rest
   (abgestimmte Fahrzeit-Regel minus abgestimmtes MAXBAND), je Welt.
W4 Pulkauflösung: sichtbar, wenn der Gewinn der Fahrzeit-Regel (Mittelgeschwindigkeit, Richtung hin) gegen das Zufall-Mittel zwischen Kreuzung k = 1 und k = 5 um mindestens ein Viertel sinkt
   (W0: relativer Wert 1 − W_Regel/W_Zufall; W1: Gewinn der Fahrzeuge vom Rand in s). Bei σ = 0,04 bis 0,15 (Straßen der Hauptmessung) bleibt sie „unsichtbar“, wenn der Rückgang höchstens ein Zehntel beträgt.
   Bei σ = 0,25 und 0,40 (30 Straßen, gleiche Straßen für beide σ).
W5 Strom entlang der Straße: die Zahl der Durchfahrten je Kreuzung (Richtung 0, Regel hin) liegt zwischen 0,92 und 1,18 der Zahl an Kreuzung 0; sonst ist die Welt nicht im Gleichgewicht und kein Befund gilt.
Zu jeder Zelle mit weniger als 20 Fällen steht die Zahl der Fälle daneben; Aussagen über Zellen mit n < 10 werden nicht gebildet.
======================================================================================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import wzz_blocks as B  # noqa: E402


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def measure(block: str, max_seconds: float) -> None:
    t0 = time.time()
    if block in B.CROSS_BLOCKS:
        fname, total, *_ = B.CROSS_BLOCKS[block]
        path = B.DATA / fname
        done = len(B.read_lines(path))
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for i in range(done, total):
                if time.time() - t0 > max_seconds:
                    break
                f.write(compact(B.measure_cross_row(block, i)) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(block, i, "von", total, "nach", round(time.time() - t0), "s", flush=True)
    else:
        fname, total, _, _, worlds = B.ROAD_BLOCKS[block]
        path = B.DATA / fname
        done = len(B.read_lines(path)) // len(worlds)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for i in range(done, total):
                if time.time() - t0 > max_seconds:
                    break
                for rec in B.measure_road_rows(block, i):
                    f.write(compact(rec) + "\n")
                f.flush()
                if i % 5 == 0:
                    print(block, i, "von", total, "nach", round(time.time() - t0), "s", flush=True)
    n = len(B.read_lines(path))
    print(f"{block}: {n} Zeilen in {path.name} ({round(time.time() - t0)} s)", flush=True)


def build() -> dict:
    import wzz_tables as T

    return T.build_tables(B.load_raw())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", nargs="?", choices=["measure", "build", "recheck"])
    ap.add_argument("block", nargs="?")
    ap.add_argument("--max-seconds", type=float, default=420.0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        import wzz_tables as T

        ok, msg = T.check_tables()
        print(msg)
        return 0 if ok else 1
    if args.command == "measure":
        if args.block not in {**B.CROSS_BLOCKS, **B.ROAD_BLOCKS}:
            ap.error("Block: " + ", ".join({**B.CROSS_BLOCKS, **B.ROAD_BLOCKS}))
        measure(args.block, args.max_seconds)
    elif args.command == "build":
        import wzz_tables as T

        tables = build()
        T.TABLES_PATH.write_text(T.dumps(tables), encoding="utf-8", newline="\n")
        print("geschrieben:", T.TABLES_PATH.name)
    elif args.command == "recheck":
        import wzz_tables as T

        bad = T.recheck(args.n)
        print("recheck:", "alles im Band" if not bad else bad)
        return 0 if not bad else 1
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
