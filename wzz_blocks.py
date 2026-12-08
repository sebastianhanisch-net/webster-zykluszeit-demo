"""Die Blöcke der Messreihen: welche Kreuzungen und Straßen mit welchem Zufalls-Seed gemessen werden (Rohzeilen in `data/raw_*.jsonl`).

Die Seeds beginnen bei `SEED_BASE` (21561210) und teilen sich keinen Strom mit der Vormessung oder den Plänen. `tools/wzz_make_tables.py` misst die Blöcke,
`wzz_tables.py` bildet aus den Rohzeilen die Tabellen, und `recheck` rechnet einzelne Zeilen neu und vergleicht sie."""

from __future__ import annotations

import json
from pathlib import Path

import wzz_arrivals as AR
import wzz_arterial as A
import wzz_constants as C
import wzz_raster as R
import wzz_welle as W

DATA = Path(__file__).resolve().parent / "data"

CROSS_BLOCKS = {  # Name: (Datei, Zahl, Zufalls-Seed der Reihe, Y-Spanne, Pulkgröße)
    "main": ("raw_main.jsonl", C.N_CROSS_MAIN, C.SEED_BASE, (0.30, 0.95), 1.0),
    "hoch": ("raw_hoch.jsonl", C.N_CROSS_HIGH, C.SEED_BASE + 1, (0.85, 0.95), 1.0),
    "pulk": ("raw_pulk.jsonl", C.N_CROSS_HIGH, C.SEED_BASE + 2, (0.30, 0.85), C.BUNCH_SIZE),
}
ROAD_BLOCKS = {  # Name: (Datei, Zahl, Marke der Straßen-Seeds, feste Streuung oder None, Welten)
    "welle": ("raw_welle.jsonl", C.N_ROADS, 4, None, (0, 1, 2)),
    "sigma025": ("raw_sigma025.jsonl", C.N_ROADS_SIGMA, 5, 0.25, (0, 1)),
    "sigma040": ("raw_sigma040.jsonl", C.N_ROADS_SIGMA, 5, 0.40, (0, 1)),
}


def road_seed(tag: int, index: int) -> int:
    """Zufalls-Seed der Straße Nummer `index` einer Messreihe (σ = 0,25 und 0,40 teilen sich dieselben Straßen, die Streuung wird danach überschrieben)."""
    return AR.stream_seed(C.SEED_BASE, tag, index)


def measure_cross_row(block: str, index: int) -> dict:
    """Die Rohzeile der Kreuzung Nummer `index` eines Blocks (misst neu)."""
    _, _, seed, (y_lo, y_hi), bunch = CROSS_BLOCKS[block]
    return R.measure_intersection(seed, index, y_lo, y_hi, bunch=bunch)


def measure_road_rows(block: str, index: int) -> list[dict]:
    """Die Rohzeilen (je Welt eine) der Straße Nummer `index` eines Blocks (misst neu; MAXBAND wird einmal je Straße gelöst)."""
    _, _, tag, sigma, worlds = ROAD_BLOCKS[block]
    road = A.make_road(road_seed(tag, index), sigma=sigma)
    mb = W.solve_maxband_family(road)
    rows = []
    for world in worlds:
        rec = W.measure_world(road, world, mb)
        rec.update(i=index, seed=road["seed"])
        rows.append(rec)
    return rows


def read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def load_raw(directory: Path = DATA) -> dict[str, list[dict]]:
    """Alle Rohzeilen je Block (fehlende Dateien geben leere Listen)."""
    names = {**{k: v[0] for k, v in CROSS_BLOCKS.items()}, **{k: v[0] for k, v in ROAD_BLOCKS.items()}}
    return {block: read_lines(directory / fname) for block, fname in names.items()}
