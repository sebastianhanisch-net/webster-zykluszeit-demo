"""Eingefrorene Messtabellen: Aufbau, Folge aus den Rohzeilen, Neu-Rechnen einzelner Zeilen im Band.

Die Läufe selbst sind zu teuer für die Cloud; `tools/wzz_make_tables.py` misst sie. Hier wird geprüft, dass `data/wzz_tables.json` genau aus `data/raw_*.jsonl` folgt, dass die Rohzeilen
vollständig sind und dass einzelne Zeilen mit dem Erzeuger der Demo neu gerechnet dieselben Zahlen geben. Auf anderen Plattformen können `np.log` und `np.cos` in der letzten Binärstelle abweichen:
verglichen wird darum im Band (relativ 1e-6), nie bitgleich."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import wzz_blocks as B
import wzz_constants as C
import wzz_tables as TB

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def raw():
    return B.load_raw()


def test_rohzeilen_sind_vollstaendig(raw):
    assert {k: len(v) for k, v in raw.items()} == {"main": C.N_CROSS_MAIN, "hoch": C.N_CROSS_HIGH, "pulk": C.N_CROSS_HIGH,
                                                   "welle": 3 * C.N_ROADS, "sigma025": 2 * C.N_ROADS_SIGMA, "sigma040": 2 * C.N_ROADS_SIGMA}
    for block, (_, total, _, _, worlds) in B.ROAD_BLOCKS.items():
        assert {(r["i"], r["world"]) for r in raw[block]} == {(i, w) for i in range(total) for w in worlds}, block
    for block in B.CROSS_BLOCKS:
        assert [r["i"] for r in raw[block]] == list(range(len(raw[block])))


def test_tabellen_folgen_genau_aus_den_rohzeilen():
    ok, msg = TB.check_tables()
    assert ok, msg


def test_werkzeug_check_gibt_exit_code_null():
    res = subprocess.run([sys.executable, "-B", str(ROOT / "tools" / "wzz_make_tables.py"), "--check"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=300, cwd=str(ROOT), env={**os.environ, "PYTHONUTF8": "1"})
    assert res.returncode == 0, res.stdout + res.stderr


def test_tabellen_sind_gueltiges_json_ohne_nan():
    text = (ROOT / "data" / "wzz_tables.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    t = json.loads(text)
    assert t["seed_base"] == C.SEED_BASE and set(t) >= {"main", "hoch", "pulk", "welle", "sigma025", "sigma040"}


def test_seeds_der_messreihen_sind_getrennt_von_vormessung_und_plaenen():
    """Die Seeds beginnen bei SEED_BASE = 21561210 und teilen sich keinen Strom mit der Vormessung (Seeds 9101 bis 9201 und ab 20761210)."""
    assert C.SEED_BASE == 21561210
    seeds = [v[2] for v in B.CROSS_BLOCKS.values()]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= C.SEED_BASE
    assert len({B.road_seed(tag, i) for tag in (4, 5) for i in range(C.N_ROADS)}) == 2 * C.N_ROADS


@pytest.mark.parametrize("block", list(B.CROSS_BLOCKS))
@pytest.mark.parametrize("index", [0, 17])
def test_kreuzungszeile_neu_gerechnet_im_band(raw, block, index):
    assert TB._close(B.measure_cross_row(block, index), raw[block][index]) == []


@pytest.mark.parametrize("block", list(B.ROAD_BLOCKS))
def test_strassenzeile_neu_gerechnet_ohne_milp_regeln_im_band(raw, block):
    """Regeln ohne MILP (simultan, alternierend, Fahrzeit-Regel, Zufall-Mittel) im Band; MAXBAND über die Bandbreitensumme (der Optimalwert ist eindeutig, die Versätze bei Gleichständen nicht)."""
    _, total, _, _, worlds = B.ROAD_BLOCKS[block]
    index = 2
    new = B.measure_road_rows(block, index)
    old = [r for r in raw[block] if r["i"] == index]
    assert [r["world"] for r in new] == [r["world"] for r in old]
    for n_row, o_row in zip(new, old):
        for rule in ("simultan", "alternierend", "fahrzeit_hin", "zufall_mittel"):
            assert TB._close(n_row["res"][rule], o_row["res"][rule]) == [], (block, rule)
        if o_row["maxband_band"] is not None:
            assert sum(n_row["maxband_band"]) == pytest.approx(sum(o_row["maxband_band"]), abs=1e-3)
        assert n_row["maxband_missing"] == o_row["maxband_missing"]


def test_strom_entlang_der_strasse_in_w0_liegt_im_gleichgewicht(raw):
    """W5: Die Zahl der Durchfahrten je Kreuzung (Richtung 0, Fahrzeit-Regel) liegt in der Welt W0 zwischen 0,92 und 1,18 der Zahl an der ersten Kreuzung (bei allen Straßen)."""
    for block in ("welle", "sigma025", "sigma040"):
        for r in raw[block]:
            if r["world"] == 0:
                assert 0.92 <= min(r["flow"]) and max(r["flow"]) <= 1.18, (block, r["i"])


def test_strom_in_w1_und_w2_ausnahmen_sind_gezaehlt(raw):
    """In W1 und W2 liegen einzelne Straßen außerhalb von 0,92 bis 1,18 (Nebenstrom und Abbiegerate gleichen sich nur im Mittel aus); die Zahl steht in der README."""
    out = {w: sum(1 for r in raw["welle"] if r["world"] == w and (min(r["flow"]) < 0.92 or max(r["flow"]) > 1.18)) for w in (1, 2)}
    assert out == {1: 5, 2: 5}


def test_maxband_ist_in_der_hauptreihe_immer_bewiesen_optimal(raw):
    assert all(r["maxband_proven"] for r in raw["welle"])
    assert np.isclose(sum(r["maxband_proven"] is True for r in raw["sigma025"] + raw["sigma040"]), len(raw["sigma025"] + raw["sigma040"]))
