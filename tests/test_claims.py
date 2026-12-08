"""Aussagen der README und der App, nachgerechnet (DEMO-PLAYBOOK §4, §11a).

1. Jede Zahl der Tabellen (`data/wzz_tables.json`) gegen eine zweite, unabhängige Auswertung der Rohzeilen (`tests/claims_own.py`, nur numpy).
2. Die Zahlen der Befundtabelle der README (Schlüssel aus `claims_own.snippets`) stehen in der erwarteten Schreibweise im Text; Annahmen und Plan-Zahlen sind nicht darunter.
3. Die Verdikte der App, auf den Tabellen gerechnet, nennen dieselben Zahlen.
4. Die vor den Läufen festgelegten Kriterien (Kopf von `tools/wzz_make_tables.py`) ausgewertet: welche erfüllt sind und welche nicht (die verfehlten stehen in der README unter „Befunde und Korrekturen“).

Die Läufe selbst sind teuer; geprüft wird die Auswertung der eingefrorenen Rohzeilen, nicht das Neumessen (das ist `test_frozen_tables.py`)."""

from pathlib import Path

import numpy as np
import pytest
from claims_own import (
    best_factor_counts,
    factor_median,
    formula_median,
    gain_rel,
    ratios,
    road_paired,
    road_rel,
    snippets,
)

import wzz_blocks as B
import wzz_evaluation as ev
import wzz_tables as TB

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
RAW = B.load_raw()
SNIPS = snippets(RAW)
CLASSES = {"Y < 0,6": (0.0, 0.6), "0,6 ≤ Y < 0,8": (0.6, 0.8), "0,8 ≤ Y < 0,9": (0.8, 0.9), "Y ≥ 0,9": (0.9, 9.0), "alle": (0.0, 9.0)}


@pytest.fixture(scope="module")
def tables():
    return TB.load_tables()


# ---------------------------------------------------------------- 1. Tabellen gegen eigene Rechnung
@pytest.mark.parametrize("cap", [120, 240, 500])
@pytest.mark.parametrize("cls", list(CLASSES))
def test_verhaeltnis_zellen_gleich_eigener_rechnung(tables, cap, cls):
    lo, hi = CLASSES[cls]
    x, edge, skipped = ratios(RAW["main"], cap=None if cap == 500 else cap, y_lo=lo, y_hi=hi)
    cell = tables["main"]["ratio"][str(cap)][cls]
    assert (cell["n"], cell["skipped"], cell["edge_hi"]) == (len(x), skipped, edge)
    if len(x):
        assert cell["median"] == pytest.approx(float(np.median(x)), abs=1e-5)
        assert cell["within5"] == int((x <= 1.05).sum()) and cell["better"] == int((x < 1).sum())


def test_rand_bei_500_ist_immer_null(tables):
    """Das Raster endet bei 500 s; ein gewählter Zyklus an der Obergrenze 500 s käme vor, wenn das Raster die Abstimmung begrenzte. Kommt in der Hauptreihe nicht vor."""
    assert all(c["edge_hi"] == 0 for c in tables["main"]["ratio"]["500"].values())


@pytest.mark.parametrize("f", [0.7, 0.85, 1.15, 1.3, 1.5, 2.0, 0.5])
def test_faktoren_gleich_eigener_rechnung(tables, f):
    med, unstable = factor_median(RAW["main"], f)
    cell = tables["main"]["factor"][str(f)]["alle"]
    assert cell["unstable"] == unstable and cell["median"] == pytest.approx(med, abs=1e-5)


@pytest.mark.parametrize("block", ["main", "hoch", "pulk"])
@pytest.mark.parametrize("name,key", [("fw3", "fw3"), ("fw09", "fw09"), ("fhcm", "fhcm")])
def test_formeln_gleich_eigener_rechnung(tables, block, name, key):
    assert tables[block]["formula"][name]["alle"]["median"] == pytest.approx(formula_median(RAW[block], key), abs=1e-5)


def test_bester_faktor_und_zyklen_gleich_eigener_rechnung(tables):
    own = best_factor_counts(RAW["main"])
    assert {float(k): v for k, v in tables["main"]["best_factor"].items()} == own
    t = tables["main"]["webster_cycle"]
    c0 = [next(c for c in r["configs"] if c["kind"] == "frac" and c["par"] == 1.0)["C"] for r in RAW["main"]]
    assert (t["over120"], t["over300"]) == (sum(c > 120 for c in c0), sum(c > 300 for c in c0))


@pytest.mark.parametrize("world", [0, 1, 2])
@pytest.mark.parametrize("rule", ["simultan", "alternierend", "fahrzeit_hin", "fahrzeit_abgestimmt", "zufallssuche", "maxband", "maxband_abgestimmt"])
def test_relative_gleich_eigener_rechnung(tables, world, rule):
    med, n = road_rel(RAW["welle"], rule, world)
    cell = tables["welle"][str(world)]["relative"][rule]
    assert cell["n"] == n and cell["median"] == pytest.approx(med, abs=1e-5)


@pytest.mark.parametrize("block,worlds", [("welle", (0, 1, 2)), ("sigma025", (0, 1)), ("sigma040", (0, 1))])
@pytest.mark.parametrize("name,a,b", [("fahrzeit_vs_maxband", "fahrzeit_abgestimmt", "maxband_abgestimmt"), ("maxband_vs_suche", "maxband_abgestimmt", "zufallssuche"),
                                      ("fahrzeit_vs_suche", "fahrzeit_abgestimmt", "zufallssuche"), ("abstimmung_gewinn", "maxband", "maxband_abgestimmt"),
                                      ("fahrzeit_vs_maxband_mittel", "fahrzeit_abgestimmt", "maxband")])
def test_gepaarte_vergleiche_gleich_eigener_rechnung(tables, block, worlds, name, a, b):
    for world in worlds:
        m, se, better, n = road_paired(RAW[block], a, b, world)
        cell = tables[block][str(world)]["paired"][name]
        assert (cell["n"], cell["a_better"]) == (n, better)
        assert cell["mean"] == pytest.approx(m, abs=1e-5) and cell["se"] == pytest.approx(se, abs=1e-5)


@pytest.mark.parametrize("block,worlds", [("welle", (0, 1, 2)), ("sigma025", (0,)), ("sigma040", (0,))])
def test_gewinn_je_kreuzung_gleich_eigener_rechnung(tables, block, worlds):
    for world in worlds:
        for g in tables[block][str(world)]["gain"]:
            val, n = gain_rel(RAW[block], world, g["k"])
            assert g["n"] == n and g["relative"] == pytest.approx(val, abs=1e-5)


def test_gewinn_klasse_0_und_1_gleich_eigener_rechnung(tables):
    rows = [r for r in RAW["welle"] if r["world"] == 1]
    for g in tables["welle"]["1"]["gain"]:
        k = g["k"]
        c0, c1 = [], []
        for r in rows:
            if r["n"] <= k:
                continue
            a, z = r["res"]["fahrzeit_hin"], r["res"]["zufall_mittel"]
            for cls, out in ((0, c0), (1, c1)):
                if a["cn"][k][cls] > 0 and z["cn"][k][cls] > 0:
                    out.append(z["sw"][k][cls] / z["cn"][k][cls] - a["sw"][k][cls] / a["cn"][k][cls])
        assert g["gain_class0"] == pytest.approx(float(np.mean(c0)), abs=1e-5)
        assert g["gain_class1"] == pytest.approx(float(np.mean(c1)), abs=1e-5)


# ---------------------------------------------------------------- 2. README
@pytest.mark.parametrize("key", list(SNIPS))
def test_readme_enthaelt_die_zahl(key):
    text = SNIPS[key]
    if key.endswith("_mittel_roads"):
        text = f"zählt dort {text} Straßen"
    assert text in README, f"{key}: „{text}“ fehlt in der README"


def test_readme_hat_keine_platzhalter():
    assert "TODO" not in README and "__TESTS__" not in README


# ---------------------------------------------------------------- 3. App-Verdikte nennen dieselben Zahlen
def _norm(s: str) -> str:
    """Vorzeichen „+“ und das Prozentzeichen am Wertende weglassen: die Verdikte schreiben „um 39,0 %“, die README „39,0 %“, Differenzen mit und ohne „+“."""
    return s.replace("+", "").replace(" %", "").replace("**", "")


def _alle_in(keys, text):
    fehlt = [k for k in keys if _norm(SNIPS[k]) not in _norm(text)]
    assert not fehlt, f"in der App-Aussage fehlen: {[(k, SNIPS[k]) for k in fehlt]}"


def test_verdikt_raster_nennt_die_zahlen_der_readme(tables):
    _alle_in(("main_within", "main_median"), ev.verdict_raster(tables["main"], 500)[1])


def test_verdikt_vorzeichen_nennt_die_zahlen_der_readme(tables):
    kind, text = ev.verdict_sign(tables["main"])
    assert kind == "warning"
    _alle_in(("flip120_median", "flip120_edge", "flip120_better", "flip240_median", "flip240_edge"), text)


def test_verdikt_flachheit_nennt_die_zahlen_der_readme(tables):
    text = ev.verdict_factors(tables["main"])[1]
    for f, label in ((0.85, "0,85"), (1.15, "1,15"), (0.7, "0,7"), (1.3, "1,3"), (2.0, "2")):
        assert f"f = {label}: {SNIPS[f'factor_{f}']}" in text
    assert SNIPS["factor_05_unstable"] in text


def test_verdikt_formel_eingefroren_nennt_die_zahlen_der_readme(tables):
    _alle_in(("fw3_main", "fhcm_main", "fw3_pulk", "pulk_median", "pulk_within"), ev.verdict_formula_frozen(tables["main"], tables["pulk"])[1])


def test_verdikt_zusatzreihe_nennt_die_zahlen_der_readme(tables):
    _alle_in(("hoch_hi", "hoch_hi_median"), ev.verdict_hoch(tables["hoch"])[1])


@pytest.mark.parametrize("world", [0, 1, 2])
def test_verdikt_welle_nennt_die_zahlen_der_readme(tables, world):
    text = ev.verdict_welle_frozen(tables["welle"], str(world))[1]
    _alle_in([f"welle_w{world}_{k}" for k in ("mb", "fz", "zs", "fz_mb", "fz_zs")], text)
    for key in ("mb_better", "fz_zs_better", "mb_zs"):
        assert SNIPS[f"welle_w{world}_{key}"] in text, key


@pytest.mark.parametrize("world", [0, 1, 2])
def test_verdikt_abstimmung_nennt_die_zahlen_der_readme(tables, world):
    text = ev.verdict_tuning(tables["welle"], str(world))[1]
    assert SNIPS[f"welle_w{world}_tuning"].replace(" s", " ±") in text
    _alle_in((f"welle_w{world}_fz_mbmittel",), text)


def test_verdikt_gewinn_nennt_die_zahlen_der_readme(tables):
    series = {"a": tables["welle"]["0"]["gain"], "b": tables["sigma025"]["0"]["gain"], "c": tables["sigma040"]["0"]["gain"]}
    text = ev.verdict_gain(series)[1]
    for name in ("welle", "sigma025", "sigma040"):
        assert f"relativer Gewinn {SNIPS[f'{name}_gain_k1']} an Kreuzung 1, {SNIPS[f'{name}_gain_k5']} an Kreuzung 5 (Rückgang {SNIPS[f'{name}_gain_drop']})" in text, name


def test_app_nennt_keine_festen_messzahlen_im_text():
    """Messzahlen kommen in der App nur aus den Tabellen (f-Strings über `T[...]`); fest im Text stehen nur Annahmen und Definitionen."""
    for fest in ("221 von", "+1,5 %", "39,0", "0,895"):
        assert fest not in APP


# ---------------------------------------------------------------- 4. vorab festgelegte Kriterien
def test_kriterien_der_kreuzung(tables):
    m = tables["main"]
    lt09 = [c for c in ("Y < 0,6", "0,6 ≤ Y < 0,8", "0,8 ≤ Y < 0,9")]
    n_lt, w_lt = sum(m["ratio"]["500"][c]["n"] for c in lt09), sum(m["ratio"]["500"][c]["within5"] for c in lt09)
    assert w_lt / n_lt >= 0.90, "R1"
    c120, c240 = m["ratio"]["120"]["0,8 ≤ Y < 0,9"], m["ratio"]["240"]["0,8 ≤ Y < 0,9"]
    assert c120["median"] < 1 <= c240["median"] and c240["edge_hi_share"] < 0.10, "R2"
    assert m["ratio"]["500"]["Y ≥ 0,9"]["median"] > 1.05, "R3"
    f = m["factor"]
    assert f["0.85"]["alle"]["median"] < 1 and f["0.7"]["alle"]["median"] > 1.05 and f["1.3"]["alle"]["median"] > 1.05 and f["0.5"]["alle"]["unstable"] >= 0.95 * m["n"], "R4"
    assert 0.95 <= m["formula"]["fw3"]["alle"]["median"] <= 1.15, "R5"
    p = tables["pulk"]
    gt1 = sum(v for k, v in p["best_factor"].items() if float(k) > 1.0)
    assert p["formula"]["fw3"]["alle"]["median"] < 0.8 and gt1 > p["n"] / 2, "R6"


def test_kriterien_der_strasse_und_welche_verfehlt_sind(tables):
    w = tables["welle"]
    for world in "012":
        p = w[world]["paired"]["fahrzeit_vs_maxband"]
        assert p["b_better"] / p["n"] >= 0.60 and p["mean"] > 2 * p["se"], f"W1 Welt {world}"
        q = w[world]["paired"]["maxband_vs_suche"]
        assert q["a_better"] / q["n"] >= 0.60 and -q["mean"] > 2 * q["se"], f"W1 gegen Suche, Welt {world}"
    # W2: Fahrzeit-Regel besser als die Suche bei höchstens 60 %: W0 erfüllt, W1 und W2 knapp verfehlt (37 von 60)
    share = {world: w[world]["paired"]["fahrzeit_vs_suche"]["a_better"] / 60 for world in "012"}
    assert share["0"] <= 0.60 and share["1"] > 0.60 and share["2"] > 0.60
    for world in "012":      # W3: die Abstimmung bringt MAXBAND mehr als der Rest
        assert w[world]["paired"]["abstimmung_gewinn"]["mean"] > w[world]["paired"]["fahrzeit_vs_maxband"]["mean"], f"W3 Welt {world}"
    # W4: Rückgang des relativen Gewinns zwischen k = 1 und 5 mindestens ein Viertel: bei σ = 0,25 und 0,40 NICHT erreicht
    for block in ("sigma025", "sigma040"):
        g = {x["k"]: x["relative"] for x in tables[block]["0"]["gain"]}
        assert 0.10 < 1 - g[5] / g[1] < 0.25, block
    g = {x["k"]: x["relative"] for x in w["0"]["gain"]}
    assert 1 - g[5] / g[1] <= 0.10          # Hauptmessung: höchstens ein Zehntel (klein)
    # W5: Strom zwischen 0,92 und 1,18: W0 erfüllt, W1 und W2 bei 5 Straßen verletzt
    assert 0.92 <= w["0"]["flow"]["min"] and w["0"]["flow"]["max"] <= 1.18
    assert w["1"]["flow"]["min"] < 0.92 and w["1"]["flow"]["max"] > 1.18


# ---------------------------------------------------------------- 5. Sätze der README, die nach der unabhängigen Prüfung eingeschränkt wurden
def test_pulkaufloesung_haengt_von_der_endkreuzung_ab():
    """Rückgang des relativen Gewinns bis Kreuzung 4 und bis Kreuzung 5 (Welt W0): nicht monoton, bei σ = 0,40 wäre das Kriterium „ein Viertel“ bis Kreuzung 4 erreicht."""
    drops4, drops5, g = {}, {}, {}
    for block in ("welle", "sigma025", "sigma040"):
        g1, g4, g5 = (gain_rel(RAW[block], 0, k)[0] for k in (1, 4, 5))
        drops4[block], drops5[block], g[block] = round(100 * (1 - g4 / g1)), round(100 * (1 - g5 / g1)), (g4, g5)
    assert drops4 == {"welle": 6, "sigma025": 22, "sigma040": 39}
    assert drops5 == {"welle": 7, "sigma025": 17, "sigma040": 17}
    assert g["sigma025"][1] > g["sigma025"][0] and g["sigma040"][1] > g["sigma040"][0]          # Kreuzung 5 liegt über Kreuzung 4
    for frag in ("bis Kreuzung 4 beträgt der Rückgang 6 %, 22 % und 39 %", "zwischen Kreuzung 1 und 4 aber um 22 % und 39 %", "Kreuzung 5 liegt über Kreuzung 4"):
        assert frag in README, frag


def test_streuung_zufallssuche_und_gleichstaende():
    m, se, _, _ = road_paired(RAW["sigma040"], "fahrzeit_abgestimmt", "zufallssuche", 0)
    assert round(m / se, 1) == 2.4 and "rund 2,4 Standardfehler" in README
    for block, world in (("sigma025", 0), ("sigma025", 1), ("sigma040", 1)):          # nicht von null zu unterscheiden
        m, se, _, _ = road_paired(RAW[block], "fahrzeit_abgestimmt", "zufallssuche", world)
        assert abs(m) < 2 * se, (block, world)
    assert "nicht von null zu unterscheiden; in W1 bei beiden σ nicht zu unterscheiden" in README
    for block in ("sigma025", "sigma040"):                                              # je ein Gleichstand, nicht als „besser“ gezählt
        d = [r["res"]["fahrzeit_abgestimmt"]["delay"] - r["res"]["maxband_abgestimmt"]["delay"] for r in RAW[block] if r["world"] == 0]
        assert sum(x == 0 for x in d) == 1 and SNIPS[f"{block}_w0_mb_ties"] in README


def test_halbe_zykluszeit_stabil_nur_bei_kleiner_verlustzeit():
    """0,5·C0 < C_min genau für L > 10 s; l = 6 s gibt L ≥ 12; unter 10 s liegen P = 2 mit l ≤ 4 s und P = 3 mit l = 3 s."""
    def instabil(P, l):
        L = P * l
        return 0.5 * (1.5 * L + 5) <= L          # Y kürzt sich heraus
    assert all(instabil(P, 6) for P in (2, 3))
    assert [not instabil(2, l) for l in (3, 4, 5)] == [True, True, False]
    assert not instabil(3, 3) and instabil(3, 4)
    for frag in ("bei l = 6 s (L ≥ 12) also immer", "Bei L = P·l unter 10 s (z. B. P = 2 und l ≤ 4 s) ist es stabil, bei P = 3 und l = 4 s (L = 12 s) nicht"):
        assert frag in README, frag


# ---------------------------------------------------------------- 6. Ergänzungen der README nach der Durchsicht der Erklärseite (2026-12-08)
def test_anteile_der_hohen_auslastung_in_prozent():
    """README „Hohe Auslastung“: 5 von 16 sind 31 %, 15 von 39 sind 38 % (nicht „rund ein Drittel“ für beide)."""
    assert (round(100 * 5 / 16), round(100 * 15 / 39)) == (31, 38)
    assert SNIPS["main_hi"] == "5 von 16" and SNIPS["hoch_hi"] == "15 von 39"
    assert "5 von 16 (31 %)" in README and "15 von 39, also 38 %" in README


def test_ausgelassene_kreuzungen_und_hohe_auslastung_gegen_die_tabellen(tables):
    r = tables["main"]["ratio"]
    assert (r["120"]["Y ≥ 0,9"]["n"], r["120"]["Y ≥ 0,9"]["skipped"]) == (0, 16)
    assert (r["240"]["Y ≥ 0,9"]["n"], r["240"]["Y ≥ 0,9"]["skipped"], r["240"]["Y ≥ 0,9"]["within5"]) == (14, 2, 6)
    assert (r["120"]["0,8 ≤ Y < 0,9"]["n"], r["120"]["0,8 ≤ Y < 0,9"]["skipped"], r["240"]["0,8 ≤ Y < 0,9"]["n"]) == (27, 7, 34)
    assert "7 der 34 Kreuzungen" in README and "27 gegen 34" in ev.verdict_sign(tables["main"])[1]


def test_schwelle_der_stabilen_zykluszeit_ist_c_min_durch_c0():
    """README: f·C0 liegt über C_min genau für f > 1/(1,5 + 5/L); bei l = 6 s für f > 0,52 (L = 12) bzw. 0,56 (L = 18); 0,7·C0 ist immer stabil."""
    for loss, schwelle in ((12, "0,52"), (18, "0,56")):
        f_krit = 1.0 / (1.5 + 5.0 / loss)
        assert f"{f_krit:.2f}".replace(".", ",") == schwelle
        for y in (0.3, 0.6, 0.9):
            c_min = loss / (1 - y)
            c0 = (1.5 * loss + 5) / (1 - y)
            assert c0 * (f_krit - 1e-6) < c_min < c0 * (f_krit + 1e-6)
    assert all(0.7 * (1.5 + 5.0 / loss) > 1 for loss in range(6, 28))
    assert "f > 0,52 (P = 2, L = 12) bzw. f > 0,56 (P = 3, L = 18)" in README
