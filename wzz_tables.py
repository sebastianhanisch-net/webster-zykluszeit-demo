"""Eingefrorene Messtabellen: aus den Rohzeilen (`data/raw_*.jsonl`) werden die Tabellen (`data/wzz_tables.json`) gebildet.

Die Messreihen (240 + 80 + 80 Kreuzungen, 60 + 2 · 30 Straßen) sind für die Cloud zu teuer; `tools/wzz_make_tables.py` misst sie, `build_tables` bildet daraus die Tabellen, und
`tools/wzz_make_tables.py --check` prüft, dass die Datei der Tabellen genau aus den Rohzeilen folgt. Die App liest nur die Tabellen. Zahlenwerte sind auf 6 Stellen gerundet."""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

import wzz_blocks as B
import wzz_constants as C
import wzz_raster as R
import wzz_welle as W

DATA = B.DATA
TABLES_PATH = DATA / "wzz_tables.json"
CAPS = (500, 240, 120)
FACTOR_LIST = tuple(f for f in C.FACTORS if f != 1.0)
SAFE_FACTORS = (0.7, 0.85, 1.0, 1.15)    # Faktoren, die die Zahl der Kreuzungen „bester Faktor“ zählt (ohne die offensichtlich schlechten 0,5, 1,5, 2)


def clean(obj, nd: int = 6):
    """Rundet alle Zahlen auf `nd` Stellen und ersetzt nan und inf durch None (JSON-fähig, stabil beim Vergleich der Datei)."""
    if isinstance(obj, dict):
        return {str(k): clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else round(v, nd)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def dumps(tables: dict) -> str:
    return json.dumps(tables, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


# ---------------------------------------------------------------- Kreuzungen
def cross_tables(recs: list[dict]) -> dict:
    """Alle Tabellen einer Kreuzungs-Reihe (nach Y-Klassen getrennt)."""
    by_cls = {name: [r for r in recs if f(r)] for name, f in R.Y_CLASSES}
    out: dict = {"n": len(recs), "classes": {k: len(v) for k, v in by_cls.items()}}
    out["ratio"] = {str(cap): {k: R.ratio_cell(v, ("grid",), cap) for k, v in by_cls.items()} for cap in CAPS}
    out["ratio_sharp"] = {k: R.ratio_cell(v, ("grid", "frac", "wf"), None) for k, v in by_cls.items()}
    out["capped"] = {kind: {k: R.ratio_cell(v, ("grid",), cap, webster_kind=kind, webster_par=None) for k, v in by_cls.items()}
                     for kind, cap in (("w120", 120), ("w240", 240))}
    out["factor"] = {str(f): {k: R.factor_cell(v, f) for k, v in by_cls.items()} for f in FACTOR_LIST}
    out["formula"] = {name: {k: R.formula_ratio(v, name) for k, v in by_cls.items()} for name in ("fw3", "fw09", "fhcm")}
    out["c_wf_over_c0"] = _quart([r["Cwf"] / r["C0"] for r in recs if r["Cwf"] is not None])
    out["c_best_grid_over_c0"] = _quart([R.pick(r, ("grid",))["C"] / r["C0"] for r in recs if R.pick(r, ("grid",)) is not None])
    best, best_safe = {}, {}
    for r in recs:
        fs = [c for c in r["configs"] if c["kind"] == "frac" and c["stable"]]
        if fs:
            b = min(fs, key=lambda c: c["ev"])["par"]
            best[str(b)] = best.get(str(b), 0) + 1
        fs2 = [c for c in fs if c["par"] in SAFE_FACTORS]
        if fs2:
            b2 = min(fs2, key=lambda c: c["ev"])["par"]
            best_safe[str(b2)] = best_safe.get(str(b2), 0) + 1
    out["best_factor"], out["best_factor_safe"] = best, best_safe
    c0 = [R.cfg(r, "frac", 1.0) for r in recs]
    out["webster_cycle"] = dict(over120=sum(c["C"] > 120 for c in c0), over300=sum(c["C"] > 300 for c in c0), unstable=sum(not c["stable"] for c in c0),
                                mean_diff=_mean_diff(recs))
    out["scatter"] = [[r["Y"], r["C0"]] + [_ratio(r, cap) for cap in CAPS] for r in recs]
    return out


def _quart(x: list[float]) -> dict:
    if not x:
        return dict(n=0)
    a = np.array(x)
    lo, hi = R.ci_median(a)
    return dict(n=len(a), median=float(np.median(a)), q1=float(np.percentile(a, 25)), q3=float(np.percentile(a, 75)), ci_lo=lo, ci_hi=hi, p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)))


def _ratio(rec: dict, cap: int):
    t = R.pick(rec, ("grid",), cap)
    w = R.cfg(rec, "frac", 1.0)
    if t is None or not w["stable"]:
        return None
    return w["ev"] / t["ev"]


def _mean_diff(recs: list[dict]) -> dict:
    d = []
    for r in recs:
        t, w = R.pick(r, ("grid",)), R.cfg(r, "frac", 1.0)
        if t is not None and w["stable"]:
            d.append(w["ev"] - t["ev"])
    d = np.array(d)
    return dict(n=len(d), mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 else dict(n=len(d))


# ---------------------------------------------------------------- Straßen
RULE_COMPARISONS = {
    "fahrzeit_vs_maxband": ("fahrzeit_abgestimmt", "maxband_abgestimmt"),
    "fahrzeit_vs_maxband_mittel": ("fahrzeit_abgestimmt", "maxband"),
    "fahrzeit_vs_suche": ("fahrzeit_abgestimmt", "zufallssuche"),
    "maxband_vs_suche": ("maxband_abgestimmt", "zufallssuche"),
    "abstimmung_gewinn": ("maxband", "maxband_abgestimmt"),
}


def road_tables(rows: list[dict], worlds=(0, 1, 2)) -> dict:
    """Alle Tabellen einer Straßen-Reihe, je Welt."""
    out: dict = {}
    for world in worlds:
        rw = [r for r in rows if r["world"] == world]
        if not rw:
            continue
        w: dict = {"n": len(rw)}
        w["relative"] = {rule: R_rel(rows, rule, world) for rule in (*W.RULES,)}
        w["delay_mean"] = {rule: float(np.mean([r["res"][rule]["delay"] for r in rw if rule in r["res"]])) for rule in (*W.RULES, "zufall_mittel")}
        w["stops_mean"] = {rule: float(np.mean([r["res"][rule]["stops"] for r in rw if rule in r["res"]])) for rule in (*W.RULES, "zufall_mittel")}
        w["rule_n"] = {rule: sum(rule in r["res"] for r in rw) for rule in W.RULES}
        w["maxband_fehlt"] = dict(strassen=sum(1 for r in rw if r.get("maxband_missing")), faktoren=sum(len(r.get("maxband_missing") or []) for r in rw), von=len(rw) * len(C.SPEED_FACTORS))
        w["paired"] = {name: W.paired(rows, a, b, world) for name, (a, b) in RULE_COMPARISONS.items()}
        w["gain"] = W.gain_by_position(rows, world)
        w["gain_n9"] = W.gain_by_position(rows, world, road_filter=lambda r: r["n"] >= 9)
        flows = [x for r in rw if r.get("flow") for x in r["flow"][1:]]
        w["flow"] = dict(min=min(flows), max=max(flows)) if flows else None
        w["maxband_proven"] = sum(1 for r in rw if r.get("maxband_proven"))
        w["n_cross_mean"] = float(np.mean([r["n"] for r in rw]))
        out[str(world)] = w
    return out


def R_rel(rows, rule, world):
    return W.relative_to_random(rows, rule, world)


def build_tables(raw: dict[str, list[dict]]) -> dict:
    """Alle Tabellen aus den Rohzeilen. Fehlende Blöcke fehlen auch in den Tabellen."""
    t: dict = {"seed_base": C.SEED_BASE}
    for block in B.CROSS_BLOCKS:
        if raw.get(block):
            t[block] = cross_tables(raw[block])
    if raw.get("welle"):
        t["welle"] = road_tables(raw["welle"])
    for block in ("sigma025", "sigma040"):
        if raw.get(block):
            t[block] = road_tables(raw[block], worlds=(0, 1))
    return clean(t)


@lru_cache(maxsize=1)
def load_tables() -> dict:
    """Die eingefrorenen Tabellen (Datei); die App liest nur sie."""
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


def check_tables() -> tuple[bool, str]:
    """Folgt die Datei der Tabellen genau aus den Rohzeilen? (Rückgabe: Ergebnis, Meldung)"""
    built = build_tables(B.load_raw())
    stored = json.loads(TABLES_PATH.read_text(encoding="utf-8"))
    if built == stored:
        return True, "Tabellen stimmen mit den Rohzeilen überein"
    diff = [k for k in sorted(set(built) | set(stored)) if built.get(k) != stored.get(k)]
    return False, "Tabellen weichen von den Rohzeilen ab in: " + ", ".join(diff)


# ---------------------------------------------------------------- Neu rechnen (Band)
def _close(a, b, rel: float = 1e-6, path: str = "") -> list[str]:
    """Vergleicht verschachtelte Rohzeilen: Zahlen im Band (relativ und absolut 1e-6), alles andere gleich; Rückgabe: Liste der Abweichungen."""
    if isinstance(a, dict) and isinstance(b, dict):
        bad = [f"{path}: Schlüssel verschieden" for _ in [0] if a.keys() != b.keys()]
        for k in a.keys() & b.keys():
            bad += _close(a[k], b[k], rel, f"{path}.{k}")
        return bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: Länge {len(a)} gegen {len(b)}"]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in _close(u, v, rel, f"{path}[{i}]")]
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        return [] if a == b else [f"{path}: {a} gegen {b}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if abs(a - b) <= rel * max(abs(a), abs(b)) + 1e-6 else [f"{path}: {a} gegen {b}"]
    return [] if a == b else [f"{path}: {a} gegen {b}"]


def recheck(n: int = 2) -> list[str]:
    """Rechnet je Block n gleichmäßig verteilte Rohzeilen neu und vergleicht sie im Band mit der Datei. Rückgabe: Abweichungen (leer = alles im Band)."""
    bad: list[str] = []
    raw = B.load_raw()
    for block in B.CROSS_BLOCKS:
        rows = raw.get(block, [])
        for i in sorted({int(x) for x in np.linspace(0, len(rows) - 1, n)}) if rows else []:
            bad += [f"{block}[{i}] {m}" for m in _close(B.measure_cross_row(block, i), rows[i])]
    for block, (_, total, _, _, worlds) in B.ROAD_BLOCKS.items():
        rows = raw.get(block, [])
        if not rows:
            continue
        for i in sorted({int(x) for x in np.linspace(0, total - 1, n)}):
            new = B.measure_road_rows(block, i)
            for j, rec in enumerate(new):
                bad += [f"{block}[{i}] Welt {rec['world']} {m}" for m in _close(rec, rows[i * len(worlds) + j])]
    return bad
