"""Messreihe „Websters Zykluszeit gegen das abgestimmte Raster“: je Kreuzung alle Zykluszeiten simulieren, das beste Raster auf Kalibrier-Seeds wählen, auf anderen messen.

Abstimmen und Messen laufen auf getrennten Zufalls-Seeds (Rolle 1 und 2), gepaart: jede Zykluszeit sieht dieselben Ankünfte. Die Auswertung (`pick`, `ratio_stats`, …) arbeitet
auf den Messzeilen und ist die Quelle für Tabellen, Verdikte und Tests."""

from __future__ import annotations

import numpy as np

import wzz_constants as C
import wzz_signal as S
from wzz_arrivals import stream_seed
from wzz_rng import SplitMix64


def draw_class(batch_seed: int, index: int, y_lo: float, y_hi: float) -> tuple[int, float]:
    """Phasenzahl (2 oder 3) und Auslastung Y der Kreuzung Nummer `index` einer Messreihe (gleichverteilt in [y_lo, y_hi])."""
    sm = SplitMix64(stream_seed(batch_seed, index, 1))
    phases = 2 + sm.below(2)
    return phases, y_lo + (y_hi - y_lo) * sm.random()


def configs_for(inst: dict, c0: float, c_formula_opt: float | None) -> list[tuple[str, float, float]]:
    """Alle Zykluszeiten, die je Kreuzung gemessen werden: (Art, Parameter, Zyklus in s). `grid` = absolutes Raster, `frac` = f·C0, `w120`/`w240` = Webster gedeckelt, `wf` = Formeloptimum."""
    out = [("grid", float(c), float(c)) for c in C.GRID]
    out += [("frac", f, f * c0) for f in C.FACTORS]
    out += [("w120", 0.0, min(c0, 120.0)), ("w240", 0.0, min(c0, 240.0))]
    if c_formula_opt is not None:
        out.append(("wf", 0.0, c_formula_opt))
    return out


def measure_intersection(batch_seed: int, index: int, y_lo: float, y_hi: float, bunch: float = 1.0,
                         n_cal: int = C.N_CAL, n_ev: int = C.N_EV, loss: float = C.LOSS_DEFAULT) -> dict:
    """Eine Kreuzung der Messreihe (Nummer `index` einer Reihe mit dem Zufalls-Seed `batch_seed`): Klasse ziehen, Kreuzung erzeugen, alle Zykluszeiten messen."""
    phases, y_total = draw_class(batch_seed, index, y_lo, y_hi)
    inst_seed = stream_seed(batch_seed, index, 0)
    inst = S.make_instance(inst_seed, phases=phases, y_total=y_total, loss=loss)
    return measure_instance(inst, inst_seed, index, bunch, n_cal, n_ev)


def measure_instance(inst: dict, inst_seed: int, index: int = 0, bunch: float = 1.0, n_cal: int = C.N_CAL, n_ev: int = C.N_EV) -> dict:
    """Alle Zykluszeiten einer gegebenen Kreuzung auf `n_cal` Kalibrier- und `n_ev` Mess-Seeds. Rückgabe: eine JSON-taugliche Messzeile."""
    loss_total = inst["L"]
    c0 = S.webster_cycle(inst["Y"], loss_total)
    c_min = S.shortest_stable_cycle(inst["Y"], loss_total)
    c_wf = S.formula_optimum(inst)
    streams = {(role, s): S.instance_arrivals(inst, inst_seed, role, s, bunch=bunch) for role, n in ((1, n_cal), (2, n_ev)) for s in range(n)}
    rows = []
    for kind, par, cyc in configs_for(inst, c0, c_wf):
        ge, ws = S.splits(inst, cyc)
        cal = [S.intersection_mean_delay(streams[(1, s)], inst, cyc, ge, ws) for s in range(n_cal)]
        ev = [S.intersection_mean_delay(streams[(2, s)], inst, cyc, ge, ws) for s in range(n_ev)]
        row = dict(kind=kind, par=par, C=round(cyc, 6), cal=round(float(np.mean(cal)), 6), ev=round(float(np.mean(ev)), 6),
                   stable=bool(cyc > c_min))
        if kind == "frac" and par == 1.0:
            row["fw3"] = _num(S.formula_mean(inst, cyc, S.d_webster3))
            row["fw09"] = _num(S.formula_mean(inst, cyc, S.d_webster09))
            row["fhcm"] = _num(S.formula_mean(inst, cyc, S.d_hcm))
        rows.append(row)
    return dict(i=index, P=inst["P"], Y=round(inst["Y"], 6), L=loss_total, C0=round(c0, 6), Cmin=round(c_min, 6), Cwf=c_wf,
                groups=len(inst["groups"]), bunch=bunch, configs=rows)


def _num(v: float):
    return None if v != v else round(float(v), 6)


# ---------------------------------------------------------------- Auswertung der Messzeilen
def cfg(rec: dict, kind: str, par: float | None = None) -> dict | None:
    """Die Messzeile einer Art (und eines Parameters) einer Kreuzung."""
    for c in rec["configs"]:
        if c["kind"] == kind and (par is None or abs(c["par"] - par) < 1e-9):
            return c
    return None


def pick(rec: dict, kinds: tuple[str, ...], cap: float | None = None) -> dict | None:
    """Wahl auf den Kalibrier-Seeds: unter den stabilen Zykluszeiten der Art(en) (und bis zur Obergrenze `cap`) die mit der kleinsten Kalibrier-Wartezeit; nie nach Messwerten."""
    cs = [c for c in rec["configs"] if c["kind"] in kinds and c["stable"] and (cap is None or c["C"] <= cap + 1e-9)]
    return min(cs, key=lambda c: c["cal"]) if cs else None


Y_CLASSES = (("Y < 0,6", lambda r: r["Y"] < 0.6), ("0,6 ≤ Y < 0,8", lambda r: 0.6 <= r["Y"] < 0.8),
             ("0,8 ≤ Y < 0,9", lambda r: 0.8 <= r["Y"] < 0.9), ("Y ≥ 0,9", lambda r: r["Y"] >= 0.9), ("alle", lambda r: True))


def ci_median(values, n_boot: int = 2000, seed: int = 5) -> tuple[float, float]:
    """95-%-Bootstrap-Intervall des Medians (feste Ziehungen: gleiche Eingabe, gleiche Grenzen)."""
    x = np.asarray(values, float)
    if len(x) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def ratio_cell(recs: list[dict], kinds: tuple[str, ...] = ("grid",), cap: float | None = None, webster_kind: str = "frac", webster_par: float | None = 1.0) -> dict:
    """Webster gegen das abgestimmte Raster in einer Zelle (eine Y-Klasse): Verhältnis W(Webster)/W(bestes Raster) auf den Mess-Seeds.

    n = Zahl der Kreuzungen mit stabiler Webster-Zykluszeit und stabilem Raster-Zyklus; `within5` = Verhältnis höchstens 1,05; `better` = Webster besser (< 1);
    `edge_hi`/`edge_lo` = Anteil der gewählten Raster-Zyklen an der Ober- bzw. Untergrenze (ein Rand-Anteil ab 10 % heißt: das Raster begrenzt die Abstimmung)."""
    ratios, edge_hi, edge_lo, nogood = [], 0, 0, 0
    top = cap if cap else max(C.GRID)
    for r in recs:
        t = pick(r, kinds, cap)
        w = cfg(r, webster_kind, webster_par)
        if t is None or w is None or not w["stable"]:
            nogood += 1
            continue
        ratios.append(w["ev"] / t["ev"])
        if t["kind"] == "grid":
            edge_hi += abs(t["C"] - top) < 1e-9
            edge_lo += abs(t["C"] - min(C.GRID)) < 1e-9
    n = len(ratios)
    out = dict(n=n, skipped=nogood, edge_hi=int(edge_hi), edge_lo=int(edge_lo), edge_hi_share=(edge_hi / n if n else float("nan")), edge_lo_share=(edge_lo / n if n else float("nan")))
    if n:
        x = np.array(ratios)
        lo, hi = ci_median(x)
        out.update(median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)), ci_lo=lo, ci_hi=hi,
                   within5=int((x <= 1.05).sum()), better=int((x < 1.0).sum()), max=float(x.max()), p90=float(np.percentile(x, 90)))
    return out


def factor_cell(recs: list[dict], factor: float) -> dict:
    """Wartezeit bei f·C0 geteilt durch die bei C0 (Median über die Kreuzungen mit stabilem C0); `unstable` = Kreuzungen, bei denen f·C0 selbst nicht stabil ist."""
    x, unstable = [], 0
    for r in recs:
        w0, w1 = cfg(r, "frac", 1.0), cfg(r, "frac", factor)
        if not w0["stable"]:
            continue
        unstable += not w1["stable"]
        x.append(w1["ev"] / w0["ev"])
    out = dict(n=len(x), unstable=int(unstable))
    if x:
        out.update(median=float(np.median(x)), over12=int(sum(v > 1.2 for v in x)))
    return out


def formula_ratio(recs: list[dict], name: str) -> dict:
    """Formel ÷ Simulation bei Websters Zykluszeit (Median), nur Kreuzungen mit stabilem C0 und allen x < 0,98."""
    x = []
    for r in recs:
        w0 = cfg(r, "frac", 1.0)
        if w0["stable"] and w0.get(name) is not None:
            x.append(w0[name] / w0["ev"])
    return dict(n=len(x), median=float(np.median(x)) if x else float("nan"))
