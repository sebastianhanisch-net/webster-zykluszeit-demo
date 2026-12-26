"""Zweite, unabhängige Auswertung der Rohzeilen (`data/raw_*.jsonl`): nur numpy und die Schlüssel der Zeilen, ohne `wzz_raster`, `wzz_tables`, `wzz_welle` und `wzz_evaluation`.

`snippets(raw)` liefert je Schlüssel den Text, den die README enthalten muss (`tests/test_claims.py`). Die Zahlen der README sind also nie aus den Auswertungsfunktionen der App
abgeschrieben, und ein Fehler in `wzz_tables` fällt hier auf."""

from __future__ import annotations

import math

import numpy as np


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pc(ratio, nd=1):
    """Verhältnis als „+x,x %“ oder „−x,x %“."""
    v = 100.0 * (ratio - 1.0)
    return ("+" if v >= 0 else "−") + de(abs(v), nd) + " %"


def sg(x, nd=2):
    return ("+" if x > 0 else "") + de(x, nd)


def _grid(r, cap=None):
    return [c for c in r["configs"] if c["kind"] == "grid" and c["stable"] and (cap is None or c["C"] <= cap + 1e-9)]


def _web(r):
    return next(c for c in r["configs"] if c["kind"] == "frac" and abs(c["par"] - 1.0) < 1e-9)


def _frac(r, f):
    return next(c for c in r["configs"] if c["kind"] == "frac" and abs(c["par"] - f) < 1e-9)


def ratios(rows, cap=None, y_lo=0.0, y_hi=9.0):
    """Verhältnis W(Webster)/W(bestes Raster bis cap) je Kreuzung der Y-Spanne; Rückgabe (Verhältnisse, Zahl am Rand cap, Zahl ohne stabilen Zyklus)."""
    out, edge, skipped = [], 0, 0
    for r in rows:
        if not (y_lo <= r["Y"] < y_hi):
            continue
        g = _grid(r, cap)
        w = _web(r)
        if not g or not w["stable"]:
            skipped += 1
            continue
        best = min(g, key=lambda c: c["cal"])
        out.append(w["ev"] / best["ev"])
        edge += abs(best["C"] - (cap if cap else 500.0)) < 1e-9
    return np.array(out), edge, skipped


def factor_median(rows, f):
    x = [_frac(r, f)["ev"] / _web(r)["ev"] for r in rows if _web(r)["stable"]]
    return float(np.median(x)), sum(not _frac(r, f)["stable"] for r in rows)


def formula_median(rows, key):
    x = [_web(r)[key] / _web(r)["ev"] for r in rows if _web(r)["stable"] and _web(r).get(key) is not None]
    return float(np.median(x))


def best_factor_counts(rows):
    out: dict[float, int] = {}
    for r in rows:
        fs = [c for c in r["configs"] if c["kind"] == "frac" and c["stable"]]
        if fs:
            b = min(fs, key=lambda c: c["ev"])["par"]
            out[b] = out.get(b, 0) + 1
    return out


def road_rel(rows, rule, world):
    x = [r["res"][rule]["delay"] / r["res"]["zufall_mittel"]["delay"] for r in rows if r["world"] == world and rule in r["res"]]
    return float(np.median(x)), len(x)


def road_paired(rows, a, b, world):
    d = np.array([r["res"][a]["delay"] - r["res"][b]["delay"] for r in rows if r["world"] == world and a in r["res"] and b in r["res"]])
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), se, int((d < 0).sum()), len(d)


def road_paired_rel(rows, a, b, world):
    """Gepaarte relative Differenz je Straße, (Wartezeit a − Wartezeit b) ÷ Zufall-Mittel der Straße: (Mittel, Median, mittleres Zufall-Mittel in s)."""
    rr = [r for r in rows if r["world"] == world and a in r["res"] and b in r["res"]]
    z = np.array([r["res"]["zufall_mittel"]["delay"] for r in rr])
    d = np.array([r["res"][a]["delay"] - r["res"][b]["delay"] for r in rr]) / z
    return float(d.mean()), float(np.median(d)), float(z.mean())


def gain_rel(rows, world, k, rule="fahrzeit_hin"):
    """Mittel von 1 − Wartezeit(Regel)/Wartezeit(Zufall-Mittel) an Kreuzung k (Richtung 0) über die Straßen mit mehr als k Kreuzungen."""
    v = []
    for r in rows:
        if r["world"] != world or r["n"] <= k:
            continue
        a, z = r["res"][rule], r["res"]["zufall_mittel"]
        wr = np.sum(a["sw"][k]) / np.sum(a["cn"][k])
        wz = np.sum(z["sw"][k]) / np.sum(z["cn"][k])
        v.append(1 - wr / wz)
    return float(np.mean(v)), len(v)


def snippets(raw: dict) -> dict[str, str]:
    """Text je Schlüssel, den die README enthalten muss."""
    s: dict[str, str] = {}
    main, hoch, pulk = raw["main"], raw["hoch"], raw["pulk"]
    r_all, _, _ = ratios(main)
    s["main_within"] = f"{int((r_all <= 1.05).sum())} von {len(r_all)}"
    s["main_median"] = pc(float(np.median(r_all)))
    r_lo, _, _ = ratios(main, y_hi=0.9)
    s["main_lt09"] = f"{int((r_lo <= 1.05).sum())} von {len(r_lo)}"
    r_hi, _, _ = ratios(main, y_lo=0.9)
    s["main_hi"] = f"{int((r_hi <= 1.05).sum())} von {len(r_hi)}"
    s["main_hi_median"] = pc(float(np.median(r_hi)))
    h_hi, _, _ = ratios(hoch, y_lo=0.9)
    s["hoch_hi"] = f"{int((h_hi <= 1.05).sum())} von {len(h_hi)}"
    s["hoch_hi_median"] = pc(float(np.median(h_hi)))
    h_all, _, _ = ratios(hoch)
    s["hoch_all_median"] = f"über alle {len(h_all)} Median {pc(float(np.median(h_all)))}"
    for cap in (120, 240):
        x, edge, _ = ratios(main, cap=cap, y_lo=0.8, y_hi=0.9)
        s[f"flip{cap}_median"] = pc(float(np.median(x)))
        s[f"flip{cap}_edge"] = f"{edge} von {len(x)}"
        if cap == 120:
            s["flip120_better"] = f"{int((x < 1).sum())} von {len(x)}"
    s["main_over120"] = f"{sum(_web(r)['C'] > 120 for r in main)} von {len(main)}"
    s["main_over300"] = f"{sum(_web(r)['C'] > 300 for r in main)} von {len(main)}"
    best_c = [min(_grid(r), key=lambda c: c['cal'])["C"] / r["C0"] for r in main]
    s["main_best_over_c0"] = de(float(np.median(best_c)), 3)
    for f in (0.7, 0.85, 1.15, 1.3, 2.0):
        s[f"factor_{f}"] = de(factor_median(main, f)[0], 3)
    s["factor_05_unstable"] = f"{factor_median(main, 0.5)[1]} von {len(main)}"
    s["best_factor_085"] = f"{best_factor_counts(main).get(0.85, 0)} von {len(main)}"
    s["fw3_main"] = de(formula_median(main, "fw3"), 3)
    s["fhcm_main"] = de(formula_median(main, "fhcm"), 3)
    s["fw3_pulk"] = de(formula_median(pulk, "fw3"), 3)
    r_p, _, _ = ratios(pulk)
    s["pulk_median"] = pc(float(np.median(r_p)))
    s["pulk_within"] = f"{int((r_p <= 1.05).sum())} von {len(r_p)}"
    bf = best_factor_counts(pulk)
    s["pulk_best_gt1"] = f"{sum(v for k, v in bf.items() if k > 1.0)} von {len(pulk)}"
    s["pulk_best_over_c0"] = de(float(np.median([min(_grid(r), key=lambda c: c['cal'])['C'] / r['C0'] for r in pulk])), 2)
    w = raw["welle"]
    for world in (0, 1, 2):
        for key, rule in (("fz", "fahrzeit_abgestimmt"), ("mb", "maxband_abgestimmt"), ("zs", "zufallssuche")):
            med, _ = road_rel(w, rule, world)
            s[f"welle_w{world}_{key}"] = de(100 * (1 - med), 1) + " %"
        m, se, better, n = road_paired(w, "fahrzeit_abgestimmt", "maxband_abgestimmt", world)
        s[f"welle_w{world}_fz_mb"] = f"{sg(m)} ± {de(se, 2)} s"
        s[f"welle_w{world}_mb_better"] = f"{n - better} von {n}"
        m, se, better, n = road_paired(w, "fahrzeit_abgestimmt", "zufallssuche", world)
        s[f"welle_w{world}_fz_zs"] = f"{sg(m)} ± {de(se, 2)} s"
        s[f"welle_w{world}_fz_zs_better"] = f"{better} von {n}"
        m, se, better, n = road_paired(w, "maxband_abgestimmt", "zufallssuche", world)
        s[f"welle_w{world}_mb_zs"] = f"{better} von {n}"
        m, se, _, _ = road_paired(w, "maxband", "maxband_abgestimmt", world)
        s[f"welle_w{world}_tuning"] = f"{de(m, 2)} s"
        m, se, _, n = road_paired(w, "fahrzeit_abgestimmt", "maxband", world)
        s[f"welle_w{world}_fz_mbmittel"] = f"{sg(m)} ± {de(se, 2)} s"
    # Gepaarte relative Differenz je Straße gegen die Differenz zweier Mediane (README, Absatz „Prozent gegen Sekunden“)
    for world in (0, 1, 2):
        for key, a, b in (("fz_mb", "fahrzeit_abgestimmt", "maxband_abgestimmt"), ("fz_zs", "fahrzeit_abgestimmt", "zufallssuche")):
            mean, med, zmean = road_paired_rel(w, a, b, world)
            s[f"welle_w{world}_{key}_relmean"] = pc(1 + mean)
            s[f"welle_w{world}_{key}_relmedian"] = pc(1 + med)
        s[f"welle_w{world}_zufall_mittel"] = de(zmean, 1)
    # Raster bei Y ≥ 0,9 und die ausgelassenen Kreuzungen bei 0,8 ≤ Y < 0,9
    x120, _, sk120 = ratios(main, cap=120, y_lo=0.9)
    x240, _, sk240 = ratios(main, cap=240, y_lo=0.9)
    s["hi120_skipped"] = f"{sk120} von {len(x120) + sk120}"
    s["hi240_skipped"] = f"{sk240} von {len(x240) + sk240}"
    s["hi240_within"] = f"{int((x240 <= 1.05).sum())} von {len(x240)}"
    s["hi240_median"] = pc(float(np.median(x240)))
    x120b, _, sk120b = ratios(main, cap=120, y_lo=0.8, y_hi=0.9)
    s["flip120_skipped"] = f"{sk120b} der {len(x120b) + sk120b}"
    s["welle_missing_total"] = f"{sum(len(r['maxband_missing']) for r in w)} von {len(w) // 3 * 7 * 3}"
    for world in (1, 2):
        ok = [r for r in w if r["world"] == world and min(r["flow"]) >= 0.92 and max(r["flow"]) <= 1.18]
        s[f"welle_w{world}_balanced_n"] = f"{len(ok)} von 60"
        s[f"welle_w{world}_balanced_mb_better"] = f"{sum(r['res']['maxband_abgestimmt']['delay'] < r['res']['fahrzeit_abgestimmt']['delay'] for r in ok)} von {len(ok)}"
        fl = [x for r in w if r["world"] == world for x in r["flow"]]
        s[f"welle_w{world}_flow_extremes"] = f"{de(min(fl), 2)} und {de(max(fl), 2)}"
    s["welle_missing"] = f"{sum(len(r['maxband_missing']) for r in w if r['world'] == 0)} von {len({r['i'] for r in w}) * 7}"
    for block in ("sigma025", "sigma040"):
        s[f"{block}_missing"] = f"{sum(len(r['maxband_missing']) for r in raw[block] if r['world'] == 0)} von {len({r['i'] for r in raw[block]}) * 7}"
        s[f"{block}_mittel_roads"] = f"{sum('maxband' in r['res'] for r in raw[block] if r['world'] == 0)}"
    for block in ("sigma025", "sigma040"):
        for world in (0,):
            m, se, better, n = road_paired(raw[block], "fahrzeit_abgestimmt", "zufallssuche", world)
            s[f"{block}_w{world}_fz_zs"] = f"{sg(m)} ± {de(se, 2)} s"
            s[f"{block}_w{world}_fz_zs_better"] = f"{better} von {n}"
            m, se, better, n = road_paired(raw[block], "fahrzeit_abgestimmt", "maxband_abgestimmt", world)
            s[f"{block}_w{world}_fz_mb"] = f"{sg(m)} ± {de(se, 2)} s"
            d = [r["res"]["fahrzeit_abgestimmt"]["delay"] - r["res"]["maxband_abgestimmt"]["delay"] for r in raw[block]
                 if r["world"] == world and "fahrzeit_abgestimmt" in r["res"] and "maxband_abgestimmt" in r["res"]]
            s[f"{block}_w{world}_mb_better"] = f"{sum(x > 0 for x in d)} von {len(d)}"       # strikt besser; Gleichstände zählen nicht mit
            s[f"{block}_w{world}_mb_ties"] = f"je ein Gleichstand" if sum(x == 0 for x in d) == 1 else f"{sum(x == 0 for x in d)} Gleichstände"
    for name, rows in (("welle", w), ("sigma025", raw["sigma025"]), ("sigma040", raw["sigma040"])):
        g1, n1 = gain_rel(rows, 0, 1)
        g5, n5 = gain_rel(rows, 0, 5)
        s[f"{name}_gain_k1"] = de(g1, 3)
        s[f"{name}_gain_k5"] = de(g5, 3)
        s[f"{name}_gain_drop"] = de(100 * (1 - g5 / g1), 0) + " %"
    return s
