"""Messung einer Straße im Reiter „Grüne Welle“: alle Versatz-Regeln gegeneinander, abgestimmt auf Kalibrier-Läufen, gemessen auf anderen, gepaart (gemeinsame Zufallszahlen).

Regeln (Gegner): simultan; alternierend; Fahrzeit-Regel (Versatz = Fahrzeit bei Mittelgeschwindigkeit, Richtung hin); Fahrzeit-Regel abgestimmt (Richtung und Geschwindigkeitsfaktor
0,7 bis 1,3 gewählt auf den Kalibrier-Läufen); Zufallssuche (bester von 40 Versatz-Sätzen auf den Kalibrier-Läufen); MAXBAND mit der Mittelgeschwindigkeit; MAXBAND abgestimmt (derselbe Faktor-Raster wie die
Fahrzeit-Regel, gleiche Kalibrier-Läufe). Bezug aller Prozentzahlen: das Zufall-Mittel (Mittel über 24 zufällige Versatz-Sätze auf den Mess-Läufen)."""

from __future__ import annotations

import numpy as np

import wzz_arterial as A
import wzz_constants as C
from wzz_maxband import maxband

RULES = ("simultan", "alternierend", "fahrzeit_hin", "fahrzeit_abgestimmt", "zufallssuche", "maxband", "maxband_abgestimmt")
RULE_LABEL = {
    "simultan": "simultan", "alternierend": "alternierend", "fahrzeit_hin": "Fahrzeit-Regel (Mittelgeschwindigkeit)",
    "fahrzeit_abgestimmt": "Fahrzeit-Regel, abgestimmt", "zufallssuche": "Zufallssuche (40 Versatz-Sätze)", "maxband": "MAXBAND (Mittelgeschwindigkeit)",
    "maxband_abgestimmt": "MAXBAND, abgestimmt", "zufall_mittel": "Zufall-Mittel (Bezug)",
}
DETAIL_RULES = ("fahrzeit_hin", "zufall_mittel")


def solve_maxband_family(road: dict) -> dict:
    """MAXBAND für jeden Geschwindigkeitsfaktor des Rasters; Schlüssel = Faktor, Wert = Ergebnis von `maxband` (Faktoren ohne Lösung fehlen)."""
    out = {}
    for vf in C.SPEED_FACTORS:
        r = maxband(road["D"], road["v"] * vf, road["C"], road["g"])
        if r is not None:
            out[vf] = r
    return out


def build_offsets(road: dict, cal: list, world: int, mb: dict) -> tuple[dict, dict]:
    """Die Versatz-Sätze aller Regeln (abgestimmt auf `cal`) und die Wahl der Abstimmungen. Rückgabe (Versätze, Wahl)."""
    n, cyc = road["n"], road["C"]
    phis = {"simultan": A.simultaneous(n), "alternierend": A.alternating(n, cyc), "fahrzeit_hin": A.travel_offsets(road["D"], road["v"], cyc)}
    phis["fahrzeit_abgestimmt"], tt_choice = A.tune_travel_time(road, cal, world)
    phis["zufallssuche"] = A.random_search(road, cal, world)
    best = (np.inf, None, None)
    if 1.0 in mb:
        phis["maxband"] = mb[1.0]["phi"]
    for vf, r in mb.items():
        score = float(np.mean(A.evaluate(r["phi"], road, cal, world)[0]))
        if score < best[0]:
            best = (score, r["phi"], vf)
    if best[1] is not None:
        phis["maxband_abgestimmt"] = best[1]
    return phis, dict(fahrzeit=tt_choice, maxband_faktor=best[2])


def measure_world(road: dict, world: int, mb: dict | None = None, n_cal: int = C.N_ROAD_CAL, n_ev: int = C.N_ROAD_EV, with_detail: bool = True) -> dict:
    """Eine Straße in einer Welt (0, 1 oder 2): Wartezeit je Durchfahrt aller Regeln auf den Mess-Läufen. JSON-taugliche Zeile."""
    mb = solve_maxband_family(road) if mb is None else mb
    cal = A.road_streams(road, 1, n_cal)
    ev = A.road_streams(road, 2, n_ev)
    phis, choice = build_offsets(road, cal, world, mb)
    rnd_sets = [A.random_offsets(road, 9202, k) for k in range(C.N_RANDOM_MEAN)]
    res = {}
    for name, phi in phis.items():
        d, s, acc = A.evaluate(phi, road, ev, world, detail=True)
        res[name] = dict(delay=float(np.mean(d)), stops=float(np.mean(s)), phi=[round(float(x), 4) for x in phi])
        if with_detail and name in DETAIL_RULES:
            res[name].update(sw=np.round(acc[0][0], 4).tolist(), cn=np.round(acc[1][0], 4).tolist())
    zm = A.random_mean(rnd_sets, road, ev, world)
    res["zufall_mittel"] = dict(delay=float(np.mean(zm["delay"])), stops=float(np.mean(zm["stops"])))
    if with_detail:
        res["zufall_mittel"].update(sw=np.round(zm["sw"][0], 4).tolist(), cn=np.round(zm["cn"][0], 4).tolist())
    flow = _flow_along(res["fahrzeit_hin"]) if "sw" in res.get("fahrzeit_hin", {}) else None
    band = None
    if 1.0 in mb:
        band = [round(mb[1.0]["b"], 4), round(mb[1.0]["bb"], 4)]
    missing = [vf for vf in C.SPEED_FACTORS if vf not in mb]   # Faktoren, bei denen HiGHS keine Lösung fand (das Modell verlangt in beiden Richtungen ein Band, auch der Breite 0)
    return dict(world=world, n=road["n"], C=road["C"], g=round(road["g"], 4), sigma=round(road["sigma"], 4), v=round(road["v"], 4), choice=_jsonable(choice), maxband_missing=missing,
                maxband_band=band, maxband_proven=bool(all(r["proven"] for r in mb.values())) if mb else None, flow=flow, res=res)


def _flow_along(entry: dict):
    """Durchfahrten je Kreuzung (Richtung 0) geteilt durch die an Kreuzung 0: der Strom entlang der Straße (Prüfgröße: er soll nicht wachsen oder schrumpfen)."""
    cn = np.asarray(entry["cn"]).sum(axis=1)
    return [round(float(x / cn[0]), 4) for x in cn]


def _jsonable(choice: dict) -> dict:
    tt = choice["fahrzeit"]
    return dict(fahrzeit=[int(tt[0]), float(tt[1])], maxband_faktor=choice["maxband_faktor"])


# ---------------------------------------------------------------- Auswertung
def paired(rows: list[dict], a: str, b: str, world: int) -> dict:
    """Gepaarter Unterschied a − b der Wartezeit je Durchfahrt (s) über die Straßen: Mittel, Standardfehler, Zahl der Straßen mit a besser (kleiner) als b."""
    d = np.array([r["res"][a]["delay"] - r["res"][b]["delay"] for r in rows if r["world"] == world and a in r["res"] and b in r["res"]])
    n = len(d)
    return dict(n=n, mean=float(d.mean()) if n else float("nan"), se=float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), a_better=int((d < 0).sum()), b_better=int((d > 0).sum()))


def relative_to_random(rows: list[dict], rule: str, world: int) -> dict:
    """Verhältnis Wartezeit der Regel ÷ Zufall-Mittel je Straße: Median, Quartile, Zahl der Straßen mit Verhältnis < 1."""
    x = np.array([r["res"][rule]["delay"] / r["res"]["zufall_mittel"]["delay"] for r in rows if r["world"] == world and rule in r["res"]])
    return dict(n=len(x), median=float(np.median(x)) if len(x) else float("nan"), q1=float(np.percentile(x, 25)) if len(x) else float("nan"),
                q3=float(np.percentile(x, 75)) if len(x) else float("nan"), better=int((x < 1).sum()))


def gain_by_position(rows: list[dict], world: int, rule: str = "fahrzeit_hin", road_filter=None) -> list[dict]:
    """Gewinn der Regel gegen das Zufall-Mittel je Kreuzungsposition k (Richtung 0): Wartezeit Zufall minus Regel in s je Durchfahrt, Mittel und Standardfehler über die Straßen.
    k = 0 ist die erste Kreuzung (ohne Wirkung des Versatzes). Klasse 0 = Fahrzeuge vom Rand der Straße, `alle` = beide Klassen. `relativ` = 1 − Regel/Zufall (Mittel der Verhältnisse). Klasse 1 = Fahrzeuge aus Nebenstraßen (nur in W1 und W2)."""
    out = []
    n_max = max(r["n"] for r in rows if r["world"] == world)
    for k in range(1, n_max):
        g_all, g_c0, g_c1, rel = [], [], [], []
        for r in rows:
            if r["world"] != world or r["n"] <= k or (road_filter and not road_filter(r)):
                continue
            ru, zm = r["res"][rule], r["res"]["zufall_mittel"]
            sw_r, cn_r, sw_z, cn_z = (np.asarray(x) for x in (ru["sw"], ru["cn"], zm["sw"], zm["cn"]))
            w_r, w_z = sw_r[k].sum() / cn_r[k].sum(), sw_z[k].sum() / cn_z[k].sum()
            g_all.append(w_z - w_r)
            rel.append(1 - w_r / w_z)
            if cn_r[k, 0] > 0 and cn_z[k, 0] > 0:
                g_c0.append(sw_z[k, 0] / cn_z[k, 0] - sw_r[k, 0] / cn_r[k, 0])
            if cn_r[k, 1] > 0 and cn_z[k, 1] > 0:
                g_c1.append(sw_z[k, 1] / cn_z[k, 1] - sw_r[k, 1] / cn_r[k, 1])
        if g_all:
            out.append(dict(k=k, n=len(g_all), gain=float(np.mean(g_all)), gain_se=float(np.std(g_all, ddof=1) / np.sqrt(len(g_all))) if len(g_all) > 1 else float("nan"),
                            relative=float(np.mean(rel)), gain_class0=float(np.mean(g_c0)) if g_c0 else float("nan"),
                            gain_class1=float(np.mean(g_c1)) if g_c1 else float("nan")))
    return out
