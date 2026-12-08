"""Live-Rechnungen der App (eine Kreuzung, eine Straße) und alle Verdikte als reine Funktionen: `verdict_*(…) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`.

Die Verdikte der Messreihen lesen die eingefrorenen Tabellen (`wzz_tables`), die der Live-Rechnungen die Ergebnisse der Rechnung; jede Zahl im Text kommt aus der Eingabe
der Funktion (Test: `tests/test_verdicts.py` an handgesetzten Werten, `tests/test_claims.py` an den Tabellen)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import wzz_arterial as A
import wzz_constants as C
import wzz_raster as R
import wzz_signal as S
import wzz_welle as W
from wzz_arrivals import stream_seed
from wzz_maxband import maxband


@dataclass(frozen=True)
class Settings:
    p: int = C.DEFAULT_P
    y: float = C.DEFAULT_Y
    l: int = C.DEFAULT_L  # noqa: E741  (Symbol l = Verlustzeit je Phasenwechsel)
    arr: int = 0
    xseed: int = C.DEFAULT_X_SEED
    n: int = C.DEFAULT_N_ROAD
    cyc: int = C.DEFAULT_CYCLE_ROAD
    sigma: float = C.DEFAULT_SIGMA
    world: int = C.DEFAULT_WORLD
    rseed: int = C.DEFAULT_R_SEED

    @property
    def bunch(self) -> float:
        return C.BUNCH_SIZE if self.arr == 1 else 1.0

    @property
    def world_index(self) -> int:
        return self.world


def fmt(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma und echtem Minuszeichen."""
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pct(ratio: float, nd: int = 1) -> str:
    """Verhältnis als „+x,x %“ oder „−x,x %“ gegenüber 1."""
    v = 100.0 * (ratio - 1.0)
    return f"{'+' if v >= 0 else '−'}{fmt(abs(v), nd)} %"


# ================================================================ eine Kreuzung (live)
@dataclass(frozen=True)
class CrossAnalysis:
    inst: dict
    inst_seed: int
    rec: dict
    c0: float
    c_min: float
    c_best: float | None     # gewählter Raster-Zyklus (Kalibrier-Seeds); None, wenn kein Raster-Zyklus bis 500 s stabil ist
    w_web: float             # mittlere Wartezeit bei C0 (Mess-Seeds)
    w_best: float | None     # bei c_best (Mess-Seeds)
    ratio: float | None      # w_web / w_best
    edge: str                # "" | "oben" | "unten": der gewählte Zyklus liegt am Rand des Rasters
    curve: list              # je Zyklus: dict(C, sim, dd1, fw3, fw09, fhcm, stable)
    factors: dict            # f -> W(f·C0)/W(C0), nur für stabile f·C0


def cross_instance(s: Settings) -> tuple[dict, int]:
    """Die Kreuzung eines Einstellungssatzes: (Kreuzung, Zufalls-Seed der Ankünfte)."""
    inst_seed = stream_seed(7, s.xseed, s.p, int(round(100 * s.y)), s.l)
    return S.make_instance(inst_seed, phases=s.p, y_total=s.y, loss=float(s.l)), inst_seed


def dd1_mean(inst: dict, cycle: float, fractions=(0.0, 0.25, 0.5, 0.75)) -> float:
    """Wartezeit bei gleichmäßigen Ankünften (D/D/1-Fall): je Gruppe ein Fahrzeug alle 1/q s, Mittel über vier Ankunftsphasen; kein Zufall in den Ankünften."""
    ge, ws = S.splits(inst, cycle)
    vals = []
    for fr in fractions:
        arr = [S.periodic_arrivals(g["q"], C.T_HORIZ, fr / g["q"]) for g in inst["groups"]]
        vals.append(S.intersection_mean_delay(arr, inst, cycle, ge, ws))
    return float(np.mean(vals))


def analyse_cross(s: Settings) -> CrossAnalysis:
    inst, inst_seed = cross_instance(s)
    rec = R.measure_instance(inst, inst_seed, bunch=s.bunch)
    web = R.cfg(rec, "frac", 1.0)
    best = R.pick(rec, ("grid",))
    top, bottom = max(C.GRID), min(C.GRID)
    edge = "" if best is None else ("oben" if abs(best["C"] - top) < 1e-9 else "unten" if abs(best["C"] - bottom) < 1e-9 else "")
    pts = sorted([c for c in rec["configs"] if c["kind"] in ("grid", "frac") and c["C"] <= 300.0], key=lambda c: c["C"])
    curve = []
    for c in pts:
        curve.append(dict(C=c["C"], sim=c["ev"], stable=c["stable"], dd1=dd1_mean(inst, c["C"]) if c["stable"] else float("nan"),
                          fw3=S.formula_mean(inst, c["C"], S.d_webster3), fw09=S.formula_mean(inst, c["C"], S.d_webster09), fhcm=S.formula_mean(inst, c["C"], S.d_hcm)))
    factors = {f: R.cfg(rec, "frac", f)["ev"] / web["ev"] for f in C.FACTORS if f != 1.0 and web["stable"] and R.cfg(rec, "frac", f)["stable"]}
    if best is None:
        return CrossAnalysis(inst, inst_seed, rec, rec["C0"], rec["Cmin"], None, web["ev"], None, None, edge, curve, factors)
    return CrossAnalysis(inst, inst_seed, rec, rec["C0"], rec["Cmin"], best["C"], web["ev"], best["ev"], web["ev"] / best["ev"], edge, curve, factors)


def formula_check(s: Settings) -> dict:
    """Formel gegen Simulation bei Websters Zykluszeit für beide Ankunftsarten derselben Kreuzung (Mess-Seeds, Formel ÷ Simulation)."""
    inst, inst_seed = cross_instance(s)
    c0 = S.webster_cycle(inst["Y"], inst["L"])
    ge, ws = S.splits(inst, c0)
    out = {}
    for label, bunch in (("Poisson", 1.0), ("Pulk", C.BUNCH_SIZE)):
        sims = [S.intersection_mean_delay(S.instance_arrivals(inst, inst_seed, 2, k, bunch=bunch), inst, c0, ge, ws) for k in range(C.N_EV)]
        sim = float(np.mean(sims))
        out[label] = dict(sim=sim, fw3=S.formula_mean(inst, c0, S.d_webster3) / sim, fw09=S.formula_mean(inst, c0, S.d_webster09) / sim,
                          fhcm=S.formula_mean(inst, c0, S.d_hcm) / sim)
    return out


def verdict_cross(a: CrossAnalysis) -> tuple[str, str]:
    """Kernfrage der Kreuzung: Websters Zykluszeit gegen den besten Raster-Zyklus (Wahl auf 12 Kalibrier-, Messung auf 20 anderen Seeds)."""
    if a.c_best is None:
        return "warning", (f"Bei dieser Auslastung ist kein Zyklus des Rasters (bis {int(max(C.GRID))} s) stabil: der kürzeste stabile Zyklus ist C_min = {fmt(a.c_min, 0)} s, Websters Zykluszeit {fmt(a.c0, 0)} s "
                           f"mit mittlerer Wartezeit {fmt(a.w_web)} s. Ein Vergleich mit dem Raster ist nicht möglich.")
    rand = {"oben": f" Der gewählte Raster-Zyklus liegt an der oberen Rastergrenze ({int(max(C.GRID))} s): das Raster begrenzt die Abstimmung.",
            "unten": f" Der gewählte Raster-Zyklus liegt an der unteren Rastergrenze ({int(min(C.GRID))} s): das Raster begrenzt die Abstimmung.", "": ""}[a.edge]
    base = (f"Bei Websters Zykluszeit {fmt(a.c0, 0)} s ist die mittlere Wartezeit **{fmt(a.w_web)} s**, beim besten Raster-Zyklus ({fmt(a.c_best, 0)} s, gewählt auf 12 Kalibrier-Seeds) "
            f"{fmt(a.w_best)} s auf 20 anderen Seeds: Websters Zyklus liegt **{pct(a.ratio)}** daneben (Verhältnis {fmt(a.ratio, 3)}).")
    if a.ratio <= 1.05:
        return "success", base + " Das ist höchstens 5 % mehr: nahe am abgestimmten Raster." + rand
    return "warning", base + " Das sind mehr als 5 % über dem abgestimmten Raster." + rand


def verdict_formula(check: dict) -> tuple[str, str]:
    """E3: Formel gegen Simulation bei Poisson- und bei Pulk-Ankünften (Dreiterm-Form und HCM-Form, Formel ÷ Simulation)."""
    def part(k):
        d = check[k]
        return f"{k}-Ankünften: Dreiterm-Form {pct(d['fw3'])}, HCM-Form {pct(d['fhcm'])} gegenüber der Simulation ({fmt(d['sim'])} s)"
    return "info", "Bei " + part("Poisson") + "; bei " + part("Pulk") + "."


# ================================================================ eine Straße (live)
def road_of(s: Settings) -> dict:
    return A.make_road(stream_seed(11, s.rseed), n=s.n, cycle=float(s.cyc), sigma=s.sigma)


@dataclass(frozen=True)
class RoadLayout:
    road: dict
    offsets: dict            # Regel -> Versatz je Kreuzung
    band: dict | None        # MAXBAND-Ergebnis bei der Mittelgeschwindigkeit
    widths: dict             # Regel -> (Hin-Bandbreite, Rück-Bandbreite) in s, direkt auf einem Raster gemessen


def road_layout(s: Settings) -> RoadLayout:
    """Versatz-Sätze der drei Regeln, die das Zeit-Weg-Diagramm zeigt (simultan, Fahrzeit-Regel, MAXBAND bei Mittelgeschwindigkeit) und ihre Bandbreiten (unabhängig auf einem Raster gemessen)."""
    road = road_of(s)
    mb = maxband(road["D"], road["v"], road["C"], road["g"])
    offsets = {"simultan": A.simultaneous(road["n"]), "Fahrzeit-Regel": A.travel_offsets(road["D"], road["v"], road["C"])}
    if mb is not None:
        offsets["MAXBAND"] = mb["phi"]
    widths = {}
    for name, phi in offsets.items():
        widths[name] = tuple(A.band_interval(phi, road["D"], road["v"], road["C"], road["g"], d)[1] for d in (0, 1))
    return RoadLayout(road, offsets, mb, widths)


def road_compare(s: Settings) -> dict:
    """Alle Regeln auf der Straße des Einstellungssatzes (eine Welt): Abstimmung auf 5, Messung auf 12 anderen Läufen; die Zeile von `wzz_welle.measure_world`."""
    road = road_of(s)
    return W.measure_world(road, s.world_index, with_detail=False)


def verdict_road(rec: dict) -> tuple[str, str]:
    """Live-Vergleich auf einer Straße: MAXBAND (gleich abgestimmt) gegen abgestimmte Fahrzeit-Regel und Zufallssuche; das Verdikt nennt nur diese eine Straße."""
    res = rec["res"]
    z = res["zufall_mittel"]["delay"]
    if "maxband_abgestimmt" not in res:
        return "warning", (f"Für diese Straße hat MAXBAND bei keinem der {len(C.SPEED_FACTORS)} Geschwindigkeitsfaktoren ein Ergebnis: Bei der festen Zykluszeit gibt es keine Versätze mit einer Durchfahrtslinie "
                           "in beiden Richtungen (das Modell verlangt beide Bänder). Verglichen werden können nur die übrigen Regeln.")
    mb, tt, rs = res["maxband_abgestimmt"]["delay"], res["fahrzeit_abgestimmt"]["delay"], res["zufallssuche"]["delay"]
    head = (f"Auf dieser einen Straße (Zähleinheit: Wartezeit je Durchfahrt, Zufall-Mittel {fmt(z)} s): MAXBAND abgestimmt {fmt(mb)} s ({pct(mb / z)}), "
            f"Fahrzeit-Regel abgestimmt {fmt(tt)} s ({pct(tt / z)}), Zufallssuche mit 40 Versatz-Sätzen {fmt(rs)} s ({pct(rs / z)}).")
    if mb < tt and mb < rs:
        return "success", head + " MAXBAND ist hier am besten; eine einzelne Straße zeigt keine Regel, die Messreihe unten zählt über 60 Straßen."
    return "info", head + " Hier ist MAXBAND nicht am besten; eine einzelne Straße zeigt keine Regel, die Messreihe unten zählt über 60 Straßen."


# ================================================================ Verdikte der eingefrorenen Messreihen
MIN_CELL = 10   # Zellen mit weniger Fällen werden nicht gedeutet (nur die Zahl der Fälle steht da)


def _cell_txt(label: str, c: dict) -> str:
    """Eine Zelle der Verhältnistabelle als Satzteil; unter MIN_CELL Fällen nur die Zahl."""
    if c["n"] < MIN_CELL:
        return f"{label}: nur {c['n']} Fälle, keine Aussage"
    return f"{label}: {c['within5']} von {c['n']} innerhalb 5 %, Median {pct(c['median'])}"


def verdict_raster(t: dict, cap: int) -> tuple[str, str]:
    """E2: Websters Zykluszeit gegen das abgestimmte Raster bis `cap` s (Tabellen der Hauptreihe, 240 Kreuzungen): Zahl innerhalb 5 %, Median, Rand; ausgelassene Kreuzungen werden genannt."""
    cells = t["ratio"][str(cap)]
    a = cells["alle"]
    low = cells["Y < 0,6"]
    hi = cells["Y ≥ 0,9"]
    txt = (f"Raster bis {cap} s, {t['n']} erfundene Kreuzungen (Y = 0,30 bis 0,95, Abstimmung auf 12, Messung auf 20 anderen Zufalls-Seeds): Websters Zykluszeit liegt bei **{a['within5']} von {a['n']}** Kreuzungen "
           f"höchstens 5 % über dem auf den Kalibrier-Seeds gewählten Raster-Zyklus (Median {pct(a['median'])}). {_cell_txt('Y < 0,6', low)}; {_cell_txt('Y ≥ 0,9', hi)}. "
           f"Bei {a['edge_hi']} von {a['n']} Kreuzungen liegt der gewählte Raster-Zyklus an der Obergrenze {cap} s.")
    if a["skipped"]:
        txt += f" {a['skipped']} Kreuzungen haben bis {cap} s keinen stabilen Raster-Zyklus und fehlen in dieser Zählung."
    return "info", txt


def verdict_sign(t: dict) -> tuple[str, str]:
    """Das Vorzeichen im Bereich Y 0,8 bis 0,9 hängt an der Rasterobergrenze: Median des Verhältnisses mit Raster bis 120 und bis 240 s, mit Rand."""
    c120, c240 = t["ratio"]["120"]["0,8 ≤ Y < 0,9"], t["ratio"]["240"]["0,8 ≤ Y < 0,9"]
    if min(c120["n"], c240["n"]) < MIN_CELL:
        return "info", f"Bei 0,8 ≤ Y < 0,9 gibt es zu wenige Kreuzungen für den Vergleich (n = {c120['n']} und {c240['n']})."
    flips = c120["median"] < 1.0 <= c240["median"]
    txt = (f"Bei 0,8 ≤ Y < 0,9: Mit Raster bis 120 s liegt Websters Zyklus im Median {pct(c120['median'])} neben dem Raster (besser bei {c120['better']} von {c120['n']}; der gewählte Raster-Zyklus liegt bei "
           f"{c120['edge_hi']} von {c120['n']} an der Obergrenze 120 s, Websters Zyklus darüber). Mit Raster bis 240 s sind es {pct(c240['median'])} (Rand {c240['edge_hi']} von {c240['n']}).")
    if c120.get("skipped"):
        txt += (f" In dieser Klasse hat das Raster bis 120 s bei {c120['skipped']} der {c120['n'] + c120['skipped']} Kreuzungen keinen stabilen Zyklus; sie fehlen im Vergleich bis 120 s (daher {c120['n']} gegen {c240['n']}), "
                "die beiden Vorzeichen gelten also nicht für dieselben Kreuzungen.")
    if not flips:
        return "info", txt
    rand = " Der Rand bis 240 s ist klein." if c240["edge_hi_share"] < 0.10 else " Auch bis 240 s liegt der Rand bei 10 % oder mehr: das Raster begrenzt dort die Abstimmung."
    return "warning", txt + " **Das Vorzeichen des Vergleichs hängt an der Rasterobergrenze.**" + rand


def verdict_factors(t: dict) -> tuple[str, str]:
    """Flachheit: Wartezeit bei f·C0 geteilt durch die bei C0, Median über alle Kreuzungen der Hauptreihe, mit Zahl instabiler Fälle bei f = 0,5 (Verlustzeit 6 s je Phase)."""
    def f(x):
        return t["factor"][x]["alle"]
    txt = (f"Wartezeit bei f·C0 ÷ Wartezeit bei C0 (Median über {f('0.7')['n']} Kreuzungen): f = 0,85: {fmt(f('0.85')['median'], 3)}; f = 1,15: {fmt(f('1.15')['median'], 3)}; "
           f"f = 0,7: {fmt(f('0.7')['median'], 3)}; f = 1,3: {fmt(f('1.3')['median'], 3)}; f = 2: {fmt(f('2.0')['median'], 3)}. "
           f"Bei f = 0,5 ist der Zyklus bei {f('0.5')['unstable']} von {f('0.5')['n']} Kreuzungen instabil (kürzer als C_min = L/(1 − Y); bei l = 6 s je Phase gilt das immer, siehe „So funktioniert“).")
    return "info", txt


def verdict_formula_frozen(t_main: dict, t_pulk: dict) -> tuple[str, str]:
    """E3 eingefroren: Formel ÷ Simulation bei Websters Zykluszeit, Poisson (240 Kreuzungen) gegen Pulk (80 Kreuzungen)."""
    m, p = t_main["formula"], t_pulk["formula"]
    pr = t_pulk["ratio"]["500"]["alle"]
    txt = (f"Poisson-Ankünfte ({m['fw3']['alle']['n']} Kreuzungen): Formel ÷ Simulation bei Websters Zykluszeit im Median {fmt(m['fw3']['alle']['median'], 3)} (Dreiterm-Form), "
           f"{fmt(m['fhcm']['alle']['median'], 3)} (HCM-Form; andere Zähleinheit: sie enthält Brems- und Beschleunigungsverlust, die Simulation nicht). Pulk-Ankünfte der Größe 3 ({p['fw3']['alle']['n']} Kreuzungen, gleicher mittlerer Strom): Dreiterm-Form {fmt(p['fw3']['alle']['median'], 3)}, "
           f"also {fmt(100 * (1 - p['fw3']['alle']['median']), 0)} % zu klein. Websters Zyklus liegt dort im Median {pct(pr['median'])} über dem Raster, bei {pr['within5']} von {pr['n']} höchstens 5 % darüber.")
    return "info", txt


def verdict_welle_frozen(tw: dict, world: str) -> tuple[str, str]:
    """E4: MAXBAND gegen Fahrzeit-Regel und Zufallssuche in einer Welt der Messreihe (60 Straßen), mit gleicher Abstimmung der Geschwindigkeit."""
    w = tw[world]
    p, q, s = w["paired"]["fahrzeit_vs_maxband"], w["paired"]["maxband_vs_suche"], w["paired"]["fahrzeit_vs_suche"]
    rel = w["relative"]
    red = {k: fmt(100 * (1 - rel[k]["median"]), 1) for k in ("maxband_abgestimmt", "fahrzeit_abgestimmt", "zufallssuche")}
    gleich = abs(s["mean"]) < 2 * s["se"]
    suche = (f"Abgestimmte Fahrzeit-Regel minus Zufallssuche mit 40 Versatz-Sätzen: {fmt(s['mean'], 2)} ± {fmt(s['se'], 2)} s (Fahrzeit-Regel besser bei {s['a_better']} von {s['n']})"
             + (": im Mittel nicht zu unterscheiden." if gleich else "."))
    txt = (f"{w['n']} erfundene Straßen, Welt W{world}: Gegenüber dem Zufall-Mittel senkt MAXBAND (Geschwindigkeit wie bei der Fahrzeit-Regel auf 5 Seeds abgestimmt) die Wartezeit je Durchfahrt im Median um {red['maxband_abgestimmt']} %, "
           f"die abgestimmte Fahrzeit-Regel um {red['fahrzeit_abgestimmt']} %, die Zufallssuche um {red['zufallssuche']} %. Gepaart (Mittel ± Standardfehler über die Straßen): Fahrzeit-Regel minus MAXBAND "
           f"{fmt(p['mean'], 2)} ± {fmt(p['se'], 2)} s (MAXBAND besser bei {p['b_better']} von {p['n']}); MAXBAND minus Zufallssuche {fmt(q['mean'], 2)} ± {fmt(q['se'], 2)} s (MAXBAND besser bei {q['a_better']} von {q['n']}). {suche}")
    return "info", txt


def verdict_tuning(tw: dict, world: str) -> tuple[str, str]:
    """E4: Wie viel der Wartezeit-Senkung von MAXBAND kommt aus der Abstimmung der Geschwindigkeit? Mittel der Differenz MAXBAND (Mittelgeschwindigkeit) minus abgestimmt, und die abgestimmte Fahrzeit-Regel dagegen."""
    w = tw[world]
    t, r = w["paired"]["abstimmung_gewinn"], w["paired"]["fahrzeit_vs_maxband_mittel"]
    txt = (f"Welt W{world}: Die Abstimmung der Geschwindigkeit senkt MAXBAND im Mittel um {fmt(t['mean'], 2)} ± {fmt(t['se'], 2)} s je Durchfahrt (Abstimmung besser bei {t['b_better']} von {t['n']}). "
           f"MAXBAND ohne Abstimmung (Mittelgeschwindigkeit) gegen die abgestimmte Fahrzeit-Regel: Fahrzeit-Regel minus MAXBAND {fmt(r['mean'], 2)} ± {fmt(r['se'], 2)} s "
           f"(Fahrzeit-Regel besser bei {r['a_better']} von {r['n']}).")
    return "info", txt


def verdict_gain(tables_by_sigma: dict) -> tuple[str, str]:
    """E5: Rückgang des Gewinns der Fahrzeit-Regel zwischen Kreuzung 1 und 5 (relativ, Welt W0) je Streuung; Satz mit allen Zahlen aus den Tabellen."""
    parts, drops4 = [], []
    for name, g in tables_by_sigma.items():
        k1 = next(x for x in g if x["k"] == 1)
        k4 = next(x for x in g if x["k"] == 4)
        k5 = next(x for x in g if x["k"] == 5)
        drop = 1 - k5["relative"] / k1["relative"]
        parts.append(f"{name}: relativer Gewinn {fmt(k1['relative'], 3)} an Kreuzung 1, {fmt(k5['relative'], 3)} an Kreuzung 5 (Rückgang {fmt(100 * drop, 0)} %)")
        drops4.append(f"{fmt(100 * (1 - k4['relative'] / k1['relative']), 0)} %")
    return "info", ("Welt W0, Gewinn der Fahrzeit-Regel gegen das Zufall-Mittel (1 − Wartezeit der Regel ÷ Wartezeit Zufall): " + "; ".join(parts) + ". "
                    f"Der Verlauf entlang der Straße ist nicht monoton: der Rückgang bis Kreuzung 4 beträgt {', '.join(drops4)} (in derselben Reihenfolge), das Ergebnis hängt von der Endkreuzung ab.")


def verdict_hoch(t: dict) -> tuple[str, str]:
    """Zusatzreihe mit Y = 0,85 bis 0,95 (mehr Kreuzungen im Bereich ab Y ≥ 0,9): Websters Zyklus gegen das Raster bis 500 s und wie viele Webster-Zyklen über 300 s liegen."""
    c = t["ratio"]["500"]["Y ≥ 0,9"]
    over = t["webster_cycle"]["over300"]
    if c["n"] < MIN_CELL:
        return "info", f"Zusatzreihe Y = 0,85 bis 0,95: nur {c['n']} Kreuzungen mit Y ≥ 0,9, keine Aussage."
    return "info", (f"Zusatzreihe Y = 0,85 bis 0,95 ({t['n']} Kreuzungen): Bei Y ≥ 0,9 liegt Websters Zyklus bei {c['within5']} von {c['n']} höchstens 5 % über dem Raster bis 500 s, Median {pct(c['median'])}; "
                    f"bei {over} von {t['n']} Kreuzungen ist Websters Zykluszeit länger als 300 s.")
