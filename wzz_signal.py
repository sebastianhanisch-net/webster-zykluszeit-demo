"""Eine Kreuzung: Phasen, Grünzeiten nach Websters Regel, Wartezeit je Fahrzeug und die Formeln der Lehrbücher.

Einheiten: Sekunden, Fahrzeuge (Fz), Ströme in Fz/s (die Anzeige rechnet zusätzlich in Fz/h). Jede Regel ist eine eigene Funktion (DEMO-PLAYBOOK §1b).

Modell „wirksames Grün“: Die Kreuzung hat P Phasen (2 oder 3). Phase p hat ein Bedienfenster der Länge ge_p (wirksames Grün); zwischen zwei Fenstern liegt die
Verlustzeit l. Der Zyklus ist C = Σ ge_p + P·l = Σ ge_p + L. Je Fahrstreifengruppe gibt es eine Warteschlange (FIFO). Die Folgezeit h = 1/s läuft nur im Fenster
(„Grünuhr“). Wartezeit = Bedienbeginn − Ankunft; sie enthält weder Brems- noch Beschleunigungsverlust und ist keine HCM-„control delay“."""

from __future__ import annotations

import numpy as np

import wzz_constants as C
from wzz_arrivals import Stream, poisson_arrivals, stream_seed
from wzz_rng import SplitMix64


# ---------------------------------------------------------------- Websters Regeln
def webster_cycle(y_sum: float, loss_total: float) -> float:
    """Websters Zykluszeit C0 = (1,5·L + 5)/(1 − Y); nur für Y < 1 definiert."""
    if not 0.0 <= y_sum < 1.0:
        raise ValueError("Websters Formel gilt nur für 0 <= Y < 1")
    return (1.5 * loss_total + 5.0) / (1.0 - y_sum)


def shortest_stable_cycle(y_sum: float, loss_total: float) -> float:
    """Kürzester Zyklus, in dem der Grünanteil Σλ_p mindestens Y beträgt: C_min = L/(1 − Y); darunter wächst die Schlange ohne Ende."""
    return loss_total / (1.0 - y_sum)


def splits(inst: dict, cycle: float) -> tuple[np.ndarray, np.ndarray]:
    """Wirksame Grünzeiten ge_p proportional zu y_p (Websters Regel) und Fensterstart ws_p je Phase; die Summe aller ge_p ist C − L."""
    loss = inst["P"] * inst["l"]
    y = np.asarray(inst["y_ph"], float)
    ge = (cycle - loss) * y / y.sum()
    ws = np.concatenate([[0.0], np.cumsum(ge + inst["l"])[:-1]])
    return ge, ws


# ---------------------------------------------------------------- Bedienung einer Gruppe (Grünuhr)
def green_clock(a: np.ndarray, cycle: float, ws: float, ge: float) -> np.ndarray:
    """Grünuhr: kumulierte Fensterzeit (s) zum Zeitpunkt a; das Fenster ist [ws, ws + ge) in jedem Zyklus."""
    t = a - ws
    n = np.floor(t / cycle)
    return n * ge + np.clip(t - n * cycle, 0.0, ge)


def clock_to_time(s: np.ndarray, cycle: float, ws: float, ge: float) -> np.ndarray:
    """Umkehrung der Grünuhr: die Zeit, zu der die Fensterzeit s erreicht ist (s genau am Fensterende gehört zum nächsten Fenster)."""
    n = np.floor(s / ge + 1e-9)
    return n * cycle + ws + np.maximum(s - n * ge, 0.0)


def service_start(a: np.ndarray, cycle: float, ws: float, ge: float, h: float) -> np.ndarray:
    """Bedienbeginn je Fahrzeug (sortierte Ankünfte a): max(Grünuhr der Ankunft, Bedienbeginn des Vorgängers + h), gerechnet auf der Grünuhr."""
    w = green_clock(a, cycle, ws, ge)
    j = np.arange(len(a))
    s = np.maximum.accumulate(w - j * h) + j * h
    return clock_to_time(s, cycle, ws, ge)


def group_delays(a: np.ndarray, cycle: float, ws: float, ge: float, h: float) -> np.ndarray:
    """Wartezeit je Fahrzeug einer Gruppe (s): Bedienbeginn minus Ankunft."""
    return service_start(a, cycle, ws, ge, h) - a


def intersection_mean_delay(arrivals: list[np.ndarray], inst: dict, cycle: float, ge: np.ndarray, ws: np.ndarray,
                            t0: float = C.T_WARM, t_end: float = C.T_HORIZ) -> float:
    """Mittlere Wartezeit (s/Fz) über alle Gruppen, gezählt werden Fahrzeuge mit Ankunft in [t0, t_end] (die ersten 900 s sind Einschwingzeit)."""
    tot = 0.0
    cnt = 0
    for g, a in zip(inst["groups"], arrivals):
        if len(a) == 0:
            continue
        d = group_delays(a, cycle, ws[g["ph"]], ge[g["ph"]], 1.0 / g["s"])
        m = (a >= t0) & (a <= t_end)
        tot += float(d[m].sum())
        cnt += int(m.sum())
    return tot / cnt


# ---------------------------------------------------------------- Formeln der Lehrbücher (Wartezeit je Fahrzeug einer Gruppe)
def d_uniform(cycle: float, ge: float, x: float) -> float:
    """Gleichmäßige Wartezeit d1 = C(1 − λ)²/(2(1 − λ·min(1, x))), λ = ge/C (Fluidnäherung bei gleichmäßigen Ankünften)."""
    lam = ge / cycle
    return cycle * (1 - lam) ** 2 / (2 * (1 - min(1.0, x) * lam))


def d_random_md1(q: float, x: float) -> float:
    """Zufälliger Term d2 = x²/(2q(1 − x)): die M/D/1-Wartezeit bei Dauergrün (Poisson-Ankünfte, feste Bedienzeit); nan bei x >= 1."""
    if x >= 1.0:
        return float("nan")
    return x * x / (2.0 * q * (1.0 - x))


def d_webster3(cycle: float, ge: float, q: float, s: float) -> float:
    """Websters Dreiterm-Form d1 + d2 − 0,65·(C/q²)^(1/3)·x^(2+5λ) (Lesestufe S: am Original zu prüfen); nan bei x >= 1."""
    lam = ge / cycle
    if lam <= 0.0:   # Zyklus nicht länger als die Verlustzeit: kein Grün
        return float("nan")
    x = q / (s * lam)
    if x >= 1.0:
        return float("nan")
    d3 = 0.65 * (cycle / q ** 2) ** (1 / 3) * x ** (2 + 5 * lam)
    return d_uniform(cycle, ge, x) + d_random_md1(q, x) - d3


def d_webster09(cycle: float, ge: float, q: float, s: float) -> float:
    """Vereinfachte Form 0,9·(d1 + d2) (Lesestufe T, NPTEL); nan bei x >= 1."""
    lam = ge / cycle
    if lam <= 0.0:
        return float("nan")
    x = q / (s * lam)
    if x >= 1.0:
        return float("nan")
    return 0.9 * (d_uniform(cycle, ge, x) + d_random_md1(q, x))


def d_hcm(cycle: float, ge: float, q: float, s: float, horizon_h: float = 2.0, k: float = 0.5, i_factor: float = 1.0) -> float:
    """HCM-Form: d1 + d2 mit d2 = 900·T·[(X − 1) + √((X − 1)² + 8·k·I·X/(c·T))], T = 2 h, k = 0,5, I = 1 (Lesestufe T, Wikibooks); c in Fz/h."""
    lam = ge / cycle
    if lam <= 0.0:
        return float("nan")
    x = q / (s * lam)
    cap = s * lam * 3600.0
    d2 = 900 * horizon_h * ((x - 1) + np.sqrt((x - 1) ** 2 + 8 * k * i_factor * x / (cap * horizon_h)))
    return d_uniform(cycle, ge, x) + float(d2)


def formula_mean(inst: dict, cycle: float, fun) -> float:
    """Flussgewichtete Formelwartezeit über alle Gruppen; nan, wenn irgendeine Gruppe x >= 0,98 hat (dort sagt keine Formel etwas Sinnvolles)."""
    ge, _ = splits(inst, cycle)
    num = den = 0.0
    for g in inst["groups"]:
        lam = ge[g["ph"]] / cycle
        if g["q"] / (g["s"] * lam) >= 0.98:
            return float("nan")
        num += g["q"] * fun(cycle, ge[g["ph"]], g["q"], g["s"])
        den += g["q"]
    return num / den


def formula_optimum(inst: dict, fun=d_webster3, c_max: float = 700.0) -> float | None:
    """Zykluszeit (1-s-Raster) mit der kleinsten Formelwartezeit; None, wenn keine stabil ist."""
    y_sum = float(np.sum(inst["y_ph"]))
    best, c_best = np.inf, None
    for cyc in np.arange(max(20, int(inst["P"] * inst["l"] / (1 - y_sum)) + 1), c_max + 1, 1.0):
        v = formula_mean(inst, float(cyc), fun)
        if v == v and v < best:
            best, c_best = v, float(cyc)
    return c_best


# ---------------------------------------------------------------- Kreuzungen erzeugen und Ankünfte ziehen
def make_instance(seed: int, phases: int | None = None, y_total: float | None = None, loss: float = C.LOSS_DEFAULT) -> dict:
    """Zufällige Kreuzung (erfundene Daten) aus einem Zufalls-Seed.

    P Phasen (2 oder 3), Verlustzeit l je Phasenwechsel, Summe der kritischen Flussverhältnisse Y. Phase p hat 1 oder 2 Fahrstreifengruppen (Gegenrichtungen).
    Sättigungsfluss je Gruppe s = 0,5·n·(1 − 0,5·r_L − 0,15·r_R) Fz/s (n Fahrstreifen, Anteil Linksabbieger r_L, Rechtsabbieger r_R; Annahme der Demo);
    bei drei Phasen ist die dritte die Linksabbiegerphase mit einem Fahrstreifen und s = 0,45. In jeder Phase ist eine Gruppe kritisch (q = y_p·s), die anderen
    haben 35 bis 100 % davon. Die Anteile y_p an Y sind zufällig (je mindestens 0,15 vor der Normierung)."""
    sm = SplitMix64(seed)

    def uni(lo, hi):
        return lo + (hi - lo) * sm.random()

    def randint(lo, hi):
        return lo + sm.below(hi - lo + 1)

    p_n = 2 + randint(0, 1) if phases is None else int(phases)
    y_tot = uni(C.Y_MIN, C.Y_MAX) if y_total is None else float(y_total)
    w = np.array([uni(0.5, 1.5) for _ in range(p_n)])
    w = np.maximum(w / w.sum(), 0.15)
    w = w / w.sum()
    groups, y_ph = [], []
    for p in range(p_n):
        y_p = y_tot * w[p]
        y_ph.append(y_p)
        n_groups = 1 + randint(0, 1)
        crit = randint(0, n_groups - 1)
        for gi in range(n_groups):
            if p_n == 3 and p == 2:
                s, n_l, rl, rr = 0.45, 1, 1.0, 0.0
            else:
                n_l = 2 if uni(0, 1) < 0.4 else 1
                rl = uni(0.0, 0.25)
                rr = uni(0.0, 0.15)
                s = 0.5 * n_l * (1 - 0.5 * rl - 0.15 * rr)
            yg = y_p if gi == crit else y_p * uni(0.35, 1.0)
            groups.append(dict(ph=p, s=s, q=yg * s, n=n_l, rl=rl, rr=rr))
    return dict(P=p_n, Y=y_tot, y_ph=y_ph, groups=groups, l=float(loss), L=p_n * float(loss))


def instance_arrivals(inst: dict, seed: int, role: int, index: int, bunch: float = 1.0, horizon: float = C.T_HORIZ) -> list[np.ndarray]:
    """Ankünfte aller Gruppen für einen Messlauf: eigener Strom je (Zufalls-Seed, Rolle, Lauf, Gruppe). Gleiche Marken, gleiche Ankünfte, für jede Zykluszeit."""
    return [poisson_arrivals(g["q"], horizon, Stream(stream_seed(seed, role, index, gi)), bunch=bunch) for gi, g in enumerate(inst["groups"])]


def periodic_arrivals(q: float, horizon: float, phase: float) -> np.ndarray:
    """Gleichmäßige Ankünfte (D/D/1): ein Fahrzeug alle 1/q s, Phase in Sekunden."""
    n = int(horizon * q) + 1
    a = phase + np.arange(n) / q
    return a[a <= horizon]
