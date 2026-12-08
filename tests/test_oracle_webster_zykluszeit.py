"""Orakel-Test webster-zykluszeit-demo: die Kernroutinen gegen einen anderen Rechenweg.

1. Wartezeit an der Kreuzung: die vektorisierte Grünuhr gegen eine Schleife in exakter Bruchrechnung (`oracle_signal`), auf Mini-Instanzen mit festen Zufallsständen.
2. Das Mittel der Kreuzung gegen die Definition („Bedienbeginn minus Ankunft“, Ankunft in [900; 7200] s), aus den Ankünften neu bestimmt.
3. Zufälliger Term der Formel gegen die Simulation: Poisson-Ankünfte an einer Dauergrün-Bedienstelle sind eine M/D/1-Warteschlange; die simulierte Wartezeit liegt im Band der Formel x/(2(1 − x))/s.
4. MAXBAND gegen die Aufzählung aller ganzzahligen Versatz-Sätze auf einer kleinen Straße (Bandbreite je Satz unabhängig auf einem Raster gemessen).

Orakel am Handbeispiel vorher geprüft: `test_signal.py` (Beispiele B und D) und `test_maxband.py` (Beispiel F)."""

import itertools
from fractions import Fraction as Fr

import numpy as np
import pytest

import wzz_arrivals as AR
import wzz_arterial as A
import wzz_constants as C
import wzz_signal as S
from oracle_signal import brute_force_delays
from wzz_maxband import maxband


@pytest.mark.parametrize("seed", range(25))
def test_gruenuhr_gegen_bruchrechnung_auf_mini_instanzen(seed):
    rng = np.random.default_rng(seed)
    cyc = Fr(int(rng.integers(30, 120)))
    ge = Fr(int(rng.integers(8, int(cyc) - 4)))
    ws = Fr(int(rng.integers(0, int(cyc))))
    h = Fr(int(rng.choice([3, 4, 5])), 2)
    n = int(rng.integers(0, 60))
    a = sorted(Fr(int(x), 4) for x in rng.integers(0, 4 * 1500, size=n))   # gleiche Ankunftszeiten (Gleichstand) kommen vor
    bf = brute_force_delays(a, cyc, ge, h, ws=ws)
    kern = S.group_delays(np.array([float(x) for x in a]), float(cyc), float(ws), float(ge), float(h))
    assert kern == pytest.approx([float(x) for x in bf], abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_kreuzungsmittel_gegen_die_definition(seed):
    inst = S.make_instance(1000 + seed)
    arr = S.instance_arrivals(inst, 3, 1, seed)
    cyc = float(S.webster_cycle(inst["Y"], inst["L"]))
    ge, ws = S.splits(inst, cyc)
    tot = cnt = 0
    for g, a in zip(inst["groups"], arr):
        d = brute_force_delays(list(a), cyc, float(ge[g["ph"]]), 1.0 / g["s"], ws=float(ws[g["ph"]]))
        sel = (a >= C.T_WARM) & (a <= C.T_HORIZ)
        tot += float(np.asarray(d)[sel].sum())
        cnt += int(sel.sum())
    assert S.intersection_mean_delay(arr, inst, cyc, ge, ws) == pytest.approx(tot / cnt, abs=1e-6)


@pytest.mark.parametrize("x", [0.3, 0.5, 0.7])
def test_zufaelliger_term_gegen_simulation_einer_md1_bedienstelle(x):
    """Dauergrün (Grünfenster = Zykluszeit), s = 0,5, h = 2 s: mittlere Wartezeit der Simulation gegen x/(2(1 − x))·h."""
    s_rate, q = 0.5, 0.5 * x
    w = []
    for k in range(24):
        a = AR.poisson_arrivals(q, 40000.0, AR.Stream(AR.stream_seed(77, k)))
        d = S.group_delays(a, 100.0, 0.0, 100.0, 1.0 / s_rate)
        w.append(d[a >= 2000.0].mean())
    assert np.mean(w) == pytest.approx(x / (2 * (1 - x)) / s_rate, rel=0.07)
    assert S.d_random_md1(q, x) == pytest.approx(x / (2 * (1 - x)) / s_rate)


def test_maxband_gegen_aufzaehlung_aller_ganzzahligen_versaetze():
    """Straße mit drei Kreuzungen (Fahrzeiten 7 s und 12 s, C = 40 s, Grün 20 s, alles ganzzahlig): beste Bandsumme über alle 40·40 ganzzahligen Versatz-Sätze (Bänder auf
    einem Raster von 0,1 s gemessen) gegen das MILP."""
    dist, speed, cyc, g = [70.0, 120.0], 10.0, 40.0, 20.0
    best = 0.0
    for p1, p2 in itertools.product(range(40), repeat=2):
        phi = np.array([0.0, float(p1), float(p2)])
        s = A.band_interval(phi, dist, speed, cyc, g, 0, grid=400)[1] + A.band_interval(phi, dist, speed, cyc, g, 1, grid=400)[1]
        best = max(best, s)
    r = maxband(dist, speed, cyc, g)
    assert r["proven"]
    assert r["b"] + r["bb"] == pytest.approx(best, abs=0.25)
