"""MAXBAND als gemischt-ganzzahliges Programm (HiGHS über `scipy.optimize.milp`): Offsets, die die Summe der Bandbreiten beider Richtungen maximieren.

Das ist eine vereinfachte Eigenformulierung in Anlehnung an die Darstellung bei Cabezas und García (arXiv 1805.03982, Formulierung LM 2.1): Bandbreite im Grünfenster, ganzzahlige Variablen
je Kreuzung, gemeinsame Zykluszeit als Voraussetzung. Dort sind Zykluszeit und Geschwindigkeiten in Grenzen frei, Linksabbiegerphasen wählbar und ein Straßennetz abgedeckt; hier ist es eine Straße
mit fester Zykluszeit und Geschwindigkeit. Die Demo prüft ihr MILP gegen die Bandbreite, die direkt auf einem Raster von Startzeiten gemessen wird (`wzz_arterial.band_interval`), und gegen
Handrechnungen mit zwei Kreuzungen.

Modell: Kreuzung i hat in jedem Zyklus C das Grünfenster [φ_i + k·C, φ_i + k·C + g). Ein Fahrzeug, das zur Zeit τ an Kreuzung 0 abfährt und mit der Geschwindigkeit v fährt, erreicht Kreuzung i zur Zeit
τ + T_i (T_i = Fahrzeit). Das Hinband ist ein Intervall [a, a + b] der Startzeit, für das alle Kreuzungen im Fenster erreicht werden; das Rückband [c, c + b̄] gilt für die Gegenrichtung (Fahrzeit T_i
rückwärts). Gesucht: φ_i, ganze Zahlen k_i und k̄_i (Fensternummer je Kreuzung) und a, c, b, b̄ mit größter Summe b + b̄."""

from __future__ import annotations

import numpy as np

import wzz_constants as C


def maxband(dist, speed: float, cycle: float, g: float, weights=(1.0, 1.0), time_limit: float = C.MILP_TIME_LIMIT) -> dict | None:
    """Löst MAXBAND für eine Straße (Abstände `dist` in m, Geschwindigkeit `speed` in m/s, Zykluszeit, Grünzeit g).

    Rückgabe: dict mit `phi` (Versatz je Kreuzung, bezogen auf Kreuzung 0), `b`/`bb` (Bandbreite Hin/Rück in s), `a`/`c` (Beginn der Bänder), `status` (scipy: 0 bewiesen optimal,
    1 Zeitgrenze) und `proven` (nur Status 0).

    None, wenn HiGHS keine zulässige Lösung meldet. Das Modell verlangt in BEIDEN Richtungen ein Band (auch der Breite 0, also eine Durchfahrtslinie durch alle Grünfenster) bei einer
    festen Zykluszeit. Das ist genau dann möglich, wenn die Punkte (2·t_i mod 1) (t_i = Fahrzeit bis Kreuzung i in Zyklen) in einen Bogen der Länge 2·g/C des Einheitskreises passen
    (Herleitung und Test: `tests/test_maxband.py`); sonst ist das Modell unzulässig, und die Straße hat für diese Geschwindigkeit kein MAXBAND-Ergebnis."""
    from scipy.optimize import Bounds, LinearConstraint, milp   # schwerer Import: erst hier (kürzerer Kaltstart)

    n = len(dist) + 1
    t = np.concatenate([[0.0], np.cumsum(np.asarray(dist) / speed)]) / cycle   # Zeiten in Einheiten der Zykluszeit: gut konditioniert
    g_s = g / cycle
    nv = 3 * n + 4
    ip, ik, ikb, ia, ic, ib, ibb = 0, n, 2 * n, 3 * n, 3 * n + 1, 3 * n + 2, 3 * n + 3
    rows, lo, hi = [], [], []

    def add(co, lower, upper):
        r = np.zeros(nv)
        for idx, c in co:
            r[idx] += c
        rows.append(r)
        lo.append(lower)
        hi.append(upper)

    for i in range(n):
        add([(ip + i, 1), (ik + i, 1.0), (ia, -1)], -np.inf, t[i])                      # Hinband beginnt nicht vor dem Fenster
        add([(ia, 1), (ib, 1), (ip + i, -1), (ik + i, -1.0)], -np.inf, g_s - t[i])        # und endet nicht nach dem Fenster
        add([(ip + i, 1), (ikb + i, 1.0), (ic, -1)], -np.inf, -t[i])                    # Rückband (Gegenrichtung, Fahrzeit rückwärts)
        add([(ic, 1), (ibb, 1), (ip + i, -1), (ikb + i, -1.0)], -np.inf, g_s + t[i])
    lb = np.zeros(nv)
    ub = np.zeros(nv)
    ub[ip:ip + n] = 1.0 - 1e-9
    k_max = float(np.ceil(t[-1])) + 3.0   # Fensternummern: die Fahrzeit der Straße in Zyklen plus Reserve genügt (große Grenzen machten HiGHS numerisch unsicher)
    lb[ik:ik + 2 * n] = -k_max
    ub[ik:ik + 2 * n] = k_max
    ub[ia] = 1.0
    ub[ic] = 1.0
    ub[ib] = g_s
    ub[ibb] = g_s
    integrality = np.zeros(nv)
    integrality[ik:ik + 2 * n] = 1
    obj = np.zeros(nv)
    obj[ib], obj[ibb] = -weights[0], -weights[1]
    constraints = LinearConstraint(np.array(rows), lo, hi)
    res = None
    for presolve in (True, False):   # HiGHS meldete bei einer Straße "unzulässig" für ein sicher zulässiges Modell: zweiter Versuch ohne Presolve
        res = milp(obj, constraints=constraints, bounds=Bounds(lb, ub), integrality=integrality,
                   options=dict(time_limit=time_limit, mip_rel_gap=0.0, presolve=presolve))
        if res.x is not None:
            break
    if res.x is None:
        return None
    x = res.x
    shift = x[ip]   # alle Versätze werden so verschoben, dass Kreuzung 0 bei 0 liegt; die Bänder verschieben sich mit
    return dict(phi=np.mod(x[ip:ip + n] - shift, 1.0) * cycle, b=float(x[ib]) * cycle, bb=float(x[ibb]) * cycle,
                a=float(np.mod(x[ia] - shift, 1.0)) * cycle, c=float(np.mod(x[ic] - shift, 1.0)) * cycle,
                status=int(res.status), proven=bool(res.status == 0))
