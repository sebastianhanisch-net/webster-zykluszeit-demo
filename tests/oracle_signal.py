"""Unabhängige Rechenwege für die Kreuzungsmessung (Orakel): Brute Force in Echtzeit, Fahrzeug für Fahrzeug, in Brüchen oder Gleitkomma.

Nichts davon steht im Kern; der Kern rechnet vektorisiert auf der Grünuhr (`wzz_signal.service_start`). Hier läuft eine Schleife über die Fahrzeuge mit dem Zustand
„Server frei ab t_free“: Bedienbeginn = frühester Zeitpunkt ab max(Ankunft, t_free) innerhalb eines Fensters; die Folgezeit h läuft nur im Fenster, reicht sie über das
Fensterende hinaus, läuft der Rest im nächsten Fenster weiter (Kapazität je Zyklus = ge/h)."""

import math
from fractions import Fraction as Fr


def brute_force_delays(arrivals, cycle, ge, h, ws=0):
    """Wartezeit je Fahrzeug; funktioniert mit Fraction oder float (alle Argumente derselben Art)."""
    out = []
    t_free = -1e18
    for x in arrivals:
        t = max(x, t_free)
        n = math.floor((t - ws) / cycle)
        lo = ws + n * cycle
        if t >= lo + ge:
            n += 1
            lo = ws + n * cycle
            t = lo
        w_end = lo + ge
        if t + h <= w_end:
            t_free = t + h
        else:
            t_free = w_end + (cycle - ge) + (h - (w_end - t))
        out.append(t - x)
    return out


def exact(x):
    return Fr(x).limit_denominator(10**9) if not isinstance(x, Fr) else x
