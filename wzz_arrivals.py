"""Zufallsströme für die Simulation: SplitMix64 als Zähler.

Die k-te Zahl der Folge von `SplitMix64(seed)` ist `mix(seed + k·γ)` (k = 1, 2, …). Darum lässt sich die Folge ohne Schleife als Feld ziehen: gleiche Zahlen wie
die Klasse in `wzz_rng.py`, nur schneller (Test: `tests/test_arrivals.py`). Die Normalzahlen (Box-Muller) und die Logarithmen der Exponentialzahlen nutzen `numpy`;
sie können auf anderen Plattformen in der letzten Binärstelle abweichen. Neu gerechnete Messreihen werden deshalb als Band geprüft, nie bitgleich.

Jede Zahlenreihe der Messungen hat ihren eigenen Strom: `stream_seed(*Marken)` mischt die Marken (Zufalls-Seed, Instanz, Rolle, Gruppe …) zu einem Zufalls-Seed.
Gleiche Marken geben denselben Strom, andere Marken einen unabhängigen: so teilen sich alle Verfahren einer Messung dieselben Ankünfte (gemeinsame Zufallszahlen)."""

from __future__ import annotations

import numpy as np

from wzz_rng import MASK, SplitMix64

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def stream_seed(*labels: int) -> int:
    """Ein Zufalls-Seed aus einer Folge von Marken (ganze Zahlen); jede Marke ändert den Strom vollständig."""
    sm = SplitMix64(0x5EED0005)
    for lab in labels:
        sm = SplitMix64(sm.next_u64() ^ (int(lab) & MASK))
    return sm.next_u64()


class Stream:
    """Strom gleichverteilter Zahlen; jeder Aufruf zieht die nächsten n Zahlen der SplitMix64-Folge des Zufalls-Seeds."""

    def __init__(self, seed: int):
        self.seed = np.uint64(int(seed) & MASK)
        self.k = 0

    def uniform(self, n: int) -> np.ndarray:
        """n Zahlen gleichverteilt in [0, 1) mit 53 Bit, wie `SplitMix64.random()`."""
        n = int(n)
        if n <= 0:
            return np.zeros(0)
        with np.errstate(over="ignore"):
            idx = np.arange(self.k + 1, self.k + n + 1, dtype=np.uint64)
            z = self.seed + idx * _GAMMA
            z = (z ^ (z >> _S30)) * _M1
            z = (z ^ (z >> _S27)) * _M2
            z = z ^ (z >> _S31)
        self.k += n
        return (z >> _S11).astype(np.float64) / float(1 << 53)

    def exponential(self, n: int) -> np.ndarray:
        """n Exponentialzahlen mit Mittel 1 (Inversion, 1 − u liegt in (0, 1])."""
        return -np.log(1.0 - self.uniform(n))

    def normal(self, n: int) -> np.ndarray:
        """n Standardnormalzahlen (Box-Muller, je Zahl zwei gleichverteilte)."""
        u = self.uniform(2 * int(n))
        u1 = np.maximum(u[0::2], 1e-12)
        u2 = u[1::2]
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

    def poisson(self, lam: float, n: int) -> np.ndarray:
        """n Poisson-Zahlen mit Mittel lam (Inversion über die Verteilungsfunktion; lam bis etwa 10)."""
        u = self.uniform(n)
        if lam <= 0:
            return np.zeros(len(u), dtype=int)
        kmax = int(lam + 12 * np.sqrt(lam) + 20)
        pmf = np.empty(kmax + 1)
        pmf[0] = np.exp(-lam)
        for k in range(1, kmax + 1):
            pmf[k] = pmf[k - 1] * lam / k
        return np.searchsorted(np.cumsum(pmf), u, side="right").astype(int)


def poisson_arrivals(q: float, horizon: float, stream: Stream, bunch: float = 1.0, gap: float = 2.0) -> np.ndarray:
    """Ankunftszeiten (s, sortiert, höchstens `horizon`) einer Gruppe mit dem mittleren Strom q (Fz/s).

    bunch = 1: Poisson-Ankünfte (Abstände exponentialverteilt). bunch > 1: Pulks, die selbst Poisson-verteilt ankommen (Rate q/bunch), je Pulk
    1 + Poisson(bunch − 1) Fahrzeuge im Abstand `gap` s; der mittlere Strom bleibt q."""
    if q <= 0:
        return np.zeros(0)
    rate = q / max(bunch, 1.0)
    t_end = 0.0
    parts = []
    while t_end <= horizon:
        e = stream.exponential(int(rate * horizon * 0.4) + 64) / rate
        times = t_end + np.cumsum(e)
        parts.append(times)
        t_end = times[-1]
    starts = np.concatenate(parts)
    starts = starts[starts <= horizon]
    if bunch <= 1.0:
        return starts
    size = 1 + stream.poisson(bunch - 1.0, len(starts))
    first = np.cumsum(size) - size
    pos = np.arange(int(size.sum())) - np.repeat(first, size)
    a = np.sort(np.repeat(starts, size) + gap * pos)
    return a[a <= horizon]
