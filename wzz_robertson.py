"""Robertsons Pulk-Dispersion als Rechenbeispiel (kein Messwert): ein Pulk läuft von einer Kreuzung zur nächsten und wird dabei verschmiert.

Form nach Farzaneh (2005), Modeling Traffic Dispersion, Dissertation Virginia Tech, Gleichungen 2.14 und 2.15: q_ab(t) = F·q_auf(t − τ) + (1 − F)·q_ab(t − 1) mit F = 1/(1 + α·β·T), τ = β·T;
T ist die mittlere Fahrzeit in Zeitschritten (hier Schritte von 1 s). Nach der Tabelle dort nennt das TRANSYT-7F-Handbuch β = 0,8 und α = 0,25, 0,35 oder 0,5 (geringe, mittlere, starke Reibung);
die ebenfalls dort berichtete Beziehung β = 1/(1 + α) liefert für α = 0,35 den Wert β = 20/27 ≈ 0,74, also einen anderen als 0,8.
Das Rechenbeispiel zeigt nur die Erhaltung und die Form der Glättung: die Summe der Fahrzeuge bleibt, die Spitze sinkt, der Pulk kommt später an."""

from __future__ import annotations

import numpy as np


def robertson_factor(alpha: float, beta: float, travel_time: float) -> float:
    """Glättungsfaktor F = 1/(1 + α·β·T)."""
    return 1.0 / (1.0 + alpha * beta * travel_time)


def robertson_downstream(upstream: np.ndarray, alpha: float, beta: float, travel_time: float) -> np.ndarray:
    """Strom am Ende der Strecke (1-s-Takt) aus dem Strom am Anfang: q_ab(t) = F·q_auf(t − τ) + (1 − F)·q_ab(t − 1), τ = round(β·T)."""
    f = robertson_factor(alpha, beta, travel_time)
    tau = int(round(beta * travel_time))
    down = np.zeros(len(upstream))
    for t in range(1, len(upstream)):
        down[t] = f * (upstream[t - tau] if t - tau >= 0 else 0.0) + (1 - f) * down[t - 1]
    return down


def peak_after_pulse(alpha: float, beta: float, travel_time: float, pulse_seconds: int = 10) -> float:
    """Spitze des geglätteten Stroms geteilt durch die Höhe eines Rechteckpulks der Länge `pulse_seconds` s: 1 − (1 − F)^pulse_seconds."""
    f = robertson_factor(alpha, beta, travel_time)
    return 1.0 - (1.0 - f) ** pulse_seconds
