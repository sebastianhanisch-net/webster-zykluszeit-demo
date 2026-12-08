"""Robertsons Glättung als Rechenbeispiel: Handrechnung in Brüchen, Erhaltung der Fahrzeugsumme, Spitze und Verzögerung."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import wzz_robertson as Rb


def test_handbeispiel_g_faktor_und_spitze():
    """α = 0,35, β = 0,8, T = 30 s: α·β·T = 8,4, F = 1/9,4 = 5/47; Rechteckpuls von 10 s: Spitze 1 − (42/47)^10 ≈ 0,675."""
    a, b, t = Fr(35, 100), Fr(8, 10), 30
    f = 1 / (1 + a * b * t)
    assert a * b * t == Fr(42, 5) and f == Fr(5, 47)
    assert float(1 - (1 - f) ** 10) == pytest.approx(0.675, abs=5e-4)
    assert Rb.robertson_factor(0.35, 0.8, 30) == pytest.approx(float(f))
    assert Rb.peak_after_pulse(0.35, 0.8, 30) == pytest.approx(float(1 - (1 - f) ** 10))


def test_beta_20_27_ist_ein_anderer_wert_als_08():
    """Die Beziehung β = 1/(1 + α) (NPTEL) gibt bei α = 0,35 den Wert 20/27 ≈ 0,741, nicht 0,8; die Spitze fällt dann etwas höher aus."""
    beta = 1 / (1 + Fr(35, 100))
    assert beta == Fr(20, 27)
    p_08 = Rb.peak_after_pulse(0.35, 0.8, 30)
    p_27 = Rb.peak_after_pulse(0.35, float(beta), 30)
    assert p_27 > p_08 and p_27 == pytest.approx(1 - (1 - 1 / (1 + 0.35 * 20 / 27 * 30)) ** 10)


def test_dauerstrom_bleibt_unveraendert_und_die_summe_der_fahrzeuge_bleibt():
    n = 3000
    puls = np.zeros(n)
    puls[100:110] = 1.0
    ab = Rb.robertson_downstream(puls, 0.35, 0.8, 30)
    assert ab.sum() == pytest.approx(puls.sum(), rel=1e-6)           # Erhaltung (der Rest läuft bis zum Ende des Felds aus)
    assert ab.max() < puls.max() and ab.argmax() >= 100 + round(0.8 * 30)    # niedriger, später
    dauer = np.ones(n)
    assert Rb.robertson_downstream(dauer, 0.35, 0.8, 30)[-1] == pytest.approx(1.0, abs=1e-9)


def test_spitze_des_rechenfelds_gleicht_der_geschlossenen_form():
    puls = np.zeros(400)
    puls[50:60] = 1.0
    ab = Rb.robertson_downstream(puls, 0.35, 0.8, 30)
    assert ab.max() == pytest.approx(Rb.peak_after_pulse(0.35, 0.8, 30), abs=1e-9)


def test_kuerzere_strecke_glaettet_weniger():
    assert Rb.peak_after_pulse(0.35, 0.8, 10) > Rb.peak_after_pulse(0.35, 0.8, 60)
