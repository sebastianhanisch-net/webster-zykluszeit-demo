"""Die Zufallsströme: gleiche Zahlen wie die SplitMix64-Klasse, richtige Verteilungen, unabhängige Marken."""

import numpy as np
import pytest

import wzz_arrivals as A
from wzz_rng import SplitMix64


def test_strom_gleicht_der_klasse_zahl_fuer_zahl():
    for seed in (0, 1, 21561210, 2 ** 64 - 1):
        sm = SplitMix64(seed)
        erwartet = np.array([sm.random() for _ in range(500)])
        s = A.Stream(seed)
        zusammen = np.concatenate([s.uniform(200), s.uniform(0), s.uniform(300)])
        assert np.array_equal(zusammen, erwartet), seed


def test_normalzahlen_haben_mittel_null_und_streuung_eins():
    z = A.Stream(5).normal(200_000)
    assert abs(z.mean()) < 0.01 and z.std() == pytest.approx(1.0, abs=0.01)


def test_exponentialzahlen_haben_mittel_eins():
    e = A.Stream(6).exponential(200_000)
    assert e.mean() == pytest.approx(1.0, abs=0.01) and e.min() >= 0


@pytest.mark.parametrize("lam", [0.5, 2.0, 7.0])
def test_poisson_hat_mittel_und_varianz_lambda(lam):
    k = A.Stream(7).poisson(lam, 100_000)
    assert k.mean() == pytest.approx(lam, rel=0.02) and k.var() == pytest.approx(lam, rel=0.04)
    assert len(A.Stream(7).poisson(0.0, 5)) == 5 and A.Stream(7).poisson(0.0, 5).sum() == 0


def test_marken_geben_unabhaengige_und_reproduzierbare_stroeme():
    assert A.stream_seed(1, 2, 3) == A.stream_seed(1, 2, 3)
    seeds = {A.stream_seed(1, 2, k) for k in range(500)} | {A.stream_seed(2, 1, 0), A.stream_seed(1, 2), A.stream_seed(1, 2, 0, 0)}
    assert len(seeds) == 503
    a, b = A.Stream(A.stream_seed(1, 2, 3)).uniform(20000), A.Stream(A.stream_seed(1, 2, 4)).uniform(20000)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.03


@pytest.mark.parametrize("bunch", [1.0, 3.0])
def test_ankuenfte_mittlerer_strom_und_ordnung(bunch):
    q, horizon = 0.2, 7200.0
    zaehl = []
    for k in range(40):
        a = A.poisson_arrivals(q, horizon, A.Stream(A.stream_seed(9, k)), bunch=bunch)
        assert np.all(np.diff(a) >= 0) and a.max() <= horizon and a.min() >= 0
        zaehl.append(len(a) / horizon)
    assert np.mean(zaehl) == pytest.approx(q, rel=0.04)


def test_pulkankuenfte_sind_dichter_gepackt_als_poisson():
    """Gleicher mittlerer Strom, aber mehr Fahrzeuge in 10-s-Fenstern mit hoher Zahl: die Streuung der Zählung je 10 s ist größer."""
    q, horizon = 0.2, 7200.0
    def streuung(bunch):
        v = []
        for k in range(30):
            a = A.poisson_arrivals(q, horizon, A.Stream(A.stream_seed(10, k)), bunch=bunch)
            v.append(np.histogram(a, bins=np.arange(0, horizon + 10, 10))[0].var())
        return float(np.mean(v))
    assert streuung(3.0) > 1.5 * streuung(1.0)


def test_kein_strom_ohne_rate():
    assert len(A.poisson_arrivals(0.0, 1000.0, A.Stream(1))) == 0


def test_pulkgroesse_ist_im_mittel_3_im_abstand_2_s():
    """README: Pulks kommen Poisson-verteilt (Rate q/3), je Pulk 1 + Poisson(2) Fahrzeuge im Abstand 2 s. Bei kleinem q überlappen die Pulks fast nie."""
    q, horizon = 0.003, 2000000.0
    a = A.poisson_arrivals(q, horizon, A.Stream(A.stream_seed(12, 1)), bunch=3.0)
    n_pulks = (q / 3.0) * horizon                                  # erwartete Zahl der Pulks
    assert len(a) / n_pulks == pytest.approx(3.0, rel=0.08)        # mittlere Pulkgröße 3
    assert np.sum(np.isclose(np.diff(a), 2.0, atol=1e-9)) / n_pulks == pytest.approx(2.0, rel=0.08)   # je Pulk im Mittel 2 Abstände von genau 2 s
