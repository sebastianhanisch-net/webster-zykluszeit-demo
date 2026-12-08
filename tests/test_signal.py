"""Die Einheiten der Kreuzung gegen Handrechnungen (Brüche) und gegen Brute Force (`oracle_signal`): Websters Regeln, Grünuhr, Wartezeit, Formeln, Generator."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import wzz_constants as C
import wzz_signal as S
from oracle_signal import brute_force_delays


# ---------------------------------------------------------------- A: Websters Zykluszeit von Hand
def test_websters_zykluszeit_handbeispiel_a():
    """s = 1/2 Fz/s, q1 = 0,15 und q2 = 0,10, L = 12 s: Y = 1/2, C0 = 46 s, Grün 102/5 und 68/5 s, Auslastung 23/34, C_min = 24 s, C0/C_min = 23/12."""
    s, q1, q2, loss = Fr(1, 2), Fr(15, 100), Fr(10, 100), Fr(12)
    y1, y2 = q1 / s, q2 / s
    y = y1 + y2
    assert y == Fr(1, 2) and s * 3600 == 1800
    c0 = (Fr(3, 2) * loss + 5) / (1 - y)
    assert c0 == 46
    g1, g2 = (c0 - loss) * y1 / y, (c0 - loss) * y2 / y
    assert (g1, g2) == (Fr(102, 5), Fr(68, 5)) and g1 + g2 + loss == c0
    assert q1 / (s * g1 / c0) == q2 / (s * g2 / c0) == Fr(23, 34) == c0 * y / (c0 - loss)
    assert loss / (1 - y) == 24 and c0 / (loss / (1 - y)) == Fr(23, 12) == Fr(3, 2) + 5 / loss
    # dieselbe Rechnung im Kern
    assert S.webster_cycle(0.5, 12.0) == pytest.approx(46.0)
    assert S.shortest_stable_cycle(0.5, 12.0) == pytest.approx(24.0)


@pytest.mark.parametrize("loss", [8, 10, 12, 18])
@pytest.mark.parametrize("y", [0.3, 0.5, 0.9])
def test_halbe_zykluszeit_ist_genau_ab_verlustzeit_ueber_10_s_instabil(loss, y):
    """0,5·C0 liegt unter C_min = L/(1 − Y) genau dann, wenn L > 10 s (unabhängig von Y; L = 10 s ist Gleichheit)."""
    assert (S.webster_cycle(y, loss) / 2 < S.shortest_stable_cycle(y, loss)) == (loss > 10)


def test_websters_formel_nur_fuer_y_unter_eins():
    for y in (1.0, 1.2, -0.1):
        with pytest.raises(ValueError):
            S.webster_cycle(y, 12.0)


def _inst_zwei_phasen(loss=6.0):
    """Das Beispiel A als Kreuzung: zwei Phasen, je eine Gruppe, s = 0,5, q = 0,15 und 0,10."""
    groups = [dict(ph=0, s=0.5, q=0.15, n=1, rl=0, rr=0), dict(ph=1, s=0.5, q=0.10, n=1, rl=0, rr=0)]
    return dict(P=2, Y=0.5, y_ph=[0.3, 0.2], groups=groups, l=loss, L=2 * loss)


def test_gruenzeiten_nach_websters_regel():
    inst = _inst_zwei_phasen()
    ge, ws = S.splits(inst, 46.0)
    assert ge == pytest.approx([20.4, 13.6]) and ws == pytest.approx([0.0, 26.4])
    assert ge.sum() + inst["L"] == pytest.approx(46.0)


# ---------------------------------------------------------------- B: gleichmäßige Ankünfte von Hand (D/D/1)
def test_dd1_handbeispiel_b_mit_brueche_und_kern():
    """C = 60, wirksames Grün [0, 30), h = 2, ein Fahrzeug alle 5 s (12 je Zyklus): Wartezeiten im 21. Zyklus 12, 9, 6, 3, 0, 0, 30, 27, …, 15; Summe 165, Mittel 165/12 = 13,75 s."""
    cyc, ge, h = Fr(60), Fr(30), Fr(2)
    arr = [Fr(5 * k) for k in range(12 * 40)]
    d = brute_force_delays(arr, cyc, ge, h)
    zyklus = d[12 * 20: 12 * 21]
    assert zyklus == [12, 9, 6, 3, 0, 0, 30, 27, 24, 21, 18, 15]
    assert sum(zyklus) == 165 and Fr(sum(zyklus), 12) == Fr(55, 4)
    a = np.arange(12 * 40) * 5.0
    kern = S.group_delays(a, 60.0, 0.0, 30.0, 2.0)
    assert kern[12 * 20: 12 * 21] == pytest.approx([float(x) for x in zyklus])


def test_dd1_ueber_alle_ankunftsphasen_liegt_die_simulation_hoechstens_h_halbe_neben_der_fluidformel():
    """Fluidformel d1 = C(1 − λ)²/(2(1 − λx)) = 12,5 s; Mittel über 20 Ankunftsphasen 193/16 = 12,0625 s (Handrechnung in Brüchen); |Unterschied| ≤ h/2 = 1 s."""
    cyc, ge, h = Fr(60), Fr(30), Fr(2)
    mittel = []
    for ph in range(20):
        arr = [Fr(5 * k) + Fr(ph, 4) for k in range(12 * 40)]
        dd = brute_force_delays(arr, cyc, ge, h)
        mittel.append(Fr(sum(dd[12 * 20: 12 * 21]), 12))
    mph = sum(mittel) / 20
    assert mph == Fr(193, 16)
    d1 = S.d_uniform(60.0, 30.0, 0.8)
    assert d1 == pytest.approx(12.5) and abs(float(mph) - d1) <= 1.0
    kern = []
    for ph in range(20):
        a = np.arange(12 * 40) * 5.0 + ph / 4
        kern.append(S.group_delays(a, 60.0, 0.0, 30.0, 2.0)[12 * 20: 12 * 21].mean())
    assert float(np.mean(kern)) == pytest.approx(float(mph))


# ---------------------------------------------------------------- C: der zufällige Term ist die M/D/1-Wartezeit
@pytest.mark.parametrize("q,s", [(Fr(1, 10), Fr(1, 2)), (Fr(2, 5), Fr(1, 2)), (Fr(9, 20), Fr(1, 2)), (Fr(3, 10), Fr(2))])
def test_zufaelliger_term_ist_die_md1_wartezeit(q, s):
    """Pollaczek-Khinchine bei fester Bedienzeit 1/s: Wq = ρ/(2(1 − ρ)) · (1/s) = d2 = x²/(2q(1 − x))."""
    x = q / s
    assert x ** 2 / (2 * q * (1 - x)) == x / (2 * (1 - x)) * (1 / s)
    assert S.d_random_md1(float(q), float(x)) == pytest.approx(float(x / (2 * (1 - x)) * (1 / s)))


def test_md1_bei_80_prozent_auslastung_sind_4_s():
    assert S.d_random_md1(0.4, 0.8) == pytest.approx(4.0)


def test_formeln_geben_nan_bei_ueberlast():
    assert math.isnan(S.d_random_md1(0.4, 1.0)) and math.isnan(S.d_webster3(40.0, 10.0, 0.4, 0.5))


# ---------------------------------------------------------------- D: die Rechnung mit der Dreiterm-Form (nicht die Form selbst) und das Optimum
def test_formeloptimum_handbeispiel_d():
    """Beispiel A, Dreiterm-Form (Lesestufe S): Optimum bei 44 s (Raster 1 s), C0 = 46 s kostet 0,13 % mehr; 0,7·C0 (32 s) +23,2 %, 1,3·C0 (60 s) +7,3 %, 2·C0 (92 s) +34,8 %.
    Das prüft die Rechnung, nicht die Formel (die steht in den Lehrbüchern; am Original zu prüfen)."""
    inst = _inst_zwei_phasen()
    cs = np.arange(25.0, 200.0, 1.0)
    dv = np.array([S.formula_mean(inst, float(c), S.d_webster3) for c in cs])
    best = cs[int(np.nanargmin(dv))]
    assert best == 44.0
    rel = {f: dv[int(round(f * 46)) - 25] / dv[int(best) - 25] for f in (0.7, 1.0, 1.3, 2.0)}
    assert rel[1.0] == pytest.approx(1.0013, abs=3e-4)
    assert rel[0.7] == pytest.approx(1.232, abs=3e-3) and rel[1.3] == pytest.approx(1.073, abs=3e-3) and rel[2.0] == pytest.approx(1.348, abs=3e-3)
    assert rel[0.7] > rel[1.3]
    assert math.isnan(S.formula_mean(inst, 23.0, S.d_webster3))      # unter C_min = 24 s ist x > 1
    assert S.formula_optimum(inst) == 44.0


# ---------------------------------------------------------------- E: Brute Force gegen vektorisiert
def test_vektorisierte_wartezeit_gleicht_brute_force_in_brueche_und_gleitkomma():
    rng = np.random.default_rng(11)
    for rep in range(40):
        cyc = float(rng.integers(40, 120))
        ge = float(rng.integers(10, int(cyc) - 5))
        h = float(rng.choice([1.5, 2.0, 2.5]))
        a = np.sort(rng.uniform(0, 4000, size=int(0.6 * ge / cyc / h * 4000)))
        v = S.group_delays(a, cyc, 0.0, ge, h)
        bf = brute_force_delays([Fr(float(t)) for t in a[:150]], Fr(cyc), Fr(ge), Fr(h))
        assert v[:150] == pytest.approx([float(x) for x in bf], abs=1e-9), f"Fall {rep}"
        assert v == pytest.approx(brute_force_delays(list(a), cyc, ge, h), abs=1e-6), f"Fall {rep} (Gleitkomma, alle Fahrzeuge)"


def test_fenster_mit_versatz_gleicht_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(20):
        cyc, ge, ws, h = 90.0, float(rng.integers(20, 60)), float(rng.uniform(0, 90)), 2.0
        a = np.sort(rng.uniform(0, 3000, size=int(0.5 * ge / cyc / h * 3000)))
        assert S.group_delays(a, cyc, ws, ge, h) == pytest.approx(brute_force_delays(list(a), cyc, ge, h, ws=ws), abs=1e-6)


def test_wartezeit_ohne_fahrzeuge_und_mit_einem_fahrzeug():
    assert len(S.group_delays(np.zeros(0), 60.0, 0.0, 30.0, 2.0)) == 0
    assert S.group_delays(np.array([10.0]), 60.0, 0.0, 30.0, 2.0) == pytest.approx([0.0])    # im Grün: keine Wartezeit
    assert S.group_delays(np.array([40.0]), 60.0, 0.0, 30.0, 2.0) == pytest.approx([20.0])   # bei Rot um 40 s: Bedienbeginn bei 60 s


# ---------------------------------------------------------------- Mittel einer Kreuzung gegen die Definition
def test_mittlere_wartezeit_der_kreuzung_gegen_neu_bestimmte_definition():
    """Orakel gegen die Definition: Wartezeit = Bedienbeginn − Ankunft, gezählt nur Ankünfte in [900; 7200] s; hier aus den Ankünften mit Brute Force neu bestimmt."""
    inst = S.make_instance(1234, phases=3, y_total=0.7)
    arrivals = S.instance_arrivals(inst, 99, 2, 0)
    cyc = 80.0
    ge, ws = S.splits(inst, cyc)
    tot, cnt = 0.0, 0
    for g, a in zip(inst["groups"], arrivals):
        d = brute_force_delays(list(a), cyc, float(ge[g["ph"]]), 1.0 / g["s"], ws=float(ws[g["ph"]]))
        for x, w in zip(a, d):
            if 900.0 <= x <= 7200.0:
                tot += w
                cnt += 1
    assert S.intersection_mean_delay(arrivals, inst, cyc, ge, ws) == pytest.approx(tot / cnt, abs=1e-6)


# ---------------------------------------------------------------- Generator
@pytest.mark.parametrize("seed", range(40))
def test_generator_y_ist_summe_der_kritischen_flussverhaeltnisse(seed):
    inst = S.make_instance(seed)
    assert inst["P"] in (2, 3) and inst["L"] == inst["P"] * inst["l"]
    crit = [max(g["q"] / g["s"] for g in inst["groups"] if g["ph"] == p) for p in range(inst["P"])]
    assert crit == pytest.approx(inst["y_ph"]) and sum(crit) == pytest.approx(inst["Y"])
    assert C.Y_MIN <= inst["Y"] <= C.Y_MAX
    assert S.webster_cycle(inst["Y"], inst["L"]) > S.shortest_stable_cycle(inst["Y"], inst["L"])
    for g in inst["groups"]:
        assert 0 < g["q"] < g["s"] and (g["s"] == 0.45 if inst["P"] == 3 and g["ph"] == 2 else 0.2 < g["s"] <= 1.0)


def test_generator_ueberschreibt_phasenzahl_und_y_und_verlustzeit():
    inst = S.make_instance(5, phases=3, y_total=0.8, loss=9.0)
    assert (inst["P"], inst["Y"], inst["L"]) == (3, 0.8, 27.0)
    assert S.make_instance(5, phases=2, y_total=0.8)["P"] == 2


def test_gleiche_marken_gleiche_ankuenfte_andere_marken_andere():
    inst = S.make_instance(7, phases=2, y_total=0.5)
    a1, a2 = S.instance_arrivals(inst, 5, 1, 3), S.instance_arrivals(inst, 5, 1, 3)
    b = S.instance_arrivals(inst, 5, 2, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a1, a2)) and not np.array_equal(a1[0], b[0])


def test_ankuenfte_haben_den_vorgegebenen_mittleren_strom():
    inst = S.make_instance(7, phases=2, y_total=0.5)
    for bunch in (1.0, 3.0):
        counts = np.array([[len(a) / C.T_HORIZ for a in S.instance_arrivals(inst, 5, 1, k, bunch=bunch)] for k in range(30)])
        assert counts.mean(axis=0) == pytest.approx([g["q"] for g in inst["groups"]], rel=0.06)


def test_saettigungsfluss_gruppen_und_fenster_wie_in_der_readme():
    """README „Kreuzung“: s = 0,5·n·(1 − 0,5·r_L − 0,15·r_R) (n = 1 oder 2, r_L in [0; 0,25], r_R in [0; 0,15]), dritte Phase s = 0,45; 1 oder 2 Gruppen je Phase,
    eine kritisch (q = y_p·s), die andere mit 35 bis 100 % davon; Fenster von Phase 1 ab t = 0, danach im Abstand der Verlustzeit."""
    n_gruppen, n_zwei, n_nicht_links = [], 0, 0
    for seed in range(300):
        inst = S.make_instance(seed)
        for p in range(inst["P"]):
            gs = [g for g in inst["groups"] if g["ph"] == p]
            n_gruppen.append(len(gs))
            assert 1 <= len(gs) <= 2
            shares = sorted(g["q"] / g["s"] / inst["y_ph"][p] for g in gs)
            assert shares[-1] == pytest.approx(1.0) and shares[0] >= 0.35 - 1e-9
            for g in gs:
                if inst["P"] == 3 and p == 2:
                    assert (g["s"], g["n"]) == (0.45, 1)
                    continue
                assert g["n"] in (1, 2) and 0.0 <= g["rl"] <= 0.25 and 0.0 <= g["rr"] <= 0.15
                assert g["s"] == pytest.approx(0.5 * g["n"] * (1 - 0.5 * g["rl"] - 0.15 * g["rr"]))
                n_nicht_links += 1
                n_zwei += g["n"] == 2
        ge, ws = S.splits(inst, 100.0)
        assert ws[0] == 0.0 and ge.sum() + inst["L"] == pytest.approx(100.0)
        assert np.diff(ws) == pytest.approx(ge[:-1] + inst["l"])
    assert 0.4 < np.mean(np.array(n_gruppen) == 2) < 0.6          # je Phase 1 oder 2 Gruppen, je etwa 50 %
    assert 0.3 < n_zwei / n_nicht_links < 0.5                      # n = 2 mit Wahrscheinlichkeit 0,4
