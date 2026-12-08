"""MAXBAND: das gemischt-ganzzahlige Programm gegen Handrechnungen mit zwei Kreuzungen und gegen die Bandbreite, die unabhängig auf einem Raster von Startzeiten gemessen wird."""

import numpy as np
import pytest

import wzz_arterial as A
import wzz_blocks as B
import wzz_welle as W
from wzz_maxband import maxband


def _summe_von_hand(t, cycle, g):
    """Zwei Kreuzungen, Fahrzeit t: die Fenster der beiden Richtungen liegen um ±t (mod C) gegeneinander verschoben, der Abstand der Verschiebungen ist m = Abstand von 2t zum nächsten Vielfachen von C.
    Hin und zurück zusammen höchstens 2g − m, mindestens aber g (eine Richtung ganz)."""
    m = abs(((2 * t + cycle / 2) % cycle) - cycle / 2)
    return max(g, 2 * g - m)


@pytest.mark.parametrize("t,erwartet", [(30, 60), (15, 30), (60, 60), (45, 30), (90, 60), (7.5, 45), (37.5, 45)])
def test_handbeispiel_f_summe_der_baender_bei_zwei_kreuzungen(t, erwartet):
    """C = 60 s, Grün 30 s, Geschwindigkeit 10 m/s: Summe der Bandbreiten 60/30/60/30/60 s bei Fahrzeit 30/15/60/45/90 s; 45 s bei 7,5 s und 37,5 s."""
    assert _summe_von_hand(t, 60.0, 30.0) == pytest.approx(erwartet)
    r = maxband([10.0 * t], 10.0, 60.0, 30.0)
    assert r is not None and r["proven"] and r["status"] == 0
    assert r["b"] + r["bb"] == pytest.approx(erwartet, abs=1e-4)
    assert 0 <= r["b"] <= 30 + 1e-6 and 0 <= r["bb"] <= 30 + 1e-6
    assert r["phi"][0] == 0.0 and 0.0 <= r["phi"][1] < 60.0


def test_gewichte_verschieben_die_baender_aber_nicht_die_obergrenze():
    r = maxband([300.0], 10.0, 60.0, 30.0, weights=(1.0, 0.0))
    assert r["b"] == pytest.approx(30.0, abs=1e-4)


def _strasse(seed, n=6, cycle=90.0):
    return A.make_road(seed, n=n, cycle=cycle)


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_baender_des_milp_halten_der_unabhaengigen_rastermessung_stand(seed):
    """Mit den Versätzen des MILP erreicht die Rastermessung (alle Kreuzungen im Grünfenster) mindestens die Bandbreite, die das MILP meldet (Raster 1/4000 Zyklus)."""
    road = _strasse(seed)
    r = maxband(road["D"], road["v"], road["C"], road["g"])
    assert r is not None
    fein = road["C"] / 4000.0
    hin = A.band_interval(r["phi"], road["D"], road["v"], road["C"], road["g"], direction=0)[1]
    rueck = A.band_interval(r["phi"], road["D"], road["v"], road["C"], road["g"], direction=1)[1]
    assert hin >= r["b"] - 2 * fein and rueck >= r["bb"] - 2 * fein
    assert r["b"] + r["bb"] > 0


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_kein_zufaelliger_versatz_satz_mit_zwei_baendern_schlaegt_das_beweisbare_optimum(seed):
    """Das Modell verlangt in beiden Richtungen ein Band; zulässige Vergleichspunkte sind also Versatz-Sätze, bei denen beide gemessenen Bänder positiv sind."""
    road = _strasse(seed, n=4, cycle=80.0)
    r = maxband(road["D"], road["v"], road["C"], road["g"])
    assert r["proven"]
    opt = r["b"] + r["bb"]
    fein = road["C"] / 4000.0
    gueltig = 0
    for k in range(600):
        phi = A.random_offsets(road, 31, k)
        hin = A.band_interval(phi, road["D"], road["v"], road["C"], road["g"], 0)[1]
        rueck = A.band_interval(phi, road["D"], road["v"], road["C"], road["g"], 1)[1]
        if hin > 0 and rueck > 0:
            gueltig += 1
            assert hin + rueck <= opt + 4 * fein, k
    assert gueltig >= 5


def _bogen_passt(points, laenge):
    """Passen alle Punkte (mod 1) in einen Bogen der Länge `laenge` des Einheitskreises? Gesucht: eine Lücke von mindestens 1 − laenge zwischen zwei aufeinanderfolgenden Punkten."""
    if laenge >= 1.0:
        return True
    p = np.sort(np.mod(points, 1.0))
    luecken = np.diff(np.concatenate([p, [p[0] + 1.0]]))
    return bool(luecken.max() >= 1.0 - laenge - 1e-9)


def test_modell_ist_genau_dann_zulaessig_wenn_die_punkte_in_einen_bogen_passen():
    """Eine Durchfahrtslinie in beiden Richtungen mit denselben Versätzen gibt (d − 2·t_i) mod 1 ∈ [−g/C, g/C] für alle Kreuzungen i: die Punkte 2·t_i mod 1 müssen in einen Bogen der Länge 2g/C passen.
    Zusammen mit der HiGHS-Meldung „unzulässig“ ist das die Erklärung für die Straßen, bei denen MAXBAND bei einem Geschwindigkeitsfaktor kein Ergebnis hat."""
    zul, unzul = [], []
    for seed in range(2000):     # billige Vorauswahl nach der Bogen-Regel, das MILP läuft nur für wenige Fälle je Art
        road = A.make_road(500 + seed, n=10, cycle=float(60 + 10 * (seed % 7)))
        t = np.concatenate([[0.0], np.cumsum(np.asarray(road["D"]) / road["v"])]) / road["C"]
        (zul if _bogen_passt(2 * t, 2 * road["g"] / road["C"]) else unzul).append(road)
    assert len(zul) >= 8 and len(unzul) >= 5      # beide Fälle kommen in der Probe vor
    for road in zul[:8]:
        assert maxband(road["D"], road["v"], road["C"], road["g"]) is not None
    for road in unzul[:5]:
        assert maxband(road["D"], road["v"], road["C"], road["g"]) is None


def test_fahrzeit_regel_erreicht_hinrichtung_ganz_und_das_milp_nie_weniger_in_der_summe():
    road = _strasse(31)
    phi = A.travel_offsets(road["D"], road["v"], road["C"])
    hin = A.band_interval(phi, road["D"], road["v"], road["C"], road["g"], 0)[1]
    assert hin == pytest.approx(road["g"], abs=0.1)
    rueck = A.band_interval(phi, road["D"], road["v"], road["C"], road["g"], 1)[1]
    r = maxband(road["D"], road["v"], road["C"], road["g"])
    assert r["b"] + r["bb"] >= hin + rueck - 0.1


def test_straße_ohne_loesung_gibt_none_und_die_familie_laesst_den_faktor_aus():
    """Bei dieser Straße (Reihe σ = 0,25, Nummer 16, Faktor 1,0) gibt es bei der festen Zykluszeit keine Versätze mit einer Durchfahrtslinie in beiden Richtungen (die Punkte 2·t_i mod 1
    passen in keinen Bogen der Länge 2g/C), das Modell ist unzulässig. Das Ergebnis ist `None`, die Familie lässt den Faktor aus, und die Messung nennt ihn in `maxband_missing`."""
    road = A.make_road(B.road_seed(5, 16), sigma=0.25)
    t = np.concatenate([[0.0], np.cumsum(np.asarray(road["D"]) / road["v"])]) / road["C"]
    assert not _bogen_passt(2 * t, 2 * road["g"] / road["C"])
    assert maxband(road["D"], road["v"] * 1.0, road["C"], road["g"]) is None
    fam = W.solve_maxband_family(road)
    assert 1.0 not in fam and len(fam) >= 1
    rec = W.measure_world(road, 0, fam, n_cal=2, n_ev=2, with_detail=False)
    assert 1.0 in rec["maxband_missing"] and "maxband" not in rec["res"] and rec["maxband_band"] is None
    assert "maxband_abgestimmt" in rec["res"]   # die abgestimmte Fassung wählt unter den Faktoren mit Lösung
