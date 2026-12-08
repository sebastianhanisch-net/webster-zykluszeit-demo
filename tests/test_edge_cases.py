"""Randfälle der Kernroutinen (DEMO-PLAYBOOK §12): leere Ankünfte, Gleichstände, Grenzen der Regler, Grenzen der Formeln, Straße mit zwei Kreuzungen, Straße ohne MAXBAND-Ergebnis."""

import numpy as np
import pytest

import wzz_arrivals as AR
import wzz_arterial as A
import wzz_constants as C
import wzz_evaluation as ev
import wzz_signal as S
import wzz_welle as W


def test_gleichzeitige_ankuenfte_werden_nacheinander_bedient():
    """Fünf Fahrzeuge zur gleichen Zeit im Grün: Bedienbeginn 0, 2, 4, 6, 8 s (Folgezeit h = 2 s), also Wartezeiten 0, 2, 4, 6, 8."""
    d = S.group_delays(np.full(5, 10.0), 60.0, 0.0, 30.0, 2.0)
    assert d == pytest.approx([0, 2, 4, 6, 8])


def test_fahrzeug_genau_am_fensterende_wartet_auf_das_naechste_fenster():
    assert S.group_delays(np.array([30.0]), 60.0, 0.0, 30.0, 2.0) == pytest.approx([30.0])
    assert S.group_delays(np.array([29.999]), 60.0, 0.0, 30.0, 2.0) == pytest.approx([0.0])


def test_fahrzeug_am_fensterbeginn_wartet_nicht():
    assert S.group_delays(np.array([60.0]), 60.0, 0.0, 30.0, 2.0) == pytest.approx([0.0])


def test_zyklus_gleich_c_min_ist_instabil_und_websters_zyklus_stabil():
    inst = S.make_instance(3, phases=2, y_total=0.9)
    assert S.webster_cycle(inst["Y"], inst["L"]) > S.shortest_stable_cycle(inst["Y"], inst["L"])
    ge, _ = S.splits(inst, S.shortest_stable_cycle(inst["Y"], inst["L"]))
    assert ge.sum() == pytest.approx(inst["Y"] * S.shortest_stable_cycle(inst["Y"], inst["L"]))   # Grünanteil gleich Y: Auslastung genau 1


@pytest.mark.parametrize("y", [C.Y_SLIDER_MIN, C.Y_SLIDER_MAX])
@pytest.mark.parametrize("p", C.P_OPTIONS)
@pytest.mark.parametrize("loss", [C.L_SLIDER_MIN, C.L_SLIDER_MAX])
def test_kreuzung_an_den_reglergrenzen_ist_rechenbar(y, p, loss):
    a = ev.analyse_cross(ev.Settings(p=p, y=y, l=loss))
    assert a.c0 > a.c_min > 0 and a.w_web > 0 and (a.ratio is None or np.isfinite(a.ratio))
    assert all(np.isfinite(pt["sim"]) for pt in a.curve if pt["stable"])


def test_verlustzeit_ueber_zehn_sekunden_macht_die_halbe_websterzeit_instabil_darunter_nicht():
    """L = P·l: bei P = 2 und l = 6 (L = 12) ist 0,5·C0 instabil, bei l = 3 (L = 6) stabil."""
    a_hoch = ev.analyse_cross(ev.Settings(p=2, y=0.6, l=6))
    a_tief = ev.analyse_cross(ev.Settings(p=2, y=0.6, l=3))
    assert 0.5 not in a_hoch.factors and 0.5 * a_hoch.c0 < a_hoch.c_min
    assert 0.5 in a_tief.factors and 0.5 * a_tief.c0 > a_tief.c_min


def test_kein_stabiler_raster_zyklus_hat_einen_pfad():
    """P = 3, l = 9 s, Y = 0,95: C_min = 540 s liegt über dem Raster (500 s); die Analyse liefert keinen besten Zyklus, das Verdikt eine Warnung, die Grafik eine Kurve ohne Raster-Marke."""
    import wzz_visualization as V

    a = ev.analyse_cross(ev.Settings(p=3, y=0.95, l=9))
    assert a.c_min > max(C.GRID) and a.c_best is None and a.ratio is None
    kind, text = ev.verdict_cross(a)
    assert kind == "warning" and "Vergleich mit dem Raster ist nicht möglich" in text
    assert V.build_curve(a).layout.title.text


def test_ohne_ankuenfte_gibt_keinen_fehler():
    assert len(AR.poisson_arrivals(0.0, 100.0, AR.Stream(1))) == 0
    assert len(S.group_delays(np.zeros(0), 60.0, 0.0, 30.0, 2.0)) == 0


def test_strasse_mit_zwei_kreuzungen():
    road = A.make_road(7, n=2, cycle=60.0)
    assert road["n"] == 2 and len(road["D"]) == 1
    rec = W.measure_world(road, 1, n_cal=2, n_ev=2, with_detail=False)
    assert rec["res"]["zufall_mittel"]["delay"] > 0 and "maxband_abgestimmt" in rec["res"]


@pytest.mark.parametrize("world", [0, 1, 2])
def test_strasse_an_den_reglergrenzen(world):
    for n, cyc, sigma in ((C.N_ROAD_MIN, C.CYCLE_ROAD_OPTIONS[0], C.SIGMA_MIN), (C.N_ROAD_MAX, C.CYCLE_ROAD_OPTIONS[-1], C.SIGMA_MAX)):
        s = ev.Settings(n=n, cyc=cyc, sigma=sigma, world=world)
        lay = ev.road_layout(s)
        assert set(lay.offsets) >= {"simultan", "Fahrzeit-Regel"}
        for wf, wb in lay.widths.values():
            assert 0.0 <= wf <= lay.road["g"] + 0.1 and 0.0 <= wb <= lay.road["g"] + 0.1


def test_vergleich_ohne_maxband_ergebnis_hat_einen_pfad():
    """Fehlt `maxband_abgestimmt` in der Messzeile (kein Faktor zulässig), liefert das Verdikt eine Warnung statt eines KeyError."""
    rec = {"res": {"zufall_mittel": {"delay": 10.0, "stops": 0.5}}, "maxband_missing": list(C.SPEED_FACTORS)}
    kind, text = ev.verdict_road(rec)
    assert kind == "warning" and "keinem der" in text


def test_gleiche_einstellungen_geben_gleiche_ergebnisse():
    s = ev.Settings(xseed=5)
    assert ev.analyse_cross(s).w_web == ev.analyse_cross(s).w_web
    assert ev.road_layout(s).widths == ev.road_layout(s).widths
