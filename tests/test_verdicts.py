"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zeilen, nicht Zufalls-Seeds. Damit prüft der Test die Grenzen (≤ 1,05 inklusive, Zellen unter 10 Fällen) und jede genannte Zahl direkt."""


import wzz_constants as C
import wzz_evaluation as ev


def _analysis(c0=60.0, c_min=30.0, c_best=50.0, w_web=20.0, w_best=20.0, edge=""):
    ratio = None if c_best is None else w_web / w_best
    return ev.CrossAnalysis({}, 1, {}, c0, c_min, c_best, w_web, w_best, ratio, edge, [], {})


def test_verdikt_kreuzung_nennt_zyklen_wartezeiten_und_abstand():
    kind, text = ev.verdict_cross(_analysis(w_web=21.0, w_best=20.0))
    assert kind == "success"
    assert "Websters Zykluszeit 60 s" in text and "**21,0 s**" in text and "(50 s, gewählt auf 12 Kalibrier-Seeds) 20,0 s" in text and "**+5,0 %**" in text and "(Verhältnis 1,050)" in text


def test_verdikt_kreuzung_schwelle_5_prozent_ist_inklusive():
    assert ev.verdict_cross(_analysis(w_web=21.0, w_best=20.0))[0] == "success"       # genau 1,05
    kind, text = ev.verdict_cross(_analysis(w_web=21.02, w_best=20.0))
    assert kind == "warning" and "mehr als 5 %" in text


def test_verdikt_kreuzung_webster_besser_als_raster_hat_minus_zeichen():
    kind, text = ev.verdict_cross(_analysis(w_web=19.0, w_best=20.0))
    assert kind == "success" and "**−5,0 %**" in text


def test_verdikt_kreuzung_nennt_den_rand_des_rasters():
    assert "oberen Rastergrenze (500 s)" in ev.verdict_cross(_analysis(edge="oben"))[1]
    assert "unteren Rastergrenze (20 s)" in ev.verdict_cross(_analysis(edge="unten"))[1]
    assert "Rastergrenze" not in ev.verdict_cross(_analysis(edge=""))[1]


def test_verdikt_kreuzung_ohne_stabilen_raster_zyklus():
    kind, text = ev.verdict_cross(_analysis(c0=910.0, c_min=540.0, c_best=None, w_best=None))
    assert kind == "warning" and "C_min = 540 s" in text and "Websters Zykluszeit 910 s" in text and "nicht möglich" in text


def test_verdikt_formel_nennt_beide_ankunftsarten():
    chk = {"Poisson": dict(sim=10.0, fw3=1.06, fw09=1.05, fhcm=1.17), "Pulk": dict(sim=20.0, fw3=0.6, fw09=0.6, fhcm=0.67)}
    kind, text = ev.verdict_formula(chk)
    assert kind == "info"
    assert "Poisson-Ankünften: Dreiterm-Form +6,0 %, HCM-Form +17,0 % gegenüber der Simulation (10,0 s)" in text
    assert "Pulk-Ankünften: Dreiterm-Form −40,0 %, HCM-Form −33,0 % gegenüber der Simulation (20,0 s)" in text


def _cell(n=20, within5=18, median=1.02, edge_hi=0, skipped=0, better=5):
    return dict(n=n, within5=within5, median=median, edge_hi=edge_hi, edge_hi_share=edge_hi / n if n else None, skipped=skipped, better=better)


def _ratio_table(cap_cells):
    return {"n": 240, "ratio": {str(cap): cells for cap, cells in cap_cells.items()}}


def test_verdikt_raster_zaehlt_innerhalb_5_prozent_und_nennt_rand_und_ausgelassene():
    cells = {"alle": _cell(n=238, within5=222, median=1.0151, edge_hi=8, skipped=2), "Y < 0,6": _cell(n=113, within5=111, median=1.0132), "Y ≥ 0,9": _cell(n=14, within5=6, median=1.0609)}
    kind, text = ev.verdict_raster(_ratio_table({240: cells}), 240)
    assert kind == "info"
    assert "Raster bis 240 s, 240 erfundene Kreuzungen" in text and "**222 von 238**" in text and "(Median +1,5 %)" in text
    assert "Y < 0,6: 111 von 113 innerhalb 5 %, Median +1,3 %" in text and "Y ≥ 0,9: 6 von 14 innerhalb 5 %, Median +6,1 %" in text
    assert "Bei 8 von 238 Kreuzungen liegt der gewählte Raster-Zyklus an der Obergrenze 240 s." in text
    assert "2 Kreuzungen haben bis 240 s keinen stabilen Raster-Zyklus" in text


def test_verdikt_raster_deutet_keine_zelle_unter_zehn_faellen():
    cells = {"alle": _cell(), "Y < 0,6": _cell(), "Y ≥ 0,9": _cell(n=9, within5=9, median=0.5)}
    text = ev.verdict_raster(_ratio_table({120: cells}), 120)[1]
    assert "Y ≥ 0,9: nur 9 Fälle, keine Aussage" in text and "Median −50" not in text
    cells["Y ≥ 0,9"] = _cell(n=10, within5=9, median=0.5)
    assert "Y ≥ 0,9: 9 von 10 innerhalb 5 %, Median −50,0 %" in ev.verdict_raster(_ratio_table({120: cells}), 120)[1]


def _sign_table(m120, m240, edge240=3, n240=34, n120=27):
    return {"ratio": {"120": {"0,8 ≤ Y < 0,9": _cell(n=n120, median=m120, edge_hi=20, better=19)}, "240": {"0,8 ≤ Y < 0,9": _cell(n=n240, median=m240, edge_hi=edge240)}}}


def test_verdikt_vorzeichen_kippt_zwischen_120_und_240():
    kind, text = ev.verdict_sign(_sign_table(0.935, 1.0226))
    assert kind == "warning"
    assert "Mit Raster bis 120 s liegt Websters Zyklus im Median −6,5 % neben dem Raster (besser bei 19 von 27; der gewählte Raster-Zyklus liegt bei 20 von 27 an der Obergrenze 120 s" in text
    assert "Mit Raster bis 240 s sind es +2,3 % (Rand 3 von 34)" in text and "Das Vorzeichen des Vergleichs hängt an der Rasterobergrenze" in text and "Der Rand bis 240 s ist klein." in text


def test_verdikt_vorzeichen_randanteil_ab_10_prozent_steht_im_text():
    assert "Auch bis 240 s liegt der Rand bei 10 % oder mehr" in ev.verdict_sign(_sign_table(0.9, 1.1, edge240=4, n240=40))[1]
    assert "Der Rand bis 240 s ist klein." in ev.verdict_sign(_sign_table(0.9, 1.1, edge240=3, n240=40))[1]


def test_verdikt_vorzeichen_ohne_kippen_ist_info_und_ohne_hinweis():
    for m120, m240 in ((1.01, 1.02), (0.9, 0.95), (1.1, 0.9)):
        kind, text = ev.verdict_sign(_sign_table(m120, m240))
        assert kind == "info" and "hängt an der Rasterobergrenze" not in text
    kind, text = ev.verdict_sign(_sign_table(0.9, 1.1, n120=9))
    assert kind == "info" and "zu wenige Kreuzungen" in text


def test_verdikt_flachheit_nennt_alle_faktoren():
    def f(median, unstable=0, n=240):
        return {"alle": dict(n=n, median=median, unstable=unstable)}
    t = {"factor": {"0.5": f(9.2, 240), "0.7": f(1.132), "0.85": f(0.987), "1.15": f(1.056), "1.3": f(1.13), "2.0": f(1.549)}}
    kind, text = ev.verdict_factors(t)
    assert kind == "info"
    assert "Median über 240 Kreuzungen" in text and "f = 0,85: 0,987" in text and "f = 1,15: 1,056" in text and "f = 0,7: 1,132" in text and "f = 1,3: 1,130" in text and "f = 2: 1,549" in text
    assert "Bei f = 0,5 ist der Zyklus bei 240 von 240 Kreuzungen instabil" in text


def test_verdikt_formel_eingefroren_nennt_poisson_und_pulk():
    def fm(a, b, n):
        return {"fw3": {"alle": dict(n=n, median=a)}, "fhcm": {"alle": dict(n=n, median=b)}}
    main = {"formula": fm(1.06, 1.17, 240)}
    pulk = {"formula": fm(0.595, 0.66, 80), "ratio": {"500": {"alle": _cell(n=80, within5=22, median=1.0719)}}}
    kind, text = ev.verdict_formula_frozen(main, pulk)
    assert kind == "info"
    assert "Poisson-Ankünfte (240 Kreuzungen): Formel ÷ Simulation bei Websters Zykluszeit im Median 1,060 (Dreiterm-Form), 1,170 (HCM-Form; andere Zähleinheit: sie enthält Brems- und Beschleunigungsverlust, die Simulation nicht)." in text
    assert "(80 Kreuzungen, gleicher mittlerer Strom): Dreiterm-Form 0,595, also 40 % zu klein" in text
    assert "im Median +7,2 % über dem Raster, bei 22 von 80 höchstens 5 % darüber" in text


def _paired(mean, se, a_better, n=60):
    return dict(n=n, mean=mean, se=se, a_better=a_better, b_better=n - a_better)


def _road_table(world="1", fz_zs=(-0.16, 0.23, 37)):
    rel = {"maxband_abgestimmt": dict(median=0.71), "fahrzeit_abgestimmt": dict(median=0.746), "zufallssuche": dict(median=0.796)}
    paired = {"fahrzeit_vs_maxband": _paired(1.14, 0.22, 14), "maxband_vs_suche": _paired(-1.30, 0.13, 55), "fahrzeit_vs_suche": _paired(*fz_zs),
              "abstimmung_gewinn": _paired(1.78, 0.19, 0), "fahrzeit_vs_maxband_mittel": _paired(-0.64, 0.22, 41)}
    return {world: dict(n=60, relative=rel, paired=paired)}


def test_verdikt_welle_nennt_senkung_gepaarte_differenzen_und_zaehlungen():
    kind, text = ev.verdict_welle_frozen(_road_table(), "1")
    assert kind == "info"
    assert "60 erfundene Straßen, Welt W1" in text and "um 29,0 %" in text and "um 25,4 %" in text and "um 20,4 %" in text
    assert "Fahrzeit-Regel minus MAXBAND 1,14 ± 0,22 s (MAXBAND besser bei 46 von 60)" in text and "MAXBAND minus Zufallssuche −1,30 ± 0,13 s (MAXBAND besser bei 55 von 60)" in text
    assert "Zufallssuche mit 40 Versatz-Sätzen: −0,16 ± 0,23 s (Fahrzeit-Regel besser bei 37 von 60): im Mittel nicht zu unterscheiden." in text


def test_verdikt_welle_unterschied_ab_zwei_standardfehlern_wird_nicht_gleich_genannt():
    assert "nicht zu unterscheiden" in ev.verdict_welle_frozen(_road_table(fz_zs=(0.39, 0.2, 30)), "1")[1]            # 1,95 Standardfehler
    assert "nicht zu unterscheiden" not in ev.verdict_welle_frozen(_road_table(fz_zs=(0.41, 0.2, 30)), "1")[1]        # 2,05 Standardfehler


def test_verdikt_abstimmung_nennt_gewinn_und_gegenprobe():
    kind, text = ev.verdict_tuning(_road_table(), "1")
    assert kind == "info"
    assert "senkt MAXBAND im Mittel um 1,78 ± 0,19 s je Durchfahrt (Abstimmung besser bei 60 von 60)" in text
    assert "Fahrzeit-Regel minus MAXBAND −0,64 ± 0,22 s (Fahrzeit-Regel besser bei 41 von 60)" in text


def test_verdikt_gewinn_rueckgang_zwischen_kreuzung_1_und_5():
    series = {"σ = 0,25": [dict(k=1, relative=0.8), dict(k=4, relative=0.56), dict(k=5, relative=0.6)], "σ = 0,40": [dict(k=1, relative=0.5), dict(k=4, relative=0.4), dict(k=5, relative=0.5)]}
    kind, text = ev.verdict_gain(series)
    assert kind == "info"
    assert "σ = 0,25: relativer Gewinn 0,800 an Kreuzung 1, 0,600 an Kreuzung 5 (Rückgang 25 %)" in text and "σ = 0,40: relativer Gewinn 0,500 an Kreuzung 1, 0,500 an Kreuzung 5 (Rückgang 0 %)" in text
    assert "nicht monoton: der Rückgang bis Kreuzung 4 beträgt 30 %, 20 % (in derselben Reihenfolge)" in text


def test_verdikt_zusatzreihe_hoch():
    t = {"n": 80, "ratio": {"500": {"Y ≥ 0,9": _cell(n=39, within5=15, median=1.0676)}}, "webster_cycle": {"over300": 24}}
    kind, text = ev.verdict_hoch(t)
    assert kind == "info" and "bei Y ≥ 0,9 liegt Websters Zyklus bei 15 von 39".lower() in text.lower() and "Median +6,8 %" in text and "bei 24 von 80 Kreuzungen ist Websters Zykluszeit länger als 300 s" in text
    t["ratio"]["500"]["Y ≥ 0,9"] = _cell(n=9)
    assert "keine Aussage" in ev.verdict_hoch(t)[1]


def test_verdikt_strasse_am_besten_oder_nicht():
    def rec(mb, tt, rs):
        return {"res": {"zufall_mittel": dict(delay=10.0), "maxband_abgestimmt": dict(delay=mb), "fahrzeit_abgestimmt": dict(delay=tt), "zufallssuche": dict(delay=rs)}}
    kind, text = ev.verdict_road(rec(6.0, 7.0, 8.0))
    assert kind == "success" and "MAXBAND abgestimmt 6,0 s (−40,0 %)" in text and "Fahrzeit-Regel abgestimmt 7,0 s (−30,0 %)" in text and "Zufallssuche mit 40 Versatz-Sätzen 8,0 s (−20,0 %)" in text
    assert ev.verdict_road(rec(7.0, 7.0, 8.0))[0] == "info"      # Gleichstand zählt nicht als am besten
    assert ev.verdict_road(rec(7.0, 8.0, 6.0))[0] == "info"
    assert "keinem der 7" in ev.verdict_road({"res": {"zufall_mittel": dict(delay=10.0)}})[1] and len(C.SPEED_FACTORS) == 7


def test_verdikt_vorzeichen_nennt_die_ausgelassenen_kreuzungen_des_kleinen_rasters():
    """README: bei 7 der 34 Kreuzungen hat das Raster bis 120 s keinen stabilen Zyklus; die Nenner 27 und 34 gehören also zu verschiedenen Kreuzungsmengen."""
    t = _sign_table(0.935, 1.0226)
    t["ratio"]["120"]["0,8 ≤ Y < 0,9"]["skipped"] = 7
    text = ev.verdict_sign(t)[1]
    assert "bei 7 der 34 Kreuzungen keinen stabilen Zyklus" in text and "daher 27 gegen 34" in text and "nicht für dieselben Kreuzungen" in text
    assert "keinen stabilen Zyklus" not in ev.verdict_sign(_sign_table(0.935, 1.0226))[1]       # ohne ausgelassene Kreuzungen kein Zusatz
