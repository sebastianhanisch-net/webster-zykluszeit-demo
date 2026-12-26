"""Zykluszeit an der Ampel: Websters Formel gegen das abgestimmte Raster - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 5 der Reihe „Verkehrsfluss“. Zwei Reiter: eine Kreuzung (Websters Zykluszeit gegen ein abgestimmtes Raster, Formel gegen Simulation) und eine Straße mit mehreren
Kreuzungen (Grüne Welle: Versatz-Regeln gegen MAXBAND). Alle Daten sind erfunden; die Messreihen stehen eingefroren in data/ (Erzeuger: tools/wzz_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import time

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import wzz_constants as C
import wzz_evaluation as ev
import wzz_robertson as RB
import wzz_tables as TB
import wzz_visualization as V
import wzz_welle as W
from wzz_layout import dunkles_design, kopf_css
from wzz_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_cross_seed,
    randomize_road_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Zykluszeit an der Ampel – Sebastian Hanisch", layout="wide")

fmt, pct = ev.fmt, ev.pct


@st.cache_data(show_spinner=False)
def _tables():
    return TB.load_tables()


@st.cache_data(show_spinner=False)
def _cross(settings):
    return ev.analyse_cross(settings)


@st.cache_data(show_spinner=False)
def _formula(settings):
    return ev.formula_check(settings)


@st.cache_data(show_spinner=False)
def _layout(settings):
    return ev.road_layout(settings)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in wzz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚦 Zykluszeit an der Ampel: Websters Formel gegen das abgestimmte Raster")
st.markdown(
    """
Wie lange soll eine Ampel für einen vollen Umlauf brauchen? **Websters Zykluszeit** (nach dem Verkehrsingenieur F. V. Webster, 1958; nicht zu verwechseln mit dem Webster-Verfahren der Sitzverteilung) gibt dafür eine Formel. Diese Demo misst auf **erfundenen Kreuzungen**, wie weit die **mittlere Wartezeit**
bei dieser Zykluszeit vom besten **abgestimmten Raster** abweicht, wie gut die Lehrbuch-Formel die Simulation trifft und, im zweiten Reiter, wie viel eine **Grüne Welle** an einer Straße mit mehreren Kreuzungen bringt:
bei **gleicher Abstimmung** der Versätze (Fahrzeit-Regel gegen das Optimierungsmodell **MAXBAND**).

Weiter unten: die Experimente mit eingefrorenen Messreihen, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Eine Fassung ohne Formeln öffnet **💬 In einfachen Worten**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ampel-zykluszeit-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine Ampel gibt reihum jeder Richtung grün. Die **Zykluszeit** ist die Dauer eines vollen Durchlaufs. Ist sie zu kurz, geht bei jedem Wechsel zu viel Grünzeit verloren, und die Schlange kann ohne Ende wachsen. Ist sie zu lang, warten die Fahrzeuge im Mittel länger. **Websters Formel** (ein Verkehrsingenieur, 1958; mit dem Webster-Verfahren der Sitzverteilung hat sie nichts zu tun) berechnet aus der Verlustzeit und der Auslastung eine Zykluszeit. Die Demo spielt dieselbe erfundene Kreuzung mit vielen festen Zykluszeiten durch und vergleicht die mittlere Wartezeit bei der Formel mit der beim besten Wert. Der zweite Reiter zeigt, was eine **Grüne Welle** an einer Straße mit mehreren Kreuzungen bringt: Versätze nach der Fahrzeit gegen das Optimierungsmodell MAXBAND, bei gleicher Abstimmung. Alle Zahlen sind Modellbefunde auf erfundenen Kreuzungen und Straßen, keine Aussagen über echte.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/ampel-zykluszeit-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Websters Zykluszeit", expanded=True):
    st.markdown(
        f"""
1. **Phasen und Verlustzeit.** Die Kreuzung hat P = 2 oder 3 Phasen. Bei jedem Phasenwechsel gehen l Sekunden verloren (Annahme der Demo: l = {C.DEFAULT_L} s); zusammen L = P·l je Zyklus.
2. **Websters Zykluszeit.** Mit Y, der Summe der kritischen Flussverhältnisse (Strom ÷ Sättigungsfluss), ist C0 = (1,5·L + 5) / (1 − Y). Die Grünzeiten sind proportional zu den kritischen Flussverhältnissen.
   Die Formel gilt nur für Y < 1. Der kürzeste stabile Zyklus ist C_min = L / (1 − Y); darunter wächst die Schlange ohne Ende.
3. **Das Raster als Gegner.** Dieselbe Kreuzung wird mit {len(C.GRID)} festen Zykluszeiten ({C.GRID[0]} bis {C.GRID[-1]} s) simuliert. Der beste Zyklus wird auf {C.N_CAL} Kalibrier-Zufalls-Seeds gewählt und auf
   {C.N_EV} anderen Zufalls-Seeds gemessen, damit die Wahl nicht von denselben Zufallszahlen profitiert.
4. **Gemessen wird die Wartezeit** je Fahrzeug: Bedienbeginn minus Ankunft, ohne Brems- und Beschleunigungsverlust (das ist nicht die „control delay“ des HCM).
5. **Grüne Welle (zweiter Reiter).** An einer Straße mit mehreren Kreuzungen und gemeinsamer Zykluszeit entscheidet der Versatz je Kreuzung, ob ein Pulk grün durchfährt. Verglichen werden einfache Regeln,
   die Fahrzeit-Regel (Versatz gleich Fahrzeit) und MAXBAND (maximale Bandbreite als gemischt-ganzzahliges Programm), jeweils mit gleicher Abstimmung der Geschwindigkeit.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🚦 Eine Kreuzung")
    st.caption("Diese Regler gelten für den Reiter „Eine Kreuzung“.")
    p = st.radio("Phasen P", C.P_OPTIONS, key="p_radio", horizontal=True, help="Zwei oder drei Phasen; bei drei Phasen ist die dritte eine Linksabbiegerphase.")
    y = st.slider("Auslastung Y (Summe der kritischen Flussverhältnisse)", *bounds("y_slider"), step=C.Y_SLIDER_STEP, key="y_slider", format="%.2f",
                  help="Websters Formel gilt nur für Y < 1; Y = 0,95 ist der höchste Wert.")
    l_s = st.slider("Verlustzeit l je Phasenwechsel (s)", *bounds("l_slider"), key="l_slider", help="Bei L = P·l über 10 s ist die halbe Websters Zykluszeit nie stabil.")
    arr = st.radio("Ankünfte", [0, 1], key="arr_radio", format_func=lambda i: C.ARRIVALS[i], horizontal=True,
                   help="Poisson: unabhängige Ankünfte. Pulk: Gruppen von im Mittel 3 Fahrzeugen im Abstand 2 s, gleicher mittlerer Strom.")
    xseed = st.number_input("Zufalls-Seed der Kreuzung", *bounds("xseed_input"), key="xseed_input", step=1)
    st.button("🎲 Neue Kreuzung generieren", width="stretch", on_click=randomize_cross_seed)
    st.header("🌊 Grüne Welle")
    st.caption("Diese Regler gelten für den Reiter „Grüne Welle“.")
    n = st.slider("Kreuzungen an der Straße", *bounds("n_slider"), key="n_slider")
    cyc = st.select_slider("Zykluszeit der Straße (s)", options=C.CYCLE_ROAD_OPTIONS, key="cyc_select")
    sigma = st.slider("Streuung σ der Wunschgeschwindigkeit", *bounds("sigma_slider"), step=C.SIGMA_STEP, key="sigma_slider", format="%.2f",
                      help="Relative Streuung der Wunschgeschwindigkeit der Fahrzeuge (Standardabweichung geteilt durch Mittel).")
    world = st.radio("Welt der Straße", list(range(len(C.WORLDS))), key="world_radio", format_func=lambda i: C.WORLDS[i],
                     help="W0: nur Hauptstraße. W1: Abbieger und Nebenstraßen (im Gleichgewicht). W2: wie W1 mit Streckenrauschen.")
    rseed = st.number_input("Zufalls-Seed der Straße", *bounds("rseed_input"), key="rseed_input", step=1)
    st.button("🎲 Neue Straße generieren", width="stretch", on_click=randomize_road_seed)

sync_query_params({"p_radio": int(p), "y_slider": float(y), "l_slider": int(l_s), "arr_radio": int(arr), "xseed_input": int(xseed),
                   "n_slider": int(n), "cyc_select": int(cyc), "sigma_slider": float(sigma), "world_radio": int(world), "rseed_input": int(rseed)})

settings = ev.Settings(int(p), round(float(y), 2), int(l_s), int(arr), int(xseed), int(n), int(cyc), round(float(sigma), 2), int(world), int(rseed))
tabs = st.tabs(["🚦 Eine Kreuzung", "🌊 Grüne Welle"])
T = _tables()

# ================================================================================================================================================
# Reiter 1: eine Kreuzung
# ================================================================================================================================================
with tabs[0]:
    a = _cross(settings)
    st.markdown("## 🎯 Ergebnis")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Websters Zykluszeit C0", f"{fmt(a.c0, 0)} s", delta=f"C_min = {fmt(a.c_min, 0)} s", delta_color="off")
    if a.c_best is None:
        m2.metric("Bester Raster-Zyklus", "–", delta="kein stabiler Zyklus bis 500 s", delta_color="off")
        m3.metric("Wartezeit bei C0", f"{fmt(a.w_web)} s", delta="ohne Referenz", delta_color="off")
        m4.metric("Wartezeit beim besten Raster", "–", delta="Referenz fehlt", delta_color="off")
    else:
        m2.metric("Bester Raster-Zyklus", f"{fmt(a.c_best, 0)} s", delta=f"gewählt auf {C.N_CAL} Kalibrier-Seeds", delta_color="off")
        m3.metric("Wartezeit bei C0", f"{fmt(a.w_web)} s", delta=f"{fmt(a.w_web - a.w_best, 2)} s gegen das beste Raster", delta_color="inverse")
        m4.metric("Wartezeit beim besten Raster", f"{fmt(a.w_best)} s", delta="Referenz", delta_color="off")
    st.plotly_chart(V.build_curve(a), width="stretch", key="curve_chart")
    st.caption(f"Erfundene Kreuzung mit {a.rec['P']} Phasen, Y = {fmt(a.rec['Y'], 2)}, {a.rec['groups']} Fahrstreifengruppen, L = {fmt(a.rec['L'], 0)} s. Die Kurve zeigt die Simulation auf {C.N_EV} Mess-Seeds; "
               "links von C_min wächst die Schlange mit dem Horizont, dort steht keine Kurve. Gestrichelt: die Formeln der Lehrbücher bei Poisson-Ankünften (Dreiterm-Form nach Websters Näherung, HCM-Form), gepunktet: gleichmäßige Ankünfte.")

    st.markdown("## ❓ Kernfrage: Wie weit liegt Websters Zykluszeit vom abgestimmten Raster?")
    kind, text = ev.verdict_cross(a)
    getattr(st, kind)(text)

    st.markdown("---")
    st.subheader("🔬 Experiment: Websters Zykluszeit gegen das Raster auf vielen Kreuzungen")
    tm = T["main"]
    _hi120 = tm["ratio"]["120"]["Y ≥ 0,9"]
    st.caption(f"Eingefrorene Messreihe: {tm['n']} erfundene Kreuzungen, Y = 0,30 bis 0,95 gleichverteilt, 2 oder 3 Phasen, Poisson-Ankünfte (Erzeuger `tools/wzz_make_tables.py`). "
               f"Die Obergrenze des Rasters ändert das Bild bei 0,8 ≤ Y < 0,9 (Vorzeichen des Vergleichs); bei Y ≥ 0,9 hat das Raster bis 120 s für {_hi120['skipped']} von {_hi120['n'] + _hi120['skipped']} Kreuzungen keinen stabilen Zyklus. Wählen Sie die Obergrenze unten.")
    cap = st.radio("Obergrenze des Rasters (s)", [120, 240, 500], index=2, horizontal=True, key="cap_radio")
    st.plotly_chart(V.build_ratio_scatter(tm, cap), width="stretch", key="ratio_chart")
    rows = []
    for cls in V.CLASS_ORDER:
        cell = tm["ratio"][str(cap)][cls]
        rows.append({"Auslastung": cls, "Kreuzungen": cell["n"], "höchstens 5 % über Raster": cell.get("within5", "–") if cell["n"] >= ev.MIN_CELL else "–",
                     "Median W(Webster) ÷ W(Raster)": round(cell["median"], 3) if cell["n"] >= ev.MIN_CELL else None,
                     "Raster-Wahl an Obergrenze": cell["edge_hi"], "ohne stabilen Raster-Zyklus": cell["skipped"]})
    st.dataframe(rows, hide_index=True, width="stretch")
    kind, text = ev.verdict_raster(tm, cap)
    getattr(st, kind)(text)
    kind, text = ev.verdict_sign(tm)
    getattr(st, kind)(text)
    kind, text = ev.verdict_hoch(T["hoch"])
    getattr(st, kind)(text)

    st.markdown("---")
    st.subheader("🔬 Experiment: Wie flach ist das Optimum um Websters Zykluszeit?")
    st.plotly_chart(V.build_factor_curve(tm), width="stretch", key="factor_chart")
    kind, text = ev.verdict_factors(tm)
    getattr(st, kind)(text)
    bf = tm["best_factor"]
    st.caption(f"Bester Faktor aus {{0,7; 0,85; 1; 1,15; 1,3; 1,5; 2}} je Kreuzung, auf den Mess-Seeds selbst gewählt und daher optimistisch: 0,85 bei {bf.get('0.85', 0)}, 1,0 bei {bf.get('1.0', 0)}, 0,7 bei {bf.get('0.7', 0)}, "
               f"1,15 bei {bf.get('1.15', 0)} von {tm['n']} Kreuzungen. Der beste Raster-Zyklus liegt im Median bei {fmt(tm['c_best_grid_over_c0']['median'], 3)}·C0.")

    st.markdown("---")
    st.subheader("🔬 Experiment: Stimmt die Formel? Poisson gegen Pulk")
    chk = _formula(settings)
    st.dataframe([{"Ankünfte": k, "Simulation (s)": round(v["sim"], 2), "Dreiterm-Form ÷ Simulation": round(v["fw3"], 3), "0,9·(d1 + d2) ÷ Simulation": round(v["fw09"], 3), "HCM-Form ÷ Simulation": round(v["fhcm"], 3)}
                  for k, v in chk.items()], hide_index=True, width="stretch")
    kind, text = ev.verdict_formula(chk)
    getattr(st, kind)(text)
    kind, text = ev.verdict_formula_frozen(tm, T["pulk"])
    getattr(st, kind)(text)
    st.caption("Der zufällige Term der Formel ist die Wartezeit einer M/D/1-Warteschlange (Poisson-Ankünfte, feste Bedienzeit) mit der Kapazität s·λ der Gruppe; bei Dauergrün (λ = 1) ist es genau die M/D/1-Wartezeit. "
               "Ein Teil der Abweichung kommt aus der Zählung: Bedienbeginn minus Ankunft liegt bis zur halben Folgezeit unter der Fluidformel; die eigene Folgezeit zählt nicht, das Warten auf die Folgezeiten der Fahrzeuge davor schon. "
               "Die Formelwerte sind je Gruppe berechnet und mit dem Strom gewichtet über die Gruppen gemittelt.")

# ================================================================================================================================================
# Reiter 2: Grüne Welle
# ================================================================================================================================================
with tabs[1]:
    lay = _layout(settings)
    road = lay.road
    st.markdown("## 🎯 Ergebnis: eine Straße")
    st.caption(f"Erfundene Straße mit {road['n']} Kreuzungen, Zykluszeit {fmt(road['C'], 0)} s, Grün der Hauptstraße {fmt(road['g'], 1)} s, Wunschgeschwindigkeit {fmt(road['v'], 1)} m/s (Mittel), "
               f"Streuung σ = {fmt(road['sigma'], 2)}, Abstand der Kreuzungen {fmt(min(road['D']), 0)} bis {fmt(max(road['D']), 0)} m.")
    rule = st.radio("Versatz-Regel im Zeit-Weg-Diagramm", list(lay.offsets), horizontal=True, key="rule_radio")
    st.plotly_chart(V.build_time_space(lay, rule), width="stretch", key="timespace_chart")
    wf, wb = lay.widths[rule]
    c1, c2 = st.columns(2)
    c1.metric("Bandbreite Hinrichtung", f"{fmt(wf)} s")
    c2.metric("Bandbreite Gegenrichtung", f"{fmt(wb)} s")
    st.caption("Die Bandbreite ist unabhängig vom Optimierungsmodell auf einem Raster von Startzeiten gemessen: das größte Zeitfenster, in dem ein Fahrzeug mit der Mittelgeschwindigkeit alle Kreuzungen grün erreicht.")
    if lay.band is None:
        st.warning("Für diese Straße hat MAXBAND bei der Mittelgeschwindigkeit kein Ergebnis: Bei der festen Zykluszeit gibt es keine Versätze, die in beiden Richtungen mindestens eine Durchfahrtslinie durch alle Grünfenster legen "
                   "(das Modell verlangt beide Bänder). Im Diagramm stehen nur die beiden anderen Regeln.")
    elif not lay.band["proven"]:
        st.info("HiGHS meldet für diese Straße keinen bewiesenen Optimalwert (Zeitgrenze); das Ergebnis ist die beste gefundene Lösung.")

    st.markdown("## ❓ Kernfrage: Wie viel bringt MAXBAND gegenüber der Fahrzeit-Regel bei gleicher Abstimmung?")
    st.markdown("Der Vergleich auf dieser einen Straße rechnet alle Regeln durch (Abstimmung auf 5, Messung auf 12 anderen Zufalls-Seeds, Welt wie in der Seitenleiste). Er braucht einige Sekunden.")
    key_now = (settings.n, settings.cyc, settings.sigma, settings.world, settings.rseed)
    if st.button("▶ Alle Regeln auf dieser Straße vergleichen", key="road_compare_button"):
        t0 = time.time()
        with st.spinner("Rechne alle Regeln durch (einige Sekunden) …"):
            st.session_state["road_cmp"] = (key_now, ev.road_compare(settings))
        st.session_state["road_cmp_seconds"] = time.time() - t0
    stored = st.session_state.get("road_cmp")
    if stored is not None and stored[0] == key_now:
        rec = stored[1]
        z = rec["res"]["zufall_mittel"]["delay"]
        st.dataframe([{"Regel": W.RULE_LABEL[k], "Wartezeit je Durchfahrt (s)": round(v["delay"], 2), "gegen Zufall-Mittel": pct(v["delay"] / z), "Halte je Durchfahrt": round(v["stops"], 3)}
                      for k, v in rec["res"].items() if k in W.RULE_LABEL], hide_index=True, width="stretch")
        kind, text = ev.verdict_road(rec)
        getattr(st, kind)(text)
        if rec["maxband_missing"]:
            st.caption("Ohne MAXBAND-Ergebnis (Modell unzulässig) bei den Geschwindigkeitsfaktoren: " + ", ".join(fmt(f, 1) for f in rec["maxband_missing"]) + ".")
    elif stored is not None:
        st.caption("Das letzte Ergebnis gehört zu anderen Einstellungen der Straße; Knopf erneut drücken.")

    st.markdown("---")
    st.subheader("🔬 Experiment: Welche Regel gewinnt auf 60 Straßen?")
    tw = T["welle"]
    wv = st.radio("Welt der Messreihe", [0, 1, 2], format_func=lambda i: C.WORLDS[i], horizontal=True, key="welle_world_view")
    st.plotly_chart(V.build_rules_bar(tw, str(wv), W.RULES, W.RULE_LABEL), width="stretch", key="rules_chart")
    kind, text = ev.verdict_welle_frozen(tw, str(wv))
    getattr(st, kind)(text)
    kind, text = ev.verdict_tuning(tw, str(wv))
    getattr(st, kind)(text)
    fl = tw[str(wv)]["flow"]
    st.caption(f"Zähleinheit: Wartezeit je Kreuzungsdurchfahrt (jedes Fahrzeug an jeder Kreuzung, beide Richtungen), Bezug das Zufall-Mittel aus {C.N_RANDOM_MEAN} zufälligen Versatz-Sätzen. "
               f"Prüfgröße: Die Zahl der Durchfahrten je Kreuzung (Richtung 0) liegt zwischen {fmt(fl['min'], 2)} und {fmt(fl['max'], 2)} der Zahl an der ersten Kreuzung; die Welt ist im Gleichgewicht, wenn das nahe 1 bleibt.")

    st.markdown("---")
    st.subheader("🔬 Experiment: Lösen sich die Pulks auf?")
    series = {"σ 0,04 bis 0,15 (60 Straßen)": T["welle"]["0"]["gain"], "σ = 0,25 (30 Straßen)": T["sigma025"]["0"]["gain"], "σ = 0,40 (30 Straßen)": T["sigma040"]["0"]["gain"]}
    st.plotly_chart(V.build_gain({k: [(g["k"], g["relative"]) for g in v] for k, v in series.items()}, "Gewinn der Fahrzeit-Regel gegen das Zufall-Mittel (relativ)",
                                 "Gewinn der Fahrzeit-Regel entlang der Straße (Welt W0, nur Hauptstraße)"), width="stretch", key="gain_chart")
    kind, text = ev.verdict_gain(series)
    getattr(st, kind)(text)
    g1 = T["welle"]["1"]["gain"]
    st.dataframe([{"Kreuzung k": g["k"], "Straßen": g["n"], "Gewinn Fahrzeuge vom Rand (s)": round(g["gain_class0"], 2),
                   "Gewinn Fahrzeuge aus Nebenstraßen (s)": None if g["gain_class1"] is None else round(g["gain_class1"], 2)} for g in g1], hide_index=True, width="stretch")
    st.caption("Welt W1 (σ 0,04 bis 0,15), Gewinn der Fahrzeit-Regel gegen das Zufall-Mittel in Sekunden je Durchfahrt. Fahrzeuge aus Nebenstraßen fahren nicht im Pulk der Hauptstraße; ihr Gewinn kann negativ sein.")
    f = RB.robertson_factor(0.35, 0.8, 30.0)
    pk = RB.peak_after_pulse(0.35, 0.8, 30.0)
    st.info(f"**Rechenbeispiel, keine Messung (Robertson-Dispersion):** Ein Pulk von 10 s Länge läuft über eine Strecke mit T = 30 s mittlerer Fahrzeit (Zeitschritte von 1 s). Mit α = 0,35 und β = 0,8 ist F = 1/(1 + α·β·T) = {fmt(f, 3)}; "
            f"die Spitze sinkt auf {fmt(pk, 3)} der ursprünglichen Höhe, die Summe der Fahrzeuge bleibt. α = 0,35 (mittlere Reibung) und β = 0,8 sind nach Farzaneh (2005) die Werte des TRANSYT-7F-Handbuchs; die Beziehung β = 1/(1 + α) gäbe dagegen β = 0,74.")

# ================================================================================================================================================
# Grenzen, Annahmen, Formeln
# ================================================================================================================================================
st.markdown("---")
st.subheader("🚧 Wo die Annahmen enden")
tp, th = T["pulk"], T["hoch"]
mf = T["welle"]["0"]["maxband_fehlt"]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wo zu sehen |
|---|---|---|
| **Poisson-Ankünfte** | Bei Pulk-Ankünften der Größe 3 ist die Dreiterm-Form im Median {fmt(100 * (1 - tp['formula']['fw3']['alle']['median']), 0)} % zu klein; bei {sum(v for k, v in tp['best_factor'].items() if float(k) > 1.0)} von {tp['n']} Kreuzungen liegt das beste Vielfache von C0 über 1. | Experiment „Poisson gegen Pulk“ |
| **Y < 1** | Websters Formel gilt nur dafür. Ab Y ≥ 0,9 liegt Websters Zyklus bei {tm['ratio']['500']['Y ≥ 0,9']['within5']} von {tm['ratio']['500']['Y ≥ 0,9']['n']} Kreuzungen höchstens 5 % über dem Raster; der Horizont der Simulation (7200 s) bestimmt dort das Ergebnis mit. | Experiment „Websters Zykluszeit gegen das Raster“ |
| **Raster als Gegner** | Das Vorzeichen des Vergleichs bei 0,8 ≤ Y < 0,9 hängt an der Obergrenze des Rasters; für Y ≥ 0,9 ist das nicht gemessen (bis 120 s hat das Raster dort bei {tm['ratio']['120']['Y ≥ 0,9']['skipped']} von {tm['ratio']['120']['Y ≥ 0,9']['n'] + tm['ratio']['120']['Y ≥ 0,9']['skipped']} Kreuzungen keinen stabilen Zyklus). | Obergrenze des Rasters (Umschalter) |
| **Gleiche Zykluszeit an allen Kreuzungen (MAXBAND)** | Bei fester Zykluszeit hat MAXBAND bei {mf['faktoren']} von {mf['von']} Straße-Faktor-Paaren (Welt W0) kein Ergebnis. | Reiter „Grüne Welle“ |
| **Nur Wartezeit gezählt** | Brems- und Beschleunigungsverlust, Fußgänger, Spurwechsel, Haltestellen und Parken fehlen im Modell. | – |
| **Erfundene Daten** | Kein Befund gilt für eine echte Kreuzung oder Straße; er gilt für die Generatoren dieser Demo. | – |
"""
)

with st.expander("Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
* **Alle Daten sind erfunden.** Kreuzungen und Straßen entstehen aus Zufalls-Seeds; Ströme, Sättigungsfluss ({C.SATURATION} Fz/s je Fahrstreifen, je Gruppe mit einem Abschlag für Links- und Rechtsabbieger; die Formel steht in der README), Verlustzeit und Straßenabstände sind Annahmen der Demo.
* **Wartezeit** ist Bedienbeginn minus Ankunft, gezählt für Ankünfte in [{int(C.T_WARM)}; {int(C.T_HORIZ)}] s; sie enthält keinen Brems- und Beschleunigungsverlust und ist nicht die HCM-„control delay“.
* **Die Formeln** (Dreiterm-Form nach Webster, 0,9·(d1 + d2), HCM-Form) sind nach den Quellen unter „Literatur“ im Formel-Expander übernommen; die Demo prüft ihre Rechnung, nicht die Formel.
* **MAXBAND** ist hier vereinfacht, in Anlehnung an die Darstellung bei Cabezas und García (arXiv 1805.03982): eine Straße ohne Linksabbiegerphasen, feste Zykluszeit und Geschwindigkeit; die Bandbreite wird unabhängig auf einem Raster nachgemessen.
* **Die Straßenwelten** sind im Gleichgewicht gewählt (Zufluss aus Nebenstraßen gleich Abbiegerate, ± 20 %); bei einigen Straßen weicht der Strom entlang der Straße trotzdem stärker ab (Zahlen in der README).
* **Robertson** ist ein Rechenbeispiel ohne Messwert.
* Die Zufallszahlen sind ein eigener SplitMix64; neu gerechnete Messreihen weichen auf anderen Plattformen höchstens in der letzten Binärstelle ab.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ampel-zykluszeit-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine Kreuzung mit Phasen $p = 1, \dots, P$, Verlustzeit $l$ je Phasenwechsel, Strömen $q$ und Sättigungsflüssen $s$ je Fahrstreifengruppe; gesucht ist die Zykluszeit $C$, bei der die mittlere Wartezeit klein ist.

| Symbol | Bedeutung |
|---|---|
| $P$, $l$, $L = P\,l$ | Zahl der Phasen, Verlustzeit je Phasenwechsel, Verlustzeit je Zyklus |
| $q$, $s$, $y = q/s$ | Strom (Fz/s), Sättigungsfluss (Fz/s), Flussverhältnis |
| $Y = \sum_p y_p^{\mathrm{krit}}$ | Summe der kritischen Flussverhältnisse |
| $C$, $g_p$, $\lambda_p = g_p/C$ | Zykluszeit, wirksames Grün der Phase, Grünanteil |
| $x = q / (s\,\lambda)$ | Auslastungsgrad der Gruppe |
| $t_i$, $\gamma = g/C$ | Fahrzeit bis Kreuzung $i$ in Zyklen, Grünanteil |
| $\varphi_i$, $k_i$, $\bar k_i$ | Versatz der Kreuzung $i$, ganze Zahlen (Zyklusnummern) |
| $a$, $c$, $b$, $\bar b$ | Bandanfänge und Bandbreiten in beiden Richtungen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/ampel-zykluszeit-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Websters Zykluszeit** (nur für $Y < 1$) und die Grünzeiten:

$$C_0 = \frac{1{,}5\,L + 5}{1 - Y}, \qquad g_p = (C_0 - L)\,\frac{y_p^{\mathrm{krit}}}{Y}.$$

**Kürzester stabiler Zyklus:** Der Grünanteil aller Phasen ist $(C - L)/C$ und muss mindestens $Y$ betragen:

$$C_{\min} = \frac{L}{1 - Y}, \qquad \frac{C_0}{C_{\min}} = 1{,}5 + \frac{5}{L}.$$

**Wartezeit je Fahrzeug** einer Gruppe (Formeln der Lehrbücher, Poisson-Ankünfte): gleichmäßiger Term, zufälliger Term (die M/D/1-Wartezeit mit der Kapazität $s\lambda$; bei Dauergrün, $\lambda = 1$, genau die M/D/1-Wartezeit) und die Dreiterm-Näherung. Dabei ist $\lambda = g_p/C$ der Grünanteil der Phase $p$ der Gruppe (der Index $p$ ist weggelassen) und $x = q/(s\lambda)$:

$$d_1 = \frac{C\,(1-\lambda)^2}{2\,(1 - \lambda x)}, \qquad d_2 = \frac{x^2}{2\,q\,(1-x)}, \qquad d \approx d_1 + d_2 - 0{,}65\left(\frac{C}{q^2}\right)^{1/3} x^{\,2 + 5\lambda}.$$

Die beiden weiteren Formeln der Demo, die vereinfachte Form und die HCM-Form (mit der Analysedauer $T = 2$ h, $k = 0{,}5$, $I = 1$ und der Kapazität $c = 3600\,s\lambda$ in Fz/h, ohne Progressionsfaktor und ohne Anfangswarteschlange):

$$d \approx 0{,}9\,(d_1 + d_2),$$

$$d_{\mathrm{HCM}} = d_1 + 900\,T\left[(x - 1) + \sqrt{(x-1)^2 + \frac{8\,k\,I\,x}{c\,T}}\right].$$

Über die Gruppen einer Kreuzung wird mit dem Strom $q$ gewichtet gemittelt; fehlt eine Formel, wenn eine Gruppe $x \ge 0{,}98$ hat.

**Simulation:** Je Gruppe bedient eine Warteschlange (FIFO) mit Folgezeit $h = 1/s$ nur im Grünfenster; die Wartezeit ist Bedienbeginn minus Ankunft (die eigene Folgezeit zählt nicht, das Warten auf die Folgezeiten der Fahrzeuge davor schon). Die Warteschlangen sind bei $t = 0$ leer. „Instabil“ heißt $C \le C_{\min}$ (aus der Formel); die Simulation hat keinen eigenen Test.

**Grüne Welle (MAXBAND, vereinfachte Eigenformulierung).** Gegeben Kreuzungen $i = 0, \dots, n-1$ mit Fahrzeiten $t_i$ (in Zyklen) von Kreuzung 0 bis Kreuzung $i$ bei der Mittelgeschwindigkeit ($t_0 = 0$), Grünanteil $\gamma = g/C$; gesucht Versätze $\varphi_i \in [0,1)$, ganze Zahlen $k_i$, $\bar k_i$ und Bandanfänge $a$, $c$ mit größter Bandbreitensumme. Das Hinband $[a, a + b]$ sind Abfahrtszeiten an Kreuzung 0; in der Gegenrichtung erreicht ein Fahrzeug Kreuzung $i$ zur Zeit $\tau - t_i$, mit $\tau$ = Abfahrtszeit an der letzten Kreuzung plus $t_{n-1}$ (auf Kreuzung 0 hochgerechnete Zeit), und das Rückband $[c, c + \bar b]$ sind solche Zeiten $\tau$, nicht Abfahrtszeiten am Ende der Straße:

$$\max\; b + \bar b \quad \text{u. d. N.}\quad \varphi_i + k_i \le a + t_i, \qquad a + t_i + b \le \varphi_i + k_i + \gamma,$$

$$\varphi_i + \bar k_i + t_i \le c, \qquad c + \bar b \le \varphi_i + \bar k_i + t_i + \gamma, \qquad 0 \le b, \bar b \le \gamma.$$

**Literatur.** Henry, R. D.: Signal Timing on a Shoestring, FHWA-HOP-07-006, 2005 (Zykluszeitformel). Neumann, T., Oertel, R.: Structural properties and graphical implications of Webster's delay formula, 2015 (Dreiterm-Form). NPTEL, Modul 7, Lecture 35: Signalized Intersection Delay Models ($d_1$, $d_2$, Faktor 0,9, HCM-Form). Cabezas, X., García, S.: A Heuristic Algorithm for Traffic Light Synchronization Based on the MAXBAND Model, arXiv 1805.03982. Farzaneh, M.: Modeling Traffic Dispersion, Dissertation, Virginia Tech, 2005 (Robertson-Dispersion). Nach diesen Texten gehen die Formeln auf Webster (1958) zurück, MAXBAND auf Little (1966) und Little, Kelson, Gartner (1981).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
