"""End-to-end-Prüfung über Streamlits AppTest: lädt app.py mit den Standardeinstellungen, klickt jeden Button, fährt jeden Regler an seine Grenzen und prüft, dass kein Python-Fehler auftritt.

Der teure Vergleichsknopf („▶ Alle Regeln auf dieser Straße vergleichen“) wird in `test_vergleichsknopf_*` getrennt geprüft (nicht im Schleifenlauf über alle Knöpfe)."""

import os
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import wzz_constants as C

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # teure Knöpfe (Rechnung mit Wartezeit) im Schleifenlauf auslassen
COMPARE_KEY = "road_compare_button"


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _fresh_app()
    assert at.title and len(at.tabs) == 2


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("key", ["y_slider", "l_slider", "n_slider", "sigma_slider"])
@pytest.mark.parametrize("edge", ["min", "max"])
def test_every_slider_at_its_min_and_max_does_not_raise(key, edge):
    at = _fresh_app()
    slider = at.sidebar.slider(key=key)
    value = slider.min if edge == "min" else slider.max
    if isinstance(slider.value, int):
        value = int(value)
    slider.set_value(value).run(timeout=TIMEOUT)
    assert not at.exception, (key, edge, [str(e) for e in at.exception])


@pytest.mark.parametrize("value", [C.CYCLE_ROAD_OPTIONS[0], C.CYCLE_ROAD_OPTIONS[-1]])
def test_zykluszeit_der_strasse_an_den_grenzen(value):
    at = _fresh_app()
    at.sidebar.select_slider(key="cyc_select").set_value(value).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("key,value", [("p_radio", 3), ("arr_radio", 1), ("world_radio", 0), ("world_radio", 2)])
def test_auswahlfelder_ohne_fehler(key, value):
    at = _fresh_app()
    at.sidebar.radio(key=key).set_value(value).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("key", ["xseed_input", "rseed_input"])
@pytest.mark.parametrize("value", [0, C.SEED_MAX])
def test_zufalls_seeds_an_den_grenzen(key, value):
    at = _fresh_app()
    at.sidebar.number_input(key=key).set_value(value).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("cap", [120, 240, 500])
def test_rasterobergrenze_umschalter(cap):
    at = _fresh_app()
    at.radio(key="cap_radio").set_value(cap).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_vergleichsknopf_rechnet_und_zeigt_ein_verdikt():
    at = _fresh_app()
    at.button(key=COMPARE_KEY).click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert "road_cmp" in at.session_state
    texte = " ".join(x.value for x in list(at.info) + list(at.success) + list(at.warning))
    assert "Auf dieser einen Straße" in texte
    at.sidebar.slider(key="n_slider").set_value(5).run(timeout=TIMEOUT)    # andere Straße: das alte Ergebnis wird nicht mehr als gültig angezeigt
    assert not at.exception
    assert "Auf dieser einen Straße" not in " ".join(x.value for x in list(at.info) + list(at.success) + list(at.warning))


def test_app_importiert_hilfsmodule_nach_dem_modul_frisch_aufruf():
    """Aufbau für Streamlit Cloud (Reboot-Falle bei Hilfsmodul-Updates): zwei Aufrufe von modul_frisch, die Hilfsimporte dazwischen, `# ruff: noqa: E402` davor."""
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r"modul_frisch\.aktualisieren\(__file__\)", src)]
    assert len(calls) == 2
    assert "# ruff: noqa: E402" in src
    erster_import = src.index("import wzz_constants")
    assert calls[0] < erster_import < calls[1]
    assert src.index("import modul_frisch") < calls[0]


def test_kreuzung_ohne_stabilen_raster_zyklus_in_der_app():
    """P = 3, l = 9 s, Y = 0,95: kein Raster-Zyklus ist stabil; die App zeigt die Warnung statt eines Fehlers."""
    at = _fresh_app()
    at.sidebar.radio(key="p_radio").set_value(3)
    at.sidebar.slider(key="l_slider").set_value(9)
    at.sidebar.slider(key="y_slider").set_value(0.95).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Vergleich mit dem Raster ist nicht möglich" in w.value for w in at.warning)
