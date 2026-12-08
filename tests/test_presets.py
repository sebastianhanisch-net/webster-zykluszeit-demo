"""Presets und Permalink: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Einrasten der Adresszeilen-Werte; die Preset-Kreuzungen und -Straßen lassen sich rechnen."""

import pytest

import wzz_constants as C
import wzz_evaluation as ev
import wzz_presets as P


def _settings(preset):
    return ev.Settings(preset["p"], preset["y"], preset["l"], preset["arr"], preset["xseed"], preset["n"], preset["cyc"], preset["sigma"], preset["world"], preset["rseed"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_for_their_widgets():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert P.clamp_value(spec, preset[key]) == pytest.approx(preset[key]), (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS["Standardfall (Voreinstellung)"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_auswahlfelder_speichern_indizes():
    assert P.SETTING_SPECS["arr_radio"].choices == (0, 1) and P.SETTING_SPECS["world_radio"].choices == (0, 1, 2)
    assert C.WORLDS[C.DEFAULT_WORLD].startswith("W1")


@pytest.mark.parametrize("key,wert,erwartet", [("y_slider", 2.0, 0.95), ("y_slider", 0.0, 0.30), ("y_slider", 0.62, 0.60), ("sigma_slider", 0.123, 0.12), ("n_slider", 99, 10),
                                               ("cyc_select", 95, None), ("cyc_select", 90, 90), ("p_radio", 4, None), ("p_radio", 3, 3), ("world_radio", 3, None)])
def test_adresszeilen_werte_werden_begrenzt_und_eingerastet(key, wert, erwartet):
    got = P.clamp_value(P.SETTING_SPECS[key], wert)
    assert got == (pytest.approx(erwartet) if erwartet is not None else None)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_kreuzung_und_strasse_lassen_sich_rechnen(name):
    s = _settings(C.PRESETS[name])
    a = ev.analyse_cross(s)
    assert a.w_web > 0 and a.w_best > 0 and a.c_best in C.GRID and a.c0 > a.c_min
    lay = ev.road_layout(s)
    assert "simultan" in lay.offsets and lay.road["n"] == s.n
    kind, text = ev.verdict_cross(a)
    assert kind in ("success", "warning") and text
