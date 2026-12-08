"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Buttons (Standardmuster aus dem Demo-Portfolio).

Die Regler speichern Zahlen (Auswahlfelder als Index), damit die Adresszeile kurz und eindeutig bleibt."""

import random
from dataclasses import dataclass

import streamlit as st

import wzz_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    step: float | None = None          # Raster des Reglers: ein Wert aus der Adresszeile rastet darauf ein (sonst lehnt der Regler ihn ab)
    choices: tuple | None = None       # erlaubte Werte (Auswahlfelder); ein anderer Wert wird verworfen


SETTING_SPECS = {
    "p_radio": SettingSpec("p", int, C.DEFAULT_P, min(C.P_OPTIONS), max(C.P_OPTIONS), choices=C.P_OPTIONS),
    "y_slider": SettingSpec("y", float, C.DEFAULT_Y, C.Y_SLIDER_MIN, C.Y_SLIDER_MAX, C.Y_SLIDER_STEP),
    "l_slider": SettingSpec("l", int, C.DEFAULT_L, C.L_SLIDER_MIN, C.L_SLIDER_MAX, 1),
    "arr_radio": SettingSpec("arr", int, 0, 0, len(C.ARRIVALS) - 1, choices=tuple(range(len(C.ARRIVALS)))),
    "xseed_input": SettingSpec("xseed", int, C.DEFAULT_X_SEED, 0, C.SEED_MAX),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N_ROAD, C.N_ROAD_MIN, C.N_ROAD_MAX, 1),
    "cyc_select": SettingSpec("cyc", int, C.DEFAULT_CYCLE_ROAD, min(C.CYCLE_ROAD_OPTIONS), max(C.CYCLE_ROAD_OPTIONS), choices=C.CYCLE_ROAD_OPTIONS),
    "sigma_slider": SettingSpec("sigma", float, C.DEFAULT_SIGMA, C.SIGMA_MIN, C.SIGMA_MAX, C.SIGMA_STEP),
    "world_radio": SettingSpec("world", int, C.DEFAULT_WORLD, 0, len(C.WORLDS) - 1, choices=tuple(range(len(C.WORLDS)))),
    "rseed_input": SettingSpec("rseed", int, C.DEFAULT_R_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"p": "p_radio", "y": "y_slider", "l": "l_slider", "arr": "arr_radio", "xseed": "xseed_input",
               "n": "n_slider", "cyc": "cyc_select", "sigma": "sigma_slider", "world": "world_radio", "rseed": "rseed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp_value(spec: SettingSpec, value):
    """Wert auf die Grenzen des Reglers bringen und auf sein Raster einrasten; Auswahlfelder nehmen nur erlaubte Werte (None bei anderen)."""
    if spec.choices is not None:
        return value if value in spec.choices else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.step and spec.caster is float:
        value = round(round((value - spec.lo) / spec.step) * spec.step + spec.lo, 6)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und auf das Raster eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = clamp_value(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler; fehlt im Preset ein Feld, gilt der Standardwert (die Hervorhebung muss zum angezeigten Fall passen)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt beide Reiter):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_cross_seed():
    st.session_state["xseed_input"] = random.randint(0, C.SEED_MAX)


def randomize_road_seed():
    st.session_state["rseed_input"] = random.randint(0, C.SEED_MAX)
