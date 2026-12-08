"""Konstanten: Regler-Grenzen, feste Annahmen, Raster der Zykluszeiten, Farben und Presets.

Alle Daten der Demo sind erfunden (Zufallsgeneratoren mit Zufalls-Seed); keine Kreuzung und keine Straße ist real."""

# --- feste Annahmen des Kreuzungsmodells -------------------------------------------------------------------------------------------------------
LOSS_DEFAULT = 6.0            # Verlustzeit l je Phasenwechsel (s): Annahme der Demo (Anlauf- und Zwischenzeit abzüglich Nachfahrt)
SATURATION = 0.5              # Sättigungsfluss je Fahrstreifen (Fz/s) = 1800 Fz/h: Annahme (Folgezeit h = 2 s)
HEADWAY = 2.0                 # Folgezeit h = 1/s (s) bei einem Fahrstreifen ohne Abbieger
T_HORIZ = 7200.0              # Horizont der Simulation je Lauf (s); bei Y >= 0,9 hängt das Ergebnis daran
T_WARM = 900.0                # Einschwingzeit: Fahrzeuge mit Ankunft davor zählen nicht
Y_MIN, Y_MAX = 0.30, 0.95     # Spanne der Auslastung Y der erzeugten Kreuzungen (Messreihe: gleichverteilt)

# --- Raster der Gegner (Zykluszeiten in s) -----------------------------------------------------------------------------------------------------
GRID = (20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 140, 160, 180, 200, 220, 240, 280, 320, 400, 500)
GRID_CAPS = (120, 240, 500)    # Rasterobergrenzen, die die Messreihe nebeneinander zeigt
FACTORS = (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0)   # Vielfache f·C0 von Websters Zykluszeit
N_CAL, N_EV = 12, 20          # Zufalls-Seeds zum Abstimmen (Kalibrieren) und zum Messen: getrennt, gepaart

# --- Regler der Reiter -------------------------------------------------------------------------------------------------------------------------
SEED_MAX = 999999
DEFAULT_X_SEED, DEFAULT_R_SEED = 17, 23
P_OPTIONS = (2, 3)
DEFAULT_P = 2
Y_SLIDER_MIN, Y_SLIDER_MAX, Y_SLIDER_STEP, DEFAULT_Y = 0.30, 0.95, 0.05, 0.60
L_SLIDER_MIN, L_SLIDER_MAX, DEFAULT_L = 3, 9, 6
ARRIVALS = ("Poisson", "Pulk (Größe 3)")
BUNCH_SIZE = 3.0
N_ROAD_MIN, N_ROAD_MAX, DEFAULT_N_ROAD = 4, 10, 8     # Kreuzungen an der Straße
CYCLE_ROAD_OPTIONS = (60, 70, 80, 90, 100, 110, 120)
DEFAULT_CYCLE_ROAD = 90
SIGMA_MIN, SIGMA_MAX, SIGMA_STEP, DEFAULT_SIGMA = 0.04, 0.40, 0.01, 0.10
WORLDS = ("W0 nur Hauptstraße", "W1 mit Abbiegern und Nebenstraßen", "W2 wie W1 mit Streckenrauschen")
DEFAULT_WORLD = 1    # Index in WORLDS (W0 = 0, W1 = 1, W2 = 2); die Regler speichern Indizes, damit die Adresszeile kurz bleibt

# --- Straßenmodell (Reiter Grüne Welle) -------------------------------------------------------------------------------------------------------
ROAD_HORIZ = 3600.0           # Simulationszeit je Lauf (s)
ROAD_WARM = 300.0             # Einschwingzeit: Durchfahrten mit Ankunft davor zählen nicht
ROAD_FOLLOW = 2.0             # Folgezeit der Hauptstraße und der Nebenstraßen (s)
ROAD_LOSS = 8.0               # Zeit je Zyklus, die die Hauptstraße der Nebenstraße überlässt (s, Annahme)
ROAD_STOP = 2.5               # Halt = Wartezeit über 2,5 s
SPEED_FACTORS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)    # abgestimmter Faktor auf die Mittelgeschwindigkeit
N_ROAD_CAL, N_ROAD_EV = 5, 12     # Zufalls-Seeds zum Abstimmen und Messen auf einer Straße
N_SEARCH, N_RANDOM_MEAN = 40, 24  # Zufallssuche (Auswertungen) und Zahl der zufälligen Offset-Sätze für das Zufall-Mittel
MILP_TIME_LIMIT = 20.0            # Zeitgrenze je MAXBAND-Rechnung (s)

# --- Messreihen (eingefrorene Tabellen) ---------------------------------------------------------------------------------------------------------
SEED_BASE = 21561210          # 21061210 + 100000·5: getrennt von den Seeds der Vormessung und der Pläne
N_CROSS_MAIN, N_CROSS_HIGH = 240, 80
N_ROADS, N_ROADS_SIGMA = 60, 30
SIGMAS_HIGH = (0.25, 0.40)

# --- Farben ------------------------------------------------------------------------------------------------------------------------------------
COLOR_SIM = "#2F6B65"
COLOR_FORMULA = "#c0552b"
COLOR_DD1 = "#7a7a7a"
COLOR_WEBSTER = "#4c78a8"
COLOR_BEST = "#2e9e5b"
COLOR_BAND_FWD = "rgba(46,158,91,0.30)"
COLOR_BAND_BACK = "rgba(76,120,168,0.30)"

# --- Presets (Schnellstart) --------------------------------------------------------------------------------------------------------------------
_BASE = {
    "p": DEFAULT_P, "y": DEFAULT_Y, "l": DEFAULT_L, "arr": 0, "xseed": DEFAULT_X_SEED,
    "n": DEFAULT_N_ROAD, "cyc": DEFAULT_CYCLE_ROAD, "sigma": DEFAULT_SIGMA, "world": DEFAULT_WORLD, "rseed": DEFAULT_R_SEED,
}
PRESETS = {
    "Standardfall (Voreinstellung)": dict(_BASE),
    "Hohe Auslastung (Y = 0,90)": {**_BASE, "y": 0.90, "xseed": 31},
    "Niedrige Auslastung (Y = 0,35)": {**_BASE, "y": 0.35, "xseed": 5},
    "Pulk-Ankünfte (Pulkgröße 3)": {**_BASE, "arr": 1, "xseed": 9},
    "Lange Straße, große Streuung (σ = 0,40)": {**_BASE, "n": 10, "sigma": 0.40, "world": 0, "rseed": 41},
}
PRESET_HELP = {
    "Standardfall (Voreinstellung)": "Zwei Phasen, Auslastung Y = 0,60, Poisson-Ankünfte; Straße mit 8 Kreuzungen, Zykluszeit 90 s, Streuung σ = 0,10, mit Abbiegern und Nebenstraßen.",
    "Hohe Auslastung (Y = 0,90)": "Auslastung Y = 0,90 nahe dem Reglerende: der Bereich, in dem die Messreihe unten Websters Zyklus am häufigsten über dem abgestimmten Raster sieht.",
    "Niedrige Auslastung (Y = 0,35)": "Auslastung Y = 0,35: niedrig; in diesem Bereich liegt Websters Zyklus in der Messreihe unten fast immer höchstens 5 % über dem abgestimmten Raster.",
    "Pulk-Ankünfte (Pulkgröße 3)": "Die Fahrzeuge kommen in Pulks von im Mittel 3 an (gleicher mittlerer Strom): Die Annahmen der Formel (Poisson) gelten nicht mehr; das Experiment „Formel gegen Simulation“ zeigt den Unterschied.",
    "Lange Straße, große Streuung (σ = 0,40)": "10 Kreuzungen, nur Hauptstraße, Wunschgeschwindigkeiten streuen mit σ = 0,40: die Pulks laufen auseinander; das Experiment zur Pulkauflösung zeigt die Messreihe dazu.",
}
