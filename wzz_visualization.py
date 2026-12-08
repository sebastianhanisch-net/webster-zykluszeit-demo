"""Plotly-Figuren der Demo; alle Achsen fest (`fixedrange`), damit Touch-Scrollen nicht am Diagramm hängen bleibt."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

import wzz_constants as C

_LAYOUT = dict(margin=dict(l=50, r=20, t=40, b=50), height=420, legend=dict(orientation="h", y=-0.22), template="plotly_white")
CLASS_ORDER = ("Y < 0,6", "0,6 ≤ Y < 0,8", "0,8 ≤ Y < 0,9", "Y ≥ 0,9", "alle")


def _fixed(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_curve(a) -> go.Figure:
    """Wartezeit gegen Zykluszeit einer Kreuzung: Simulation (Mess-Seeds), D/D/1 (gleichmäßige Ankünfte), Dreiterm-Formel und HCM-Form; C0, bestes Raster und C_min markiert."""
    pts = a.curve
    x = [p["C"] for p in pts]
    sim = [p["sim"] if p["stable"] else None for p in pts]
    ymax = 4.0 * (a.w_web if a.w_best is None else min(a.w_web, a.w_best))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=sim, mode="lines+markers", name="Simulation (Poisson, 20 Mess-Seeds)" if a.rec["bunch"] <= 1 else "Simulation (Pulk-Ankünfte, 20 Mess-Seeds)",
                             line=dict(color=C.COLOR_SIM, width=3)))
    fig.add_trace(go.Scatter(x=x, y=[p["dd1"] if p["stable"] else None for p in pts], mode="lines", name="gleichmäßige Ankünfte (D/D/1-Fall, Simulation)",
                             line=dict(color=C.COLOR_DD1, dash="dot")))
    fig.add_trace(go.Scatter(x=x, y=[None if p["fw3"] != p["fw3"] else p["fw3"] for p in pts], mode="lines", name="Websters Dreiterm-Formel", line=dict(color=C.COLOR_FORMULA, dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=[None if p["fhcm"] != p["fhcm"] else p["fhcm"] for p in pts], mode="lines", name="HCM-Form", line=dict(color="#b58900", dash="dashdot")))
    marks = [(a.c0, f"Websters C0 = {a.c0:.0f} s", C.COLOR_WEBSTER)]
    if a.c_best is not None:
        marks.append((a.c_best, f"bestes Raster {a.c_best:.0f} s", C.COLOR_BEST))
    for xv, label, color in marks:
        fig.add_vline(x=xv, line=dict(color=color, width=2), annotation_text=label, annotation_position="top")
    fig.add_vrect(x0=min(x), x1=min(a.c_min, max(x)), fillcolor="rgba(200,60,60,0.12)", line_width=0, annotation_text="instabil: Zyklus ≤ C_min", annotation_position="bottom left")
    fig.update_layout(**_LAYOUT, title="Mittlere Wartezeit je Fahrzeug gegen die Zykluszeit (Grünzeiten nach Websters Regel)")
    fig.update_xaxes(title="Zykluszeit C (s)", range=[min(x), max(x)])
    fig.update_yaxes(title="Wartezeit (s)", range=[0, ymax])
    return _fixed(fig)


def build_ratio_scatter(table: dict, cap: int) -> go.Figure:
    """Verhältnis W(Websters C0)/W(bestes Raster bis `cap` s) je Kreuzung gegen die Auslastung Y (Hauptreihe); Linien bei 1 und 1,05."""
    col = {500: 2, 240: 3, 120: 4}[cap]
    pts = [(p[0], p[col]) for p in table["scatter"] if p[col] is not None]
    fig = go.Figure(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers", marker=dict(color=C.COLOR_WEBSTER, size=6, opacity=0.7), name="eine Kreuzung"))
    fig.add_hline(y=1.0, line=dict(color="#888", width=1))
    fig.add_hline(y=1.05, line=dict(color=C.COLOR_FORMULA, width=1, dash="dash"), annotation_text="+5 %", annotation_position="top left")
    fig.update_layout(**_LAYOUT, title=f"Websters Zyklus gegen das abgestimmte Raster bis {cap} s (jeder Punkt eine Kreuzung)")
    fig.update_xaxes(title="Auslastung Y (Summe der kritischen Flussverhältnisse)")
    fig.update_yaxes(title="Wartezeit Webster ÷ Wartezeit bestes Raster", range=[0.85, 1.6])
    return _fixed(fig)


def build_factor_curve(table: dict) -> go.Figure:
    """Median von W(f·C0)/W(C0) gegen den Faktor f, je Y-Klasse (nur stabile Fälle; f = 0,5 ist fast nie stabil und fehlt)."""
    fs = sorted(float(f) for f in table["factor"] if float(f) >= 0.7)
    fs_all = sorted({0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0})
    fig = go.Figure()
    for cls, color in (("Y < 0,6", "#7aa6c2"), ("0,8 ≤ Y < 0,9", "#d98c3f"), ("Y ≥ 0,9", "#c0392b"), ("alle", "#222")):
        y = []
        for f in fs_all:
            if f == 1.0:
                y.append(1.0)
            else:
                cell = table["factor"][str(f)][cls]
                y.append(cell.get("median"))
        fig.add_trace(go.Scatter(x=fs_all, y=y, mode="lines+markers", name=cls, line=dict(color=color, width=3 if cls == "alle" else 2)))
    fig.add_hline(y=1.0, line=dict(color="#888", width=1))
    fig.update_layout(**_LAYOUT, title="Wartezeit bei f·C0 gegen die bei C0 (Median über die Kreuzungen der Klasse)")
    fig.update_xaxes(title="Faktor f auf Websters Zykluszeit", range=[0.65, 2.05])
    fig.update_yaxes(title="Wartezeit(f·C0) ÷ Wartezeit(C0)")
    del fs
    return _fixed(fig)


def build_time_space(layout, rule: str) -> go.Figure:
    """Zeit-Weg-Diagramm einer Straße: grüne Fenster der Hauptstraße an jeder Kreuzung und die Bänder (Hin und Rück) der gewählten Versatz-Regel."""
    from wzz_arterial import band_interval

    road = layout.road
    cyc, g, v = road["C"], road["g"], road["v"]
    pos = np.concatenate([[0.0], np.cumsum(road["D"])])
    t_cum = pos / v
    phi = layout.offsets[rule]
    t_max = 3 * cyc
    fig = go.Figure()
    for k, p in enumerate(pos):
        xs, ys = [], []
        m = 0
        while phi[k] + m * cyc < t_max:
            xs += [phi[k] + m * cyc, min(phi[k] + m * cyc + g, t_max), None]
            ys += [p, p, None]
            m += 1
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#2e9e5b", width=7), showlegend=(k == 0), name="grün (Hauptstraße)", hoverinfo="skip"))
    for direction, color, name in ((0, C.COLOR_BAND_FWD, "Hinband"), (1, C.COLOR_BAND_BACK, "Rückband")):
        start, width = band_interval(phi, road["D"], v, cyc, g, direction)
        if width <= 0.0:
            continue
        first = True
        for m in range(-2, 4):
            s0 = start + m * cyc
            if direction == 0:
                xb = s0 + t_cum[-1]
                poly_x = [s0, s0 + width, s0 + width + t_cum[-1], xb]
                poly_y = [0, 0, pos[-1], pos[-1]]
            else:
                poly_x = [s0, s0 + width, s0 + width + t_cum[-1], s0 + t_cum[-1]]
                poly_y = [pos[-1], pos[-1], 0, 0]
            if max(poly_x) < 0 or min(poly_x) > t_max:
                continue
            fig.add_trace(go.Scatter(x=poly_x, y=poly_y, fill="toself", mode="lines", line=dict(color=color.replace("0.30", "0.9"), width=1), fillcolor=color,
                                     name=f"{name} ({width:.1f} s)", showlegend=first, hoverinfo="skip"))
            first = False
    fig.update_layout(**{**_LAYOUT, "height": 460}, title=f"Zeit-Weg-Diagramm, Versatz-Regel: {rule}")
    fig.update_xaxes(title="Zeit (s)", range=[0, t_max])
    fig.update_yaxes(title="Weg entlang der Straße (m)", range=[-30, pos[-1] + 30])
    return _fixed(fig)


def build_rules_bar(tw: dict, world: str, rules: tuple, labels: dict) -> go.Figure:
    """Wartezeit je Durchfahrt im Verhältnis zum Zufall-Mittel (Median über die Straßen der Messreihe) je Versatz-Regel."""
    rel = tw[world]["relative"]
    names = [labels[r] for r in rules]
    med = [rel[r]["median"] for r in rules]
    fig = go.Figure(go.Bar(x=names, y=med, marker_color=["#c0392b" if m > 1 else "#2F6B65" for m in med], text=[f"{m:.2f}".replace(".", ",") for m in med], textposition="outside"))
    fig.add_hline(y=1.0, line=dict(color="#888", width=1), annotation_text="Zufall-Mittel = 1", annotation_position="top left")
    fig.update_layout(**_LAYOUT, title=f"Wartezeit je Durchfahrt ÷ Zufall-Mittel (Median über {tw[world]['n']} Straßen, Welt W{world})")
    fig.update_yaxes(title="Verhältnis", range=[0, max(med) * 1.2])
    fig.update_xaxes(tickangle=-25)
    return _fixed(fig)


def build_gain(series: dict, ytitle: str, title: str) -> go.Figure:
    """Gewinn je Kreuzungsposition k: eine Linie je Reihe (Name -> Liste von (k, Wert))."""
    fig = go.Figure()
    for name, pts in series.items():
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=name))
    fig.update_layout(**_LAYOUT, title=title)
    fig.update_xaxes(title="Kreuzung k entlang der Fahrtrichtung (k = 0 ist die erste)", dtick=1)
    fig.update_yaxes(title=ytitle)
    return _fixed(fig)
