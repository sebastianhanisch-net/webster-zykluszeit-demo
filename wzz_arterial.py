"""Reiter „Grüne Welle“: eine Hauptstraße mit n Kreuzungen, zwei Richtungen, gemeinsamer Zykluszeit und je Kreuzung einem Versatz (Offset).

Modell (mesoskopisch, erfundene Daten): Jedes Fahrzeug hat eine Wunschgeschwindigkeit v_i = v·(1 + σ·ξ) (ξ standardnormal, begrenzt auf 0,5 bis 1,5 v). Zwischen zwei
Kreuzungen fährt es frei (optional mit Streckenrauschen: Geschwindigkeit je Strecke mal 1 + σ_Strecke·ξ). An jeder Kreuzung wird die Hauptstraße im Fenster
[φ_k, φ_k + g) je Zyklus bedient (FIFO, Folgezeit 2 s, Grünuhr wie in `wzz_signal`); an jeder Kreuzung wird nach der Ankunftszeit neu geordnet (Überholen ist möglich).

Welten: W0 nur Hauptstraße. W1 mit Abbiegern (je Fahrzeug und Kreuzung Austritt mit Wahrscheinlichkeit ρ) und Nebenstraßen (Zufluss je Kreuzung und Richtung gleich
fs·Hauptzufluss, Poisson; bedient im Fenster der Nebenstraße, danach Einfahrt in die Hauptstraße). Zufluss und Abbiegerate sind im Gleichgewicht gewählt (fs ≈ ρ), damit der
Hauptstrom entlang der Straße nicht wächst. W2 wie W1 mit Streckenrauschen. Alle Zufallsgrößen hängen am Fahrzeug: derselbe Strom für jeden Versatz-Satz (gemeinsame Zufallszahlen).

Zähleinheit: Wartezeit je Durchfahrt (jedes Fahrzeug an jeder Kreuzung, beide Richtungen, auch an der ersten Kreuzung), Ankunft ab 300 s. Klasse 0 = Fahrzeug vom Rand
der Straße, Klasse 1 = Fahrzeug aus einer Nebenstraße."""

from __future__ import annotations

import numpy as np

import wzz_constants as C
from wzz_arrivals import Stream, stream_seed
from wzz_rng import SplitMix64
from wzz_signal import clock_to_time, green_clock


def serve(a: np.ndarray, cycle: float, ws: float, ge: float, h: float = C.ROAD_FOLLOW) -> np.ndarray:
    """Bedienbeginn für sortierte Ankünfte a im Fenster [ws, ws + ge) je Zyklus (Grünuhr, Folgezeit h)."""
    w = green_clock(a, cycle, ws, ge)
    j = np.arange(len(a))
    s = np.maximum.accumulate(w - j * h) + j * h
    return clock_to_time(s, cycle, ws, ge)


# ---------------------------------------------------------------- Straße erzeugen
def make_road(seed: int, n: int | None = None, cycle: float | None = None, sigma: float | None = None) -> dict:
    """Zufällige Straße (erfundene Daten): n = 6 bis 10 Kreuzungen, Abstände 200 bis 700 m (±30 % um einen Basisabstand), Wunschgeschwindigkeit 11 bis 16 m/s,
    Streuung σ = 0,04 bis 0,15, Zykluszeit 60 bis 120 s, Grün der Hauptstraße 45 bis 65 % von C − 8 s, Zufluss 35 bis 100 % von 70 % der Kapazität der Grünzeit,
    Abbiegerate ρ = 0,08 bis 0,20, Nebenzufluss fs = ρ·(0,8 bis 1,2), Streckenrauschen 0,05 bis 0,12. Die Parameter werden in fester Reihenfolge gezogen:
    ein Überschreiben von n, C oder σ ändert die übrigen nicht."""
    sm = SplitMix64(seed)

    def uni(lo, hi):
        return lo + (hi - lo) * sm.random()

    n_draw = 6 + sm.below(5)
    d_base = uni(200.0, 700.0)
    d_fac = [uni(0.7, 1.3) for _ in range(C.N_ROAD_MAX - 1)]
    v = uni(11.0, 16.0)
    sig_draw = uni(0.04, 0.15)
    cyc_draw = float(60 + 10 * sm.below(7))
    g_frac = uni(0.45, 0.65)
    q_frac = uni(0.35, 1.0)
    rho = uni(0.08, 0.20)
    fs = rho * uni(0.8, 1.2)
    slink = uni(0.05, 0.12)
    n = n_draw if n is None else int(n)
    cyc = cyc_draw if cycle is None else float(cycle)
    g = g_frac * (cyc - C.ROAD_LOSS)
    q_max = 0.7 * 0.5 * g / cyc
    return dict(n=n, D=[d_base * f for f in d_fac[: n - 1]], v=v, sigma=sig_draw if sigma is None else float(sigma), C=cyc, g=g,
                q=q_frac * q_max, fs=fs, rho=rho, slink=slink, seed=int(seed))


def road_streams(road: dict, role: int, count: int) -> list[list[dict]]:
    """Zufallsmaterial für `count` Läufe der Rolle `role` (1 Abstimmen, 2 Messen): je Lauf und Richtung die Hauptfahrzeuge (Ankunft, Wunschgeschwindigkeit),
    die Abbiege-Entscheidung und das Streckenrauschen je Fahrzeug und Strecke sowie die Nebenstraßen-Ströme. Die Hauptfahrzeuge sind in allen Welten gleich."""
    n, q = road["n"], road["q"]
    out = []
    for s in range(count):
        dirs = []
        for d in range(2):
            main = Stream(stream_seed(road["seed"], role, s, d))
            e = main.exponential(int(q * C.ROAD_HORIZ * 1.3) + 50)
            a0 = np.cumsum(e) / q
            a0 = a0[a0 <= C.ROAD_HORIZ]
            xi = main.normal(len(a0))
            v0 = np.clip(road["v"] * (1 + road["sigma"] * xi), 0.5 * road["v"], 1.5 * road["v"])
            extra = Stream(stream_seed(road["seed"], role, s, d, 77))
            u = extra.uniform(len(a0) * (n - 1)).reshape(len(a0), n - 1)
            x = extra.normal(len(a0) * (n - 1)).reshape(len(a0), n - 1)
            side = []
            for k in range(n - 1):
                qs = road["fs"] * q
                es = extra.exponential(int(qs * C.ROAD_HORIZ * 1.3) + 20)
                as_ = np.cumsum(es) / qs
                as_ = as_[as_ <= C.ROAD_HORIZ]
                vs = np.clip(road["v"] * (1 + road["sigma"] * extra.normal(len(as_))), 0.5 * road["v"], 1.5 * road["v"])
                us = extra.uniform(len(as_) * (n - 1)).reshape(len(as_), n - 1)
                xs = extra.normal(len(as_) * (n - 1)).reshape(len(as_), n - 1)
                side.append((as_, vs, us, xs))
            dirs.append(dict(a0=a0, v0=v0, u=u, x=x, side=side))
        out.append(dirs)
    return out


# ---------------------------------------------------------------- eine Richtung simulieren
def run_direction(dd: dict, dist: np.ndarray, phi: np.ndarray, road: dict, world: int):
    """Eine Richtung (Kreuzungen in Fahrtreihenfolge; dist und phi sind schon für diese Richtung geordnet).
    Rückgabe: Summe der Wartezeiten, Zahl der Durchfahrten und Zahl der Halte je (Kreuzung, Klasse)."""
    n = len(phi)
    cyc, g = road["C"], road["g"]
    sumw, cnt, stops = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    a, v = dd["a0"].copy(), dd["v0"].copy()
    cls = np.zeros(len(a), dtype=int)
    u_cur, x_cur = dd["u"].copy(), dd["x"].copy()
    slink = road["slink"] if world == 2 else 0.0
    for k in range(n):
        order = np.argsort(a, kind="stable")
        a, v, cls, u_cur, x_cur = a[order], v[order], cls[order], u_cur[order], x_cur[order]
        dep = serve(a, cyc, phi[k], g)
        w = dep - a
        m = a >= C.ROAD_WARM
        for c in (0, 1):
            mm = m & (cls == c)
            sumw[k, c] += w[mm].sum()
            cnt[k, c] += mm.sum()
            stops[k, c] += (w[mm] > C.ROAD_STOP).sum()
        if k == n - 1:
            break
        keep = np.ones(len(a), bool) if world == 0 else u_cur[:, k] >= road["rho"]
        speed = np.maximum(v * (1 + slink * x_cur[:, k]), 0.3 * v)
        a_next = dep + dist[k] / speed
        a, v, cls, u_cur, x_cur = a_next[keep], v[keep], cls[keep], u_cur[keep], x_cur[keep]
        if world >= 1:
            as_, vs, us, xs = dd["side"][k]
            if len(as_):
                dep_s = serve(as_, cyc, phi[k] + g + 4.0, cyc - g - C.ROAD_LOSS)
                sp = np.maximum(vs * (1 + slink * xs[:, k]), 0.3 * vs)
                a = np.concatenate([a, dep_s + dist[k] / sp])
                v = np.concatenate([v, vs])
                cls = np.concatenate([cls, np.ones(len(as_), dtype=int)])
                u_cur = np.concatenate([u_cur, us])
                x_cur = np.concatenate([x_cur, xs])
    return sumw, cnt, stops


def evaluate(phi: np.ndarray, road: dict, streams: list[list[dict]], world: int, detail: bool = False):
    """Je Lauf: mittlere Wartezeit je Durchfahrt (s) und Halte je Durchfahrt; mit `detail` zusätzlich die Summen je (Richtung, Kreuzung, Klasse)."""
    dist = np.array(road["D"])
    delays, stops_share = [], []
    acc = None
    for dirs in streams:
        sw, cn, st = (np.zeros((2, road["n"], 2)) for _ in range(3))
        for d in range(2):
            if d == 0:
                sw[d], cn[d], st[d] = run_direction(dirs[d], dist, phi, road, world)
            else:
                sw[d], cn[d], st[d] = run_direction(dirs[d], dist[::-1], phi[::-1], road, world)
        delays.append(sw.sum() / cn.sum())
        stops_share.append(st.sum() / cn.sum())
        if detail:
            acc = (sw, cn, st) if acc is None else (acc[0] + sw, acc[1] + cn, acc[2] + st)
    return (delays, stops_share, acc) if detail else (delays, stops_share)


# ---------------------------------------------------------------- Versatz-Regeln (die Gegner)
def travel_offsets(dist, speed: float, cycle: float) -> np.ndarray:
    """Fahrzeit-Regel: Versatz gleich Fahrzeit vom ersten Signal bis zur Kreuzung, modulo Zykluszeit (die Welle läuft mit der Geschwindigkeit `speed`)."""
    t = np.concatenate([[0.0], np.cumsum(np.asarray(dist) / speed)])
    return np.mod(t, cycle)


def simultaneous(n: int) -> np.ndarray:
    """Simultan: alle Kreuzungen schalten gleichzeitig."""
    return np.zeros(n)


def alternating(n: int, cycle: float) -> np.ndarray:
    """Alternierend: jede zweite Kreuzung um eine halbe Zykluszeit versetzt."""
    return np.array([(k % 2) * cycle / 2 for k in range(n)])


def random_offsets(road: dict, tag: int, draw: int) -> np.ndarray:
    """Ein zufälliger Versatz-Satz (die erste Kreuzung bei 0): reproduzierbar je (Straße, Marke, Ziehung)."""
    u = Stream(stream_seed(road["seed"], tag, draw)).uniform(road["n"] - 1)
    return np.concatenate([[0.0], u * road["C"]])


def tune_travel_time(road: dict, cal: list, world: int) -> tuple[np.ndarray, tuple[int, float]]:
    """Fahrzeit-Regel abgestimmt: Richtung (0 oder 1) und Geschwindigkeitsfaktor aus SPEED_FACTORS, gewählt auf den Kalibrier-Läufen (kleinste mittlere Wartezeit)."""
    best = (np.inf, None, None)
    for direction in (0, 1):
        for vf in C.SPEED_FACTORS:
            t = np.concatenate([[0.0], np.cumsum(np.array(road["D"]) / (road["v"] * vf))])
            phi = np.mod(t if direction == 0 else -t, road["C"])
            score = float(np.mean(evaluate(phi, road, cal, world)[0]))
            if score < best[0]:
                best = (score, phi, (direction, vf))
    return best[1], best[2]


def random_search(road: dict, cal: list, world: int, draws: int = C.N_SEARCH) -> np.ndarray:
    """Zufallssuche: der beste von `draws` zufälligen Versatz-Sätzen auf den Kalibrier-Läufen (so viele Auswertungen wie die Abstimmung der Fahrzeit-Regel braucht, etwa 40)."""
    best = (np.inf, None)
    for k in range(draws):
        phi = random_offsets(road, 9203, k)
        score = float(np.mean(evaluate(phi, road, cal, world)[0]))
        if score < best[0]:
            best = (score, phi)
    return best[1]


def random_mean(phi_sets: list[np.ndarray], road: dict, ev: list, world: int) -> dict:
    """Zufall-Mittel: Mittel über viele zufällige Versatz-Sätze auf den Mess-Läufen (der Bezug aller Prozentzahlen der Reiters)."""
    w, s, sw, cn, st = [], [], 0, 0, 0
    for phi in phi_sets:
        d, sh, acc = evaluate(phi, road, ev, world, detail=True)
        w.append(d)
        s.append(sh)
        sw, cn, st = sw + acc[0], cn + acc[1], st + acc[2]
    k = len(phi_sets)
    return dict(delay=np.mean(w, axis=0), stops=np.mean(s, axis=0), sw=sw / k, cn=cn / k, st=st / k)


def band_interval(phi: np.ndarray, dist, speed: float, cycle: float, g: float, direction: int = 0, grid: int = 4000) -> tuple[float, float]:
    """Bandbreite, unabhängig vom MILP gemessen: größtes Intervall der Startzeit (Raster 1/4000 Zyklus), für das ein Fahrzeug mit `speed` alle Kreuzungen im Grünfenster
    erreicht. Rückgabe (Beginn, Breite) in s (Beginn bezogen auf die Abfahrt an der ersten Kreuzung der Richtung)."""
    t = np.concatenate([[0.0], np.cumsum(np.asarray(dist) / speed)])
    ts = np.linspace(0.0, cycle, grid, endpoint=False)
    ok = np.ones(grid, bool)
    for i in range(len(phi)):
        arr = ts + (t[i] if direction == 0 else (t[-1] - t[i]))
        ok &= np.mod(arr - phi[i], cycle) <= g + 1e-9
    if ok.all():
        return 0.0, cycle
    best, best_end, cur = 0, 0, 0
    flags = np.concatenate([ok, ok])
    for idx, b in enumerate(flags):
        cur = cur + 1 if b else 0
        if cur > best:
            best, best_end = cur, idx
    best = min(best, grid)
    start = ((best_end - best + 1) % grid) * cycle / grid
    return start, best * cycle / grid
