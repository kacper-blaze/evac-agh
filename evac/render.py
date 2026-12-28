"""Wideo MP4 z przebiegu symulacji (OpenCV + ffmpeg; zapas: GIF).

Tło (mapa i nieruchome części panelu) powstaje raz, przez `stats.draw_map` z ciemnym motywem. Każda klatka to
kopia tła, na której OpenCV rysuje dym, bramy, ludzi i wartości w panelu. Kolory są w kolejności RGB.
Wymiary w układzie podane są dla wysokości 1080 px i skalowane przez `u`.
"""
from __future__ import annotations

import os
import subprocess
import time
from functools import lru_cache

import numpy as np

MAP_DARK = {
    "terrain": "#1d2a2b", "tunnel_edge": "#4a5a60", "path": "#2e3b3f", "boundary": "#6d7f88", "boundary_lw": 1.4,
    "court": "#24443f", "gym": "#2b3a3b", "surface": "#2b3a3b", "edge": "#3c4c50", "crown": "#3f7a4c",
    "crown_alpha": 0.28, "toi": "#3f6fb0", "bench": "#6b5238", "trunk": "#5d4a34", "obstacle": "#55636a",
    "hedge": "#3f7a4c", "fence": "#c9b27a", "grill": "#20262a", "grill_edge": "#a5673a", "barrier": "#c9b27a",
}
BG, PANEL, TILE, GRID = (15, 20, 24), (21, 28, 33), (30, 39, 45), (52, 64, 72)
TXT, DIM = (236, 241, 244), (146, 160, 169)
OPEN, CLOSED = (74, 210, 130), (240, 84, 84)
UNAWARE, GAWK, INJURED, FALLEN = (142, 152, 160), (86, 160, 255), (255, 146, 43), (255, 255, 255)
EVENT, SMOKE, CURVE = (255, 120, 50), (196, 200, 204), (72, 196, 214)
PANIC = [(0.0, (52, 205, 196)), (0.5, (250, 210, 70)), (1.0, (250, 62, 70))]      # spokój -> panika
SMOKE_ALPHA = 0.62
MIN_DOT_PX = 2.3


def require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Wideo wymaga OpenCV: pip install opencv-python-headless "
                           "(albo uruchom bez wideo: --no-video).") from exc
    return cv2


def _get_ffmpeg():
    import shutil
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ------------------------------------------------------------------------------------------- tekst
@lru_cache(maxsize=16)
def _font(px, bold):
    import matplotlib
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"      # ma polskie znaki i cyfry równej szerokości
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), px)


@lru_cache(maxsize=4096)
def _text_mask(text, px, bold):
    from PIL import Image, ImageDraw
    f = _font(px, bold)
    asc, desc = f.getmetrics()
    im = Image.new("L", (max(1, int(np.ceil(f.getlength(text)))), asc + desc))
    ImageDraw.Draw(im).text((0, 0), text, font=f, fill=255)
    return np.asarray(im)


def _blend(img, x, y, mask, color):
    """Nakłada kolor z maską krycia (uint8); część poza obrazem jest obcinana."""
    x, y = int(round(x)), int(round(y))
    h, w = mask.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.int32)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi + (np.asarray(color, dtype=np.int32) - roi) * a // 255).astype(np.uint8)


def _text(img, text, x, y, px, color=TXT, bold=False, ha="left"):
    """Tekst z pionowym środkiem w `y`. Zwraca szerokość w pikselach."""
    m = _text_mask(str(text), max(5, int(round(px))), bold)
    w = m.shape[1]
    _blend(img, x - {"left": 0, "center": w / 2, "right": w}[ha], y - m.shape[0] / 2, m, color)
    return w


def _text_out(img, text, x, y, px, color, bold=False, ha="left"):
    """Tekst z ciemną obwódką, czytelny na mapie."""
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _text(img, text, x + dx, y + dy, px, BG, bold, ha)
    _text(img, text, x, y, px, color, bold, ha)


def _fit(text, px, bold, width):
    """Skraca tekst, żeby zmieścił się w `width` pikselach."""
    f = _font(max(5, int(round(px))), bold)
    if f.getlength(text) <= width:
        return text
    while text and f.getlength(text + "…") > width:
        text = text[:-1]
    return text.rstrip() + "…"


def _panic_lut():
    v = np.linspace(0, 1, 256)
    pos = [p for p, _ in PANIC]
    return np.column_stack([np.interp(v, pos, [c[i] for _, c in PANIC]) for i in range(3)]).round().astype(int)


def _nice_step(span, n):
    for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 3600):
        if span / s <= n:
            return s
    return span / n


class _Renderer:
    def __init__(self, res, frames, height):
        self.cv2 = require_cv2()
        self.res, self.frames, self.sc, self.A = res, frames, res.scene, res.agents
        self.H = max(2, int(height) // 2 * 2)
        self.W = int(round(self.H * 16 / 9 / 2)) * 2
        self.u = self.H / 1080.0
        self.staged = str(res.cfg.alarm.mode) == "staged"
        self.dose = str(res.cfg.injury.mode) == "dose"
        self.lut_arr = _panic_lut()
        self.lut = [tuple(int(v) for v in c) for c in self.lut_arr]
        self.t = np.array([f["t"] for f in frames], dtype=float)
        self.n_out = np.array([int((f["state"] == 2).sum()) for f in frames])
        self.ev = list(res.events_obj.all) if res.events_obj is not None else []
        self.exit_times = [np.sort(self.A.t_exit[self.A.exit_k == k]) for k in range(len(self.sc.exits))]
        self._setup_view()
        self.bg = np.empty((self.H, self.W, 3), np.uint8)
        self.bg[:] = BG
        self.bg[:, :self.map_w] = self._map_image()
        self._scale_bar()
        self._setup_panel()
        self.rad = np.maximum(self.A.r * self.scale, MIN_DOT_PX * self.u)
        k = int(np.ceil(self.rad.max() + 1)) if len(self.rad) else 1
        self.small = k <= 8                              # małe kropki rysujemy razem, z dokładnym kryciem pikseli
        self.win = np.arange(-k, k + 1)
        self.rad16 = np.round(self.rad * 16).astype(int).tolist()

    # ------------------------------------------------------------------------------ mapa
    def _setup_view(self):
        sc, u = self.sc, self.u
        x0, y0, x1, y1 = sc.bounds
        pts = [np.asarray(k["linia"], dtype=float) for k in getattr(sc, "data", {}).get("kontury", [])]
        pts += [np.array([e.a, e.b], dtype=float) for e in sc.exits]
        P = np.vstack(pts + [np.array([[x0, y0], [x1, y1]], dtype=float)])
        (x0, y0), (x1, y1) = P.min(axis=0), P.max(axis=0)
        side, top, bottom = 100 * u, 34 * u, 48 * u      # boki: miejsce na podpisy bram
        self.scale = min((self.H - top - bottom) / (y1 - y0), (1100 * u - 2 * side) / (x1 - x0))      # px na metr
        self.map_w = int(np.ceil((x1 - x0) * self.scale + 2 * side))
        self.X0 = (x0 + x1) / 2 - self.map_w / 2 / self.scale
        self.Y1 = (y0 + y1) / 2 + (top + (self.H - top - bottom) / 2) / self.scale      # y na górnej krawędzi

    def _px(self, x, y):
        return (x - self.X0) * self.scale, (self.Y1 - y) * self.scale

    def _pt16(self, xy):
        x, y = self._px(float(xy[0]), float(xy[1]))
        return int(round((x - 0.5) * 16)), int(round((y - 0.5) * 16))

    def _map_image(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from .stats import draw_map
        dpi = 100 * self.u
        fig = Figure(figsize=((self.map_w + 0.01) / dpi, (self.H + 0.01) / dpi), dpi=dpi)
        canvas = FigureCanvasAgg(fig)
        fig.patch.set_facecolor(tuple(c / 255 for c in BG))
        ax = fig.add_axes([0, 0, 1, 1])
        draw_map(ax, self.sc, self.res.cfg, draw_exits=False, legend=False, theme=MAP_DARK, labels=False,
                 points_per_m=self.scale * 72 / dpi)
        ax.set_axis_off()
        ax.set_title("", loc="left")
        ax.set_aspect("auto")
        ax.set_xlim(self.X0, self.X0 + self.map_w / self.scale)
        ax.set_ylim(self.Y1 - self.H / self.scale, self.Y1)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:self.H, :self.map_w, :3]

    def _scale_bar(self):
        cv2, u = self.cv2, self.u
        m = max([v for v in (0.5, 1, 2, 5, 10, 20, 50, 100) if v * self.scale <= 130 * u], default=0.5)
        x1, y = self.map_w - 24 * u, self.H - 18 * u
        x0 = x1 - m * self.scale
        th = max(1, round(2 * u))
        cv2.line(self.bg, (round(x0), round(y)), (round(x1), round(y)), DIM, th)
        for x in (x0, x1):
            cv2.line(self.bg, (round(x), round(y - 4 * u)), (round(x), round(y + 4 * u)), DIM, th)
        _text(self.bg, f"{m:g} m".replace(".", ","), x0 - 8 * u, y, 14 * u, DIM, ha="right")
        # strzałka północy
        nx, ny = 30 * u, self.H - 40 * u
        cv2.arrowedLine(self.bg, (round(nx), round(ny + 26 * u)), (round(nx), round(ny)), DIM, th, cv2.LINE_AA,
                        tipLength=0.35)
        _text(self.bg, "N", nx + 10 * u, ny + 14 * u, 14 * u, DIM, bold=True)

    # ------------------------------------------------------------------------------ panel (część stała)
    def _rect(self, img, x, y, w, h, color):
        self.cv2.rectangle(img, (round(x), round(y)), (round(x + w) - 1, round(y + h) - 1), color, -1)

    def _setup_panel(self):
        u, bg, cfg, A = self.u, self.bg, self.res.cfg, self.A
        self._rect(bg, self.map_w, 0, self.W - self.map_w, self.H, PANEL)
        self.px, self.pw = self.map_w + 40 * u, self.W - self.map_w - 80 * u
        px, pw = self.px, self.pw
        _text(bg, "Symulacja ewakuacji", px, 46 * u, 30 * u, TXT, bold=True)
        name = str(getattr(self.sc, "data", {}).get("nazwa", "")).replace(" – obszar symulacji", "")
        sub = [name, f"{A.n} osób"]
        if cfg.variant:
            sub.append(f"wariant: {str(cfg.variant).replace('_', ' + ')}")
        labels = [e["label"] for e in self.ev]
        if self.res.events_obj is not None:
            labels += [e["label"] for e in self.res.events_obj.storms]
        if labels:
            sub.append("zdarzenie: " + ", ".join(dict.fromkeys(labels)))
        _text(bg, _fit("  ·  ".join(s for s in sub if s), 17 * u, False, pw), px, 84 * u, 17 * u, DIM)

        # zegar i liczba ewakuowanych
        self.x_ev = px + 330 * u
        _text(bg, "czas od " + ("zdarzenia" if self.staged else "alarmu"), px, 134 * u, 15 * u, DIM)
        _text(bg, "ewakuowani", self.x_ev, 134 * u, 15 * u, DIM)
        self._rect(bg, self.x_ev, 222 * u, px + pw - self.x_ev, 10 * u, GRID)

        # kafelki: licznik + znak używany na mapie (zastępują legendę)
        tiles = [("w ruchu", "dot", self.lut[0], "moving")]
        tiles.append(("nieświadomi", "dot", UNAWARE, "unaware") if self.staged else ("stoją", "dot", self.lut[0], "idle"))
        if (A.typ == 3).any() or A.returner.any():
            tiles.append(("gapie, wracający", "ring", GAWK, "gawk"))
        tiles.append(("leżący", "cross", FALLEN, "fallen"))
        if self.dose:
            tiles += [("lekko ranni", "ring", INJURED, "light"), ("ciężko ranni", None, None, "severe")]
        gap = 12 * u
        w = (pw - gap * (len(tiles) - 1)) / len(tiles)
        self.tiles = []
        for i, (label, mark, color, key) in enumerate(tiles):
            x = px + i * (w + gap)
            self._rect(bg, x, 262 * u, w, 92 * u, TILE)
            cx, cy, lx = x + 20 * u, 286 * u, x + 14 * u
            if mark:
                self._mark(bg, mark, cx, cy, 5 * u, color)
                lx = x + 34 * u
            _text(bg, _fit(label, 14 * u, False, x + w - lx - 4 * u), lx, cy, 14 * u, DIM)
            self.tiles.append((key, x + 14 * u, 326 * u))

        self._setup_chart(px, 414 * u, pw, 266 * u)

        # bramy
        _text(bg, "Osoby, które wyszły przez bramę", px, 744 * u, 17 * u, TXT, bold=True)
        K = len(self.sc.exits)
        self.row_h = min(31 * u, 246 * u / max(K, 1))
        self.gate_y = [768 * u + (k + 0.5) * self.row_h for k in range(K)]
        self.gate_max = max([len(t) for t in self.exit_times] + [1])
        self.bar_x, self.bar_w = px + 62 * u, pw - 62 * u - 190 * u
        for k, e in enumerate(self.sc.exits):
            _text(bg, e.id, px, self.gate_y[k], min(16 * u, self.row_h * 0.6), TXT, bold=True)
            self._rect(bg, self.bar_x, self.gate_y[k] - self.row_h * 0.3, self.bar_w, self.row_h * 0.6, TILE)

        # skala paniki i dym
        y = 1046 * u
        x = px + _text(bg, "poziom paniki:  spokój", px, y, 14 * u, DIM) + 10 * u
        g = np.repeat(np.array(self.lut, np.uint8)[None], max(1, round(12 * u)), axis=0)
        g = self.cv2.resize(g, (round(200 * u), g.shape[0]))
        gy = round(y - g.shape[0] / 2)
        bg[gy:gy + g.shape[0], round(x):round(x) + g.shape[1]] = g
        x += g.shape[1] + 10 * u
        x += _text(bg, "panika", x, y, 14 * u, DIM) + 40 * u
        if "smoke" in self.frames[0]:
            self._rect(bg, x, y - 6 * u, 22 * u, 12 * u, tuple(int(c * 0.7) for c in SMOKE))
            _text(bg, "dym", x + 30 * u, y, 14 * u, DIM)

    def _setup_chart(self, x, y, w, h):
        """Wykres gotowy w całości; klatka odsłania tylko kolumny do bieżącej chwili."""
        cv2, u, bg = self.cv2, self.u, self.bg
        _text(bg, "Ewakuowani w czasie [s]", x, y - 24 * u, 17 * u, TXT, bold=True)
        left = 56 * u
        cx, cy, cw, ch = round(x + left), round(y), round(w - left), round(h)
        t0, t1 = float(self.t[0]), max(float(self.t[-1]), float(self.t[0]) + 1e-6)
        for pct in (0, 25, 50, 75, 100):
            yy = round(cy + ch * (1 - pct / 100))
            cv2.line(bg, (cx, yy), (cx + cw, yy), GRID, 1)
            _text(bg, f"{pct}%", cx - 10 * u, yy, 13 * u, DIM, ha="right")
        step = _nice_step(t1 - t0, 9)
        for tick in np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step):
            tick = 0.0 if abs(tick) < 1e-9 else tick
            xx = cx + (tick - t0) / (t1 - t0) * cw
            _text(bg, f"{tick:.1f}".replace(".", ",") if step < 1 else f"{tick:.0f}", min(xx, cx + cw - 12 * u),
                  cy + ch + 16 * u, 13 * u, DIM, ha="center")
        if t0 < 0 < t1:
            xx = round(cx - t0 / (t1 - t0) * cw)
            cv2.line(bg, (xx, cy), (xx, cy + ch), EVENT, 1)
        full = bg[cy:cy + ch + 1, cx:cx + cw + 1].copy()
        fx = np.clip((self.t - t0) / (t1 - t0) * cw, 0, cw)
        fy = ch * (1 - self.n_out / max(self.A.n, 1))
        line = np.column_stack((fx, fy))
        area = full.copy()
        cv2.fillPoly(area, [np.round(np.vstack((line, [[cw, ch], [0, ch]]))).astype(np.int32)], CURVE)
        full = cv2.addWeighted(area, 0.22, full, 0.78, 0)
        cv2.polylines(full, [np.round(line * 16).astype(np.int32)], False, CURVE, max(1, round(2.5 * u)), cv2.LINE_AA, 4)
        self.chart = (cx, cy, cw, ch, t0, t1, full)

    def _mark(self, img, kind, x, y, r, color):
        cv2 = self.cv2
        c, r16 = (int(round(x * 16)), int(round(y * 16))), int(round(r * 16))
        th = max(1, round(1.5 * self.u))
        if kind == "dot":
            cv2.circle(img, c, r16, color, -1, cv2.LINE_AA, 4)
        elif kind == "ring":
            cv2.circle(img, c, r16, color, th, cv2.LINE_AA, 4)
        else:
            for s in (-1, 1):
                cv2.line(img, (c[0] - r16, c[1] - s * r16), (c[0] + r16, c[1] + s * r16), color, th, cv2.LINE_AA, 4)

    # ------------------------------------------------------------------------------ klatka
    def _smoke(self, img, s):
        ys, xs = np.flatnonzero(s.any(axis=1)), np.flatnonzero(s.any(axis=0))
        if not len(ys):
            return
        cv2, k = self.cv2, float(self.res.cfg.grid.smoke_cell_m) * self.scale
        ox, oy = self._px(self.sc.x0, self.sc.y0)      # lewy dolny róg siatki dymu
        x0, x1 = max(0, int(ox + (xs[0] - 1) * k)), min(self.map_w, int(ox + (xs[-1] + 2) * k) + 1)
        y0, y1 = max(0, int(oy - (ys[-1] + 2) * k)), min(self.H, int(oy - (ys[0] - 1) * k) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        M = np.array([[k, 0, ox + 0.5 * k - x0], [0, -k, oy - 0.5 * k - y0]], dtype=np.float64)
        a = cv2.warpAffine(s, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = cv2.merge([cv2.convertScaleAbs(a, alpha=SMOKE_ALPHA)] * 3)
        roi = img[y0:y1, x0:x1]
        fog = np.empty_like(roi)
        fog[:] = SMOKE
        roi[:] = cv2.add(cv2.multiply(roi, cv2.bitwise_not(a), scale=1 / 255), cv2.multiply(fog, a, scale=1 / 255))

    def _zones(self, img, zones):
        cv2, u = self.cv2, self.u
        packages = [e for e in self.ev if e["type"] == "package"]
        for e, R in zip(packages, zones):
            if R <= 0:
                continue
            c, r16 = self._pt16(e["xy"]), int(round(R * self.scale * 16))
            m = img[:, :self.map_w]
            over = m.copy()
            cv2.circle(over, c, r16, CLOSED, -1, cv2.LINE_AA, 4)
            m[:] = cv2.addWeighted(over, 0.16, m, 0.84, 0)
            cv2.circle(m, c, r16, CLOSED, max(1, round(1.5 * u)), cv2.LINE_AA, 4)

    def _event_marks(self, img, t):
        cv2, u = self.cv2, self.u
        for e in self.ev:
            if t < e["t"]:
                continue
            x, y = self._px(*(float(v) for v in e["xy"]))
            r = 9 * u
            d = np.round(np.array([[x, y - r], [x + r, y], [x, y + r], [x - r, y]])).astype(np.int32)
            cv2.fillPoly(img, [d], EVENT, cv2.LINE_AA)
            cv2.polylines(img, [d], True, (255, 255, 255), max(1, round(1.5 * u)), cv2.LINE_AA)
            _text_out(img, e["label"], x, y - 21 * u, 15 * u, EVENT, bold=True, ha="center")

    def _gates(self, img, opened, labels):
        cv2, u = self.cv2, self.u
        for k, e in enumerate(self.sc.exits):
            color = OPEN if opened[k] else CLOSED
            if not labels:
                cv2.line(img, self._pt16(e.a), self._pt16(e.b), color, max(2, round(6 * u)), cv2.LINE_AA, 4)
                continue
            x, y = self._px(*(float(v) for v in e.center))
            nx, ny = float(e.n[0]), -float(e.n[1])
            ha = "left" if nx > 0.5 else "right" if nx < -0.5 else "center"
            x, y = x + 13 * u * nx, y + (13 if ha != "center" else 22) * u * ny
            _text_out(img, e.id, x, y, 17 * u, color, bold=True, ha=ha)
            if not opened[k]:
                _text_out(img, "zamknięta", x, y + (17 if ny >= -0.5 else -17) * u, 13 * u, color, ha=ha)

    def _dots(self, img, idx, X, Y, colors):
        """Kropki wygładzone wg pokrycia pikseli (cv2.circle przy promieniu 2 px daje romby).
        Na wspólnym pikselu wygrywa kropka o większym pokryciu, więc stłoczone osoby się nie zlewają."""
        if not len(idx):
            return
        x, y = X[idx] / 16, Y[idx] / 16
        px = np.floor(x + 0.5).astype(int)[:, None] + self.win
        py = np.floor(y + 0.5).astype(int)[:, None] + self.win
        d2 = (px - x[:, None])[:, None, :] ** 2 + (py - y[:, None])[:, :, None] ** 2
        a = np.clip(self.rad[idx][:, None, None] + 0.5 - np.sqrt(d2), 0, 1)
        n, j, i = np.nonzero(a)
        a, qx, qy = np.round(a[n, j, i] * 255).astype(np.uint8), px[n, i], py[n, j]
        ok = (qx >= 0) & (qx < self.map_w) & (qy >= 0) & (qy < self.H)
        n, a, q = n[ok], a[ok], qy[ok] * self.W + qx[ok]
        order = np.argsort(a, kind="stable")
        n, q, w = n[order], q[order], a[order, None].astype(np.int32)
        flat = img.reshape(-1, 3)
        base = flat[q].astype(np.int32)
        flat[q] = (base + (colors[n] - base) * w // 255).astype(np.uint8)

    def _people(self, img, f, x, y):
        cv2 = self.cv2
        st = f["state"]
        X = np.round((x - self.X0) * self.scale * 16 - 8).astype(int)
        Y = np.round((self.Y1 - y) * self.scale * 16 - 8).astype(int)
        unaware = (f["aw"] == 0) & (st == 0) & self.staged
        rad, aa = self.rad16, cv2.LINE_AA
        col = self.lut_arr[f["p"]]
        col[unaware] = UNAWARE
        up = np.flatnonzero((st != 2) & (st != 3))
        if self.small:
            self._dots(img, up, X, Y, col[up])
        else:
            for i in up.tolist():
                cv2.circle(img, (int(X[i]), int(Y[i])), rad[i], col[i].tolist(), -1, aa, 4)
        extra = int(round(2.2 * self.u * 16))
        th = max(1, round(1.2 * self.u))
        for mask, color in (((f["gawk"] & (st == 0)), GAWK), (((f["inj"] == 1) & (st != 2) & (st != 3)), INJURED)):
            for i in np.flatnonzero(mask).tolist():
                cv2.circle(img, (int(X[i]), int(Y[i])), rad[i] + extra, color, th, aa, 4)
        for i in np.flatnonzero(st == 3).tolist():
            self._mark(img, "cross", X[i] / 16, Y[i] / 16, self.rad[i] + 1.5 * self.u, FALLEN)

    def _panel(self, img, f, t, n_out):
        u, st, N = self.u, f["state"], self.A.n
        a = abs(t)
        if self.t[-1] < 60:
            clock = f"{a:.1f}".replace(".", ",") + " s"
        else:
            clock = f"{int(a + 1e-6) // 60:02d}:{int(a + 1e-6) % 60:02d}"
        _text(img, ("−" if t < -0.05 else "+") + clock, self.px, 184 * u, 56 * u, TXT, bold=True)
        w = _text(img, n_out, self.x_ev, 184 * u, 56 * u, CURVE, bold=True)
        _text(img, f"z {N}  ({100 * n_out / max(N, 1):.0f}%)", self.x_ev + w + 14 * u, 194 * u, 22 * u, DIM)
        full = self.px + self.pw - self.x_ev
        if n_out:
            self._rect(img, self.x_ev, 222 * u, max(1.0, full * n_out / N), 10 * u, CURVE)

        val = {"moving": st == 1, "idle": st == 0, "unaware": (f["aw"] == 0) & (st == 0), "gawk": f["gawk"] & (st == 0),
               "fallen": st == 3, "light": f["inj"] == 1, "severe": f["inj"] == 2}
        for key, x, y in self.tiles:
            _text(img, int(val[key].sum()), x, y, 30 * u, TXT, bold=True)

        cx, cy, cw, ch, t0, t1, chart = self.chart
        c = int(np.clip(round((t - t0) / (t1 - t0) * cw), 0, cw)) + 1
        img[cy:cy + ch + 1, cx:cx + c] = chart[:, :c]
        self.cv2.line(img, (cx + c - 1, cy), (cx + c - 1, cy + ch), DIM, 1)

        for k, y in enumerate(self.gate_y):
            n = int(np.searchsorted(self.exit_times[k], f["t"], side="left"))
            op = bool(f["open"][k])
            if n:
                self._rect(img, self.bar_x, y - self.row_h * 0.3, max(1.0, self.bar_w * n / self.gate_max),
                           self.row_h * 0.6, OPEN if op else CLOSED)
            size = min(16 * u, self.row_h * 0.6)
            _text(img, n, self.bar_x + self.bar_w + 72 * u, y, size, TXT, bold=True, ha="right")
            if not op:
                _text(img, "zamknięta", self.bar_x + self.bar_w + 90 * u, y, size * 0.9, CLOSED)

    def draw(self, i, frac=0.0):
        """Klatka między zapisanymi `i` oraz `i + 1`; stany i liczniki pochodzą z klatki `i`."""
        f = self.frames[i]
        x, y, t = f["x"], f["y"], float(f["t"])
        smoke, zones = f.get("smoke"), f.get("zones", [])
        if frac > 0:
            g = self.frames[i + 1]
            dt = float(g["t"]) - t
            dx, dy = g["x"] - x, g["y"] - y
            ok = np.hypot(dx, dy) <= 4.0 * dt + 0.3      # większy skok = przesunięcie ze ściany, nie ruch
            x, y, t = x + dx * ok * frac, y + dy * ok * frac, t + dt * frac
            zones = [a + (b - a) * frac if a > 0 else a for a, b in zip(zones, g.get("zones", []))]
            if smoke is not None and (smoke.any() or g["smoke"].any()):
                smoke = self.cv2.addWeighted(smoke, 1 - frac, g["smoke"], frac, 0)
        img = self.bg.copy()
        if smoke is not None:
            self._smoke(img, smoke)
        self._zones(img, zones)
        opened = f["open"]
        self._gates(img, opened, labels=False)
        self._people(img, f, x, y)
        self._gates(img, opened, labels=True)
        self._event_marks(img, t)
        self._panel(img, f, t, int(self.n_out[i]))
        return img


def _write_mp4(images, path, size, fps, ffmpeg):
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for im in images:
            proc.stdin.write(im)
    except OSError:
        pass      # ffmpeg zakończył się wcześniej; powód jest w stderr
    except BaseException:
        proc.kill()
        proc.communicate()
        raise
    _, err = proc.communicate()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg zakończył się błędem {proc.returncode}: {err.decode(errors='replace').strip()}")


def _write_gif(images, path, fps):
    from PIL import Image
    pil = (Image.fromarray(im).resize((im.shape[1] // 2, im.shape[0] // 2)) for im in images)
    next(pil).save(path, save_all=True, append_images=pil, duration=1000 / fps, loop=0)


def render_video(res, path: str, fps: int = 10, max_frames: int | None = None, height: int = 1080,
                 progress_every: int = 100, interpolate: int = 1):
    """Zapisuje wideo 16:9 i zwraca ścieżkę. `fps` to liczba ZAPISANYCH klatek na sekundę filmu; przy
    `interpolate` = k między sąsiednie klatki trafia k-1 pośrednich, a plik ma fps * k (tempo bez zmian)."""
    if progress_every < 1:
        raise ValueError("progress_every musi być większe od zera")
    if interpolate < 1:
        raise ValueError("interpolate musi być większe od zera")
    started = time.perf_counter()
    frames = res.frames
    if max_frames and len(frames) > max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames).astype(int)]
    total = (len(frames) - 1) * interpolate + 1
    print(f"Renderowanie: {total} klatek (raport co {progress_every})", flush=True)
    r = _Renderer(res, frames, height)

    def images():
        for n in range(total):
            yield r.draw(n // interpolate, (n % interpolate) / interpolate)
            if (n + 1) % progress_every == 0 or n + 1 == total:
                print(f"Render: {n + 1}/{total} klatek, {time.perf_counter() - started:.1f} s", flush=True)

    ffmpeg = _get_ffmpeg()
    if ffmpeg:
        out = path
        _write_mp4(images(), out, (r.W, r.H), fps * interpolate, ffmpeg)
    else:
        out = path.rsplit(".", 1)[0] + ".gif"
        _write_gif(images(), out, fps * interpolate)
    print(f"Renderowanie zakończone w {time.perf_counter() - started:.1f} s: {out}", flush=True)
    return out
