"""Zdarzenia: ogólna lista `events:` z YAML-a (typ, czas, pozycja, parametry).

Typy:
  fire        pożar: źródło dymu (parametry dymu w sekcji `hazard`)
  bang        huk / petarda: fala paniki bez dymu
  package     podejrzany pakunek: strefa wykluczenia rosnąca z czasem
  gate_block  blokada bramy w trakcie (odpowiednik exits.close_at_s)
  pa_failure  awaria nagłośnienia: brak komunikatu globalnego (informacja tylko "pocztą pantoflową")
  storm       nagła burza: wszyscy od razu szukają schronienia - śpieszą się (`hurry`) i wolą zadaszone
              przejścia przez budynki (`shelter_bonus_m`); docelowy stan SHELTERED
  explosion   abstrakcyjna strefa wykluczenia, impuls paniki i poszkodowani
  gas         osobna chmura o wolniejszym zaniku przy ziemi
  collapse    fizyczna blokada części terenu i poszkodowani
  crowd       początkowe skupisko przy umownym miejscu sceny, bez zagrożenia
  spill       rozlany i podpalony alkohol (np. butelka zrzucona z okna): płonąca kałuża rośnie do `r_max_m`
              i gaśnie po `burnout_s`; krótki impuls paniki przy zapłonie, poparzeni w kałuży
  firecrackers seria petard / fajerwerków: `count` huków w czasie `duration_s` w promieniu `spread_m`
              od miejsca; każdy huk to `bang` (mniejsza panika), z prawdopodobieństwem `casualty_prob` raniący
  vehicle     pojazd w ruchu (np. koparka): ruchoma strefa, która jedzie z `from` do `to` (przez `via`)
              po terenie dostępnym; potrąca osoby na drodze, wzbudza panikę i zauważenie w `notice_radius_m`

Parametry wspólne: `count: N` powiela zdarzenie (osobne losowanie miejsca; `at: grill` - różne grille),
`t_spread_s` rozrzuca czasy powielonych zdarzeń.

Pozycja: `xy: [x, y]` albo `at: grill` (losowy grill z mapy) / `at: random` (losowy punkt części aktywnej,
opcjonalnie `region: [xmin, xmax, ymin, ymax]`) / `at: [[x, y], [x, y], ...]` (losowo z listy miejsc) /
`at: prev` (miejsce poprzedniego zdarzenia z listy).
Losowanie zależy od ziarna (`seed`), więc seria ziaren daje różne miejsca zdarzenia.

Pusta lista = dotychczasowe zachowanie: pożar w `hazard.origin_xy` (o ile `hazard.enabled`).
"""
from __future__ import annotations

import warnings

import numpy as np

WATCHABLE = ("fire", "package", "spill")      # zdarzenia, które przyciągają gapiów
LABELS = {"fire": "pożar", "bang": "huk", "package": "pakunek", "explosion": "wybuch butli",
          "gas": "chmura substancji", "collapse": "przewrócenie konstrukcji", "crowd": "tłum przy scenie",
          "spill": "płonący alkohol", "vehicle": "koparka"}
ZONE_TYPES = ("package", "explosion", "collapse", "spill")


class Events:
    def __init__(self, sim):
        self.sim = sim
        cfg, sc = sim.cfg, sim.scene
        self.rng = np.random.default_rng([int(cfg.seed), 101])
        self.fires, self.bangs, self.zones, self.all, self.storms = [], [], [], [], []
        self.clouds, self.crowds, self.pa_failures, self.vehicles = [], [], [], []
        self.pa_failure = False
        self._last_xy = None
        self._used_grills = []
        raw = self._expand([dict(e) for e in (cfg.events or [])])
        self.legacy = not raw
        if self.legacy:
            if cfg.hazard.enabled:
                self._add({"type": "fire", "t": float(cfg.hazard.start_s),
                           "xy": np.asarray(cfg.hazard.origin_xy, dtype=float), "label": str(cfg.hazard.source_label)})
        for ev in raw:
            typ = str(ev.get("type", "fire"))
            t = float(ev.get("t_s", 0.0))
            n_before = len(self.all)
            self._parse(ev, typ, t)
            for item in self.all[n_before:]:          # reakcja ludzi na to zdarzenie (lokalna / ewakuacja)
                self._response(item, ev)
        self._finish_init(sim, cfg)

    def _response(self, item, ev):
        local = str(ev.get("response", "evacuate")) == "local"
        item["local"] = local
        if item["type"] == "fire" and ev.get("burnout_s") is not None:
            item["burnout"] = float(ev["burnout_s"])           # ten pożar gaśnie (np. ugaszony) po tylu s
        if local:
            item.update(safe_radius=float(ev.get("safe_radius_m", 12.0)),
                        notice_radius=float(ev.get("notice_radius_m", 30.0)),
                        leave_share=float(ev.get("leave_share", 0.1)),
                        escalate_after=(None if ev.get("escalate_after_s") is None
                                        else float(ev["escalate_after_s"])))

    def end_time(self, item):
        """Kiedy zdarzenie przestaje być zagrożeniem (inf = trwa do końca)."""
        if item["type"] == "fire":
            b = item.get("burnout", self.sim.cfg.hazard.burnout_s)
            return np.inf if b is None else item["t"] + float(b)
        if item["type"] == "bang":
            return item["t"]
        return item.get("t_end", np.inf)

    def _parse(self, ev, typ, t):
        sim = self.sim
        if typ == "pa_failure":
            self.pa_failures.append({"t": t, "done": False})
            self.pa_failure |= t <= 0
        elif typ == "gate_block":
            for g in np.atleast_1d(ev.get("gate", [])):
                sim.close_events.append((t, str(g)))
            sim.close_events.sort()
        elif typ == "storm":
            self.storms.append({"type": "storm", "t": t, "xy": None, "label": str(ev.get("label", "burza")),
                                "done": False, "hurry": float(ev.get("hurry", 1.25)),
                                "shelter_bonus_m": float(ev.get("shelter_bonus_m", 30.0)),
                                "panic": float(ev.get("panic", 0.15))})
        elif typ == "firecrackers":
            self._firecrackers(ev, t)
        elif typ == "vehicle":
            self._vehicle(ev, t)
        elif typ in LABELS:
            item = {"type": typ, "t": t, "xy": self._pos(ev), "label": str(ev.get("label", LABELS[typ])),
                    "done": False}
            if typ in ("bang", "explosion", "spill"):
                dflt = (0.35, 15.0) if typ == "spill" else (0.7, 40.0)
                item.update(panic_peak=float(ev.get("panic_peak", dflt[0])),
                            scale_m=float(ev.get("scale_m", dflt[1])),
                            hear_radius_m=ev.get("hear_radius_m", 25.0 if typ == "spill" else None))
            if typ == "spill":
                # 0,5 l wódki: kałuża ok. 1-2 m2 na ziemi, płomień alkoholu do ok. 1-2 min (wartości ilustracyjne)
                item.update(r0=float(ev.get("r0_m", 0.5)), growth=float(ev.get("growth_mps", 0.3)),
                            rmax=float(ev.get("r_max_m", 3.0)), close_gates=bool(ev.get("close_gates", False)),
                            cost=float(ev.get("zone_cost", 80.0)), push=float(ev.get("push_mps2", 2.0)), R=0.0,
                            t_end=t + float(ev.get("burnout_s", 90.0)),
                            casualties=int(ev.get("casualties", 1)),
                            injury_radius=float(ev.get("injury_radius_m", 2.0)),
                            severe_share=float(ev.get("severe_share", 0.0)))
            elif typ in ("package", "explosion", "collapse"):
                item.update(r0=float(ev.get("r0_m", 8.0)), growth=float(ev.get("growth_mps", 0.25)),
                            rmax=float(ev.get("r_max_m", 40.0)), close_gates=bool(ev.get("close_gates", True)),
                            cost=float(ev.get("zone_cost", 60.0)), push=float(ev.get("push_mps2", 2.5)), R=0.0)
                if typ != "package":
                    item["growth"] = 0.0
                    item["rmax"] = item["r0"]
                    item.update(casualties=int(ev.get("casualties", 0)),
                                injury_radius=float(ev.get("injury_radius_m", item["r0"])),
                                severe_share=float(ev.get("severe_share", 0.5)))
                if ev.get("burnout_s") is not None:
                    item["t_end"] = t + float(ev["burnout_s"])
            if typ == "gas":
                item["scale"] = float(ev.get("source_scale", 1.0))
            if typ == "crowd":
                if t != 0:
                    raise ValueError("Zagęszczenie początkowe crowd wymaga t_s: 0")
                item.update(share=float(ev.get("share", 0.65)), radius=float(ev.get("radius_m", 8.0)))
            self._add(item)
        else:
            warnings.warn(f"Nieznany typ zdarzenia '{typ}' - pomijam.")

    def _finish_init(self, sim, cfg):
        main = [e for e in self.all] + self.storms
        self.primary = min(main, key=lambda e: e["t"]) if main else None
        if self.primary is not None and self.primary["xy"] is None:      # burza nie ma miejsca
            self.origin, self.t0 = sim.free_pts.mean(axis=0), self.primary["t"]
        elif self.primary is not None:
            self.origin, self.t0 = self.primary["xy"], self.primary["t"]
        else:
            self.origin, self.t0 = np.asarray(cfg.hazard.origin_xy, dtype=float), 0.0
        self.watchable = self.primary is not None and self.primary["type"] in WATCHABLE
        # reakcja lokalna: tylko gdy WSZYSTKIE zdarzenia z miejscem są lokalne (np. mały pożar, kałuża, petardy);
        # jedno zdarzenie "evacuate" (wybuch, koparka, ...) oznacza zwykłą ewakuację całego terenu
        hazards = self.all + self.storms
        self.local_only = bool(hazards) and all(e.get("local", False) for e in hazards)
        loc = [e for e in hazards if e.get("local", False)] if self.local_only else []
        self.notice_radius = max((e["notice_radius"] for e in loc), default=None)
        self.leave_share = max((e["leave_share"] for e in loc), default=0.0)
        esc = [e["t"] + e["escalate_after"] for e in loc if e.get("escalate_after") is not None]
        self.escalate_at = min(esc) if esc else None
        self.end = max((self.end_time(e) for e in hazards), default=np.inf)

    def safe_targets(self, x, y, tau):
        """Dla reakcji lokalnej: najbliższe aktywne zagrożenie i bezpieczna odległość od niego."""
        act = [e for e in self.all if e.get("local") and e["t"] <= tau < self.end_time(e) + 1e-9
               and e["type"] != "bang"] or [e for e in self.all if e.get("local") and e["t"] <= tau]
        if not act:
            return None, None, None
        xy = np.array([e["xy"] for e in act], dtype=float)
        d = np.hypot(x[:, None] - xy[None, :, 0], y[:, None] - xy[None, :, 1])
        k = np.argmin(d, axis=1)
        safe = np.array([max(e["safe_radius"], e.get("rmax", 0.0) + 3.0) for e in act])
        return xy[k], d[np.arange(len(x)), k], safe[k]

    def _add(self, item):
        self.all.append(item)
        typ = item["type"]
        for types, collection in [(("fire",), self.fires), (("bang", "explosion", "spill"), self.bangs),
                                  (ZONE_TYPES, self.zones), (("vehicle",), self.vehicles),
                                  (("gas",), self.clouds), (("crowd",), self.crowds)]:
            if typ in types:
                collection.append(item)

    def _pos(self, ev) -> np.ndarray:
        xy = self._pos_raw(ev)
        self._last_xy = xy
        return xy

    def _pos_raw(self, ev) -> np.ndarray:
        sim = self.sim
        if "xy" in ev:
            return np.asarray(ev["xy"], dtype=float)
        at = ev.get("at", "random")
        pts = sim.free_pts
        if at == "prev":
            if self._last_xy is None:
                raise ValueError("'at: prev' wymaga wcześniejszego zdarzenia z miejscem")
            return np.array(self._last_xy, dtype=float)
        if isinstance(at, (list, tuple)):
            cand = np.asarray(at, dtype=float).reshape(-1, 2)
            return cand[self.rng.integers(len(cand))]
        if at == "grill":
            g = np.array([q["xy"] for q in sim.scene.grills], dtype=float).reshape(-1, 2)
            if len(g) and len(pts):       # tylko grille w części aktywnej
                d = np.min(np.hypot(g[:, None, 0] - pts[None, ::7, 0], g[:, None, 1] - pts[None, ::7, 1]), axis=1)
                g = g[d < 3.0]
            if len(g) and self._used_grills:   # kolejne zdarzenia "at: grill": najpierw grille jeszcze nieużyte
                used = np.array(self._used_grills)
                fresh = np.min(np.hypot(g[:, None, 0] - used[None, :, 0], g[:, None, 1] - used[None, :, 1]),
                               axis=1) > 0.5
                if fresh.any():
                    g = g[fresh]
            if len(g):
                xy = g[self.rng.integers(len(g))].copy()
                self._used_grills.append(xy)
                return xy
            warnings.warn("Zdarzenie 'at: grill', ale mapa nie ma grilli w części aktywnej - losuję punkt.")
        if "region" in ev:
            x0, x1, y0, y1 = map(float, ev["region"])
            m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            if m.any():
                pts = pts[m]
        return pts[self.rng.integers(len(pts))].copy()

    # ------------------------------------------------------------ nowe zdarzenia
    def _expand(self, raw):
        """`count: N` -> N kopii zdarzenia (osobne miejsca), `t_spread_s` -> rozrzucone czasy kopii 2..N."""
        out = []
        for ev in raw:
            n = int(ev.get("count", 1)) if ev.get("type") != "firecrackers" else 1
            spread = float(ev.get("t_spread_s", 0.0) or 0.0)
            for k in range(max(n, 1)):
                e = {key: v for key, v in ev.items() if key not in ("count", "t_spread_s")} if n > 1 else ev
                if spread > 0 and k > 0:
                    e["t_s"] = float(ev.get("t_s", 0.0)) + float(self.rng.uniform(0.0, spread))
                if n > 1:
                    e["label"] = f"{ev.get('label', LABELS.get(str(ev.get('type', 'fire')), 'zdarzenie'))} {k + 1}"
                out.append(e)
        return out

    def _firecrackers(self, ev, t0):
        """Seria huków (petardy / fajerwerki) wokół miejsca zdarzenia."""
        center = self._pos(ev)
        n = max(int(ev.get("count", 10)), 1)
        dur = float(ev.get("duration_s", 60.0))
        spread = float(ev.get("spread_m", 20.0))
        label = str(ev.get("label", "petarda"))
        pts = self.sim.free_pts
        near = pts[np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1]) <= spread] if len(pts) else pts
        times = np.sort(t0 + self.rng.uniform(0.0, dur, n))
        times[0] = t0                                  # pierwszy huk w chwili zdarzenia
        group = len(self.all)
        for k, tk in enumerate(times):
            xy = near[self.rng.integers(len(near))].copy() if len(near) else center.copy()
            hurt = self.rng.random() < float(ev.get("casualty_prob", 0.0))
            self._add({"type": "bang", "t": float(tk), "xy": xy, "label": label if k == 0 else f"{label} {k + 1}",
                       "done": False, "panic_peak": float(ev.get("panic_peak", 0.35)),
                       "scale_m": float(ev.get("scale_m", 20.0)), "hear_radius_m": ev.get("hear_radius_m", 60.0),
                       "group": group, "first": k == 0, "casualties": int(hurt),
                       "injury_radius": float(ev.get("injury_radius_m", 1.5)),
                       "severe_share": float(ev.get("severe_share", 0.0))})
        self._last_xy = center

    def _point(self, spec):
        """Miejsce pojazdu: [x, y] albo słownik jak w zdarzeniu ({at: random, region: [...]}, {at: grill}, ...)."""
        if isinstance(spec, dict):
            return self._pos_raw(spec)
        if spec is None or isinstance(spec, str):
            return self._pos_raw({"at": spec or "random"})
        return np.asarray(spec, dtype=float).reshape(2)

    def _vehicle(self, ev, t):
        radius = float(ev.get("radius_m", 2.0))
        stops = [self._point(ev.get("from"))] + [self._point(v) for v in (ev.get("via") or [])] \
            + [self._point(ev.get("to"))]
        clearance = float(ev.get("clearance_m", min(radius, 1.0)))
        path = [stops[0]]
        for a, b in zip(stops[:-1], stops[1:]):
            path.extend(self._route(a, b, clearance)[1:])
        path = np.asarray(path, dtype=float)
        seg = np.hypot(*np.diff(path, axis=0).T) if len(path) > 1 else np.zeros(0)
        item = {"type": "vehicle", "t": t, "xy": path[0].copy(), "start": path[0].copy(), "path": path,
                "cum": np.concatenate(([0.0], np.cumsum(seg))), "s": 0.0,
                "label": str(ev.get("label", LABELS["vehicle"])), "done": False, "finished": False,
                "speed": float(ev.get("speed_mps", 2.0)), "R": radius,
                "cost": float(ev.get("zone_cost", 80.0)), "push": float(ev.get("push_mps2", 4.0)),
                "notice_radius": float(ev.get("notice_radius_m", 30.0)),
                "panic": float(ev.get("panic_per_s", 0.05)),
                "severe_share": float(ev.get("severe_share", 0.3)), "hits": 0, "hit": None}
        self._last_xy = path[0].copy()
        self._add(item)

    def _route(self, a, b, clearance):
        """Najkrótsza droga po terenie dostępnym (siatka ok. 1 m, z zapasem od ścian i płotów)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree
        sim = self.sim
        sc, wf = sim.scene, sim.wf
        st = max(1, int(round(1.0 / sc.cw)))
        ok = (wf.walk[::st, ::st] > 0) & (wf.d[::st, ::st] >= clearance) & sc.inside[::st, ::st]
        if sim.reach is not None:
            ok &= sim.reach[::st, ::st]
        nodes = np.flatnonzero(ok.ravel())
        if len(nodes) < 2:
            return [a, b]
        ny, nx = ok.shape
        num = -np.ones(ny * nx, dtype=np.int64)
        num[nodes] = np.arange(len(nodes))
        num = num.reshape(ny, nx)
        rows, cols, w = [], [], []
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
            j0, j1 = 0, ny - dj
            i0, i1 = max(0, -di), nx - max(0, di)
            u = num[j0:j1, i0:i1]
            v = num[j0 + dj:j1 + dj, i0 + di:i1 + di]
            m = (u >= 0) & (v >= 0)
            rows.append(u[m])
            cols.append(v[m])
            w.append(np.full(int(m.sum()), np.hypot(dj, di)))
        rows, cols, w = map(np.concatenate, (rows, cols, w))
        g = coo_matrix((w, (rows, cols)), shape=(len(nodes), len(nodes))).tocsr()
        jj, ii = np.divmod(nodes, nx)
        xy = np.column_stack((sc.xs[::st][ii], sc.ys[::st][jj]))
        tree = cKDTree(xy)
        s0, s1 = int(tree.query(a)[1]), int(tree.query(b)[1])
        dist, pred = dijkstra(g, directed=False, indices=s0, return_predecessors=True)
        if not np.isfinite(dist[s1]):
            warnings.warn("Pojazd: brak drogi po terenie dostępnym - jedzie po linii prostej.")
            return [a, b]
        chain = [s1]
        while chain[-1] != s0:
            chain.append(int(pred[chain[-1]]))
        pts = xy[chain[::-1]][::3]
        return [a, *pts[1:], b]

    def _vehicle_step(self, v, tau, dt):
        sim, A = self.sim, self.sim.A
        from .agents import FALLEN, IDLE, INJ_LIGHT, INJ_SEVERE, MOVING
        if not v["done"]:
            v["done"] = True
            sim.res.events.append((tau, f"{v['label']} rusza z ({v['xy'][0]:.0f}, {v['xy'][1]:.0f})"))
        if v["hit"] is None:
            v["hit"] = np.zeros(A.n, dtype=bool)
        moving = not v["finished"]
        if moving:
            v["s"] = min(v["s"] + v["speed"] * dt, v["cum"][-1])
            v["xy"] = np.array([np.interp(v["s"], v["cum"], v["path"][:, 0]),
                                np.interp(v["s"], v["cum"], v["path"][:, 1])])
            if v["s"] >= v["cum"][-1]:
                v["finished"] = True
                sim.res.events.append((tau, f"{v['label']} zatrzymała się w ({v['xy'][0]:.0f}, {v['xy'][1]:.0f})"))
        standing = (A.state == IDLE) | (A.state == MOVING)
        d = np.hypot(A.x - v["xy"][0], A.y - v["xy"][1])
        if moving and sim.cfg.injury.enabled:            # potrącenie: każdy najwyżej raz
            hit = np.flatnonzero(standing & (d <= v["R"] + A.r) & ~v["hit"])
            if len(hit):
                v["hit"][hit] = True
                v["hits"] += len(hit)
                severe = hit[self.rng.random(len(hit)) < v["severe_share"]]
                A.inj[hit] = np.maximum(A.inj[hit], INJ_LIGHT)
                A.inj[severe] = INJ_SEVERE
                A.state[hit] = FALLEN
                A.vx[hit] = 0.0
                A.vy[hit] = 0.0
                A.t_fall[hit] = np.where(np.isnan(A.t_fall[hit]), tau, A.t_fall[hit])
                sim.t_down[hit] = tau
                sim.t_inj[hit] = np.where(np.isnan(sim.t_inj[hit]), tau, sim.t_inj[hit])
                sim.res.events.append((tau, f"{v['label']} potrąciła {len(hit)} os. (ciężko: {len(severe)})"))
        if moving:
            near = np.flatnonzero(standing & (d <= v["notice_radius"]))
            A.p[near] = np.clip(A.p[near] + v["panic"] * dt / A.rho[near] * (1 - A.p[near]), 0.0, 1.0)
            if sim.staged:
                sim.notice(near[A.state[near] == IDLE], tau)

    # ------------------------------------------------------------------ krok
    def step(self, tau: float, dt: float):
        sim, A = self.sim, self.sim.A
        from .agents import EVACUATED, SHELTERED, IDLE
        for failure in self.pa_failures:
            if not failure["done"] and tau >= failure["t"]:
                failure["done"] = True
                self.pa_failure = True
                sim.t_global = None
                sim.res.events.append((tau, "awaria nagłośnienia (brak komunikatu globalnego)"))
        for b in self.bangs:
            if b.get("bang_done", False) or tau < b["t"]:
                continue
            b["bang_done"] = True
            alive = np.flatnonzero((A.state != EVACUATED) & (A.state != SHELTERED))
            d = np.hypot(A.x[alive] - b["xy"][0], A.y[alive] - b["xy"][1])
            dp = b["panic_peak"] * np.exp(-d / b["scale_m"]) / A.rho[alive]
            A.p[alive] = np.clip(A.p[alive] + dp * (1 - A.p[alive]), 0.0, 1.0)
            if sim.staged:
                hear = alive if b["hear_radius_m"] is None else alive[d <= float(b["hear_radius_m"])]
                sim.notice(hear[A.state[hear] == IDLE], tau)
            sim.res.events.append((tau, f"{b['label']} w ({b['xy'][0]:.0f}, {b['xy'][1]:.0f})"))
            if b["type"] == "bang" and b.get("casualties", 0) > 0:
                self._casualties(b, tau)
            if b["type"] == "bang":
                b["done"] = True
        for z in self.zones:
            if tau < z["t"]:
                continue
            if tau >= z.get("t_end", np.inf):
                if z["R"] > 0:
                    z["R"] = 0.0
                    sim.res.events.append((tau, f"{z['label']} - wygasło"))
                continue
            z["R"] = min(z["r0"] + z["growth"] * (tau - z["t"]), z["rmax"])
            if not z["done"]:
                z["done"] = True
                sim.res.events.append((tau, f"{z['label']} w ({z['xy'][0]:.0f}, {z['xy'][1]:.0f}) - strefa wykluczenia"))
                self._casualties(z, tau)
                if z["type"] == "collapse":
                    sc = sim.scene
                    X, Y = np.meshgrid(sc.xs, sc.ys)
                    sc.obstacle_mask |= np.hypot(X - z["xy"][0], Y - z["xy"][1]) <= z["r0"]
                    sim.refresh_fields(tau)
            if z["close_gates"]:
                for k, e in enumerate(sim.scene.exits):
                    if sim.open[k] == 1 and sim.open.sum() > 1 and np.hypot(*(e.center - z["xy"])) <= z["R"]:
                        sim.close_gate(k, tau, f"{e.id} w strefie wykluczenia - zamknięta")
        for s in self.storms:
            if s["done"] or tau < s["t"]:
                continue
            s["done"] = True
            sim.hurry = s["hurry"]
            sim.shelter_mode = True
            if not np.any(sim.destination_flags()):
                raise ValueError("Burza wymaga co najmniej jednego otwartego zadaszonego przejścia")
            for k, e in enumerate(sim.scene.exits):
                if e.id in sim.scene.covered_exits:
                    sim.gate_bonus[k] = s["shelter_bonus_m"]
            alive = np.flatnonzero((A.state != EVACUATED) & (A.state != SHELTERED))
            A.knows[:, sim.destination_flags().astype(bool)] = True
            A.p[alive] = np.clip(A.p[alive] + s["panic"] / A.rho[alive] * (1 - A.p[alive]), 0.0, 1.0)
            if sim.staged:
                sim.notice(np.flatnonzero(A.state == IDLE), tau)
            sim.res.events.append((tau, f"{s['label']} - wszyscy szukają schronienia"))
            sim._replan(np.flatnonzero(A.state == 1), force=True, tau=tau)
        for f in self.fires:
            if not f.get("done") and tau >= f["t"]:
                f["done"] = True
                if not self.legacy:
                    sim.res.events.append((tau, f"{f['label']} w ({f['xy'][0]:.0f}, {f['xy'][1]:.0f})"))
        for v in self.vehicles:
            if tau >= v["t"]:
                self._vehicle_step(v, tau, dt)
        for item in self.clouds + self.crowds:
            if not item["done"] and tau >= item["t"]:
                item["done"] = True
                sim.res.events.append((tau, f"{item['label']} w ({item['xy'][0]:.0f}, {item['xy'][1]:.0f})"))

    def _casualties(self, event, tau):
        if not self.sim.cfg.injury.enabled or event.get("casualties", 0) <= 0:
            return
        from .agents import IDLE, MOVING, FALLEN, INJ_LIGHT, INJ_SEVERE
        sim, A = self.sim, self.sim.A
        d = np.hypot(A.x - event["xy"][0], A.y - event["xy"][1])
        nearby = np.flatnonzero((d <= event["injury_radius"]) & ((A.state == IDLE) | (A.state == MOVING)))
        victims = nearby[np.argsort(d[nearby])[:event["casualties"]]]
        if not len(victims) and event["type"] == "bang":      # petarda nikogo nie trafiła - bez wpisu
            return
        severe = victims[:int(round(len(victims) * np.clip(event["severe_share"], 0, 1)))]
        A.inj[victims] = np.maximum(A.inj[victims], INJ_LIGHT)
        A.inj[severe] = INJ_SEVERE
        A.state[severe] = FALLEN
        A.vx[severe] = A.vy[severe] = 0.0
        A.t_fall[severe] = tau
        sim.t_down[severe] = tau
        sim.t_inj[victims] = tau
        sim.res.events.append((tau, f"poszkodowani przy źródle: {len(victims)} (ciężko: {len(severe)})"))

    def active_zones(self, tau):
        return [z for z in self.zones if z["t"] <= tau < z.get("t_end", np.inf)] \
            + [v for v in self.vehicles if tau >= v["t"]]
