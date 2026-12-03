"""Niezależna pogoda. Wszystkie współczynniki są ilustracyjne, bez kalibracji terenowej."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class Wind:
    """Wektor skierowany DOKĄD wieje: 0° = wschód, 90° = północ.

    Harmonogram podaje bezwzględne czasy od alarmu. Błądzenie kierunku to proces
    z powrotem do średniej; direction_sd_deg jest jego odchyleniem stacjonarnym.
    """

    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.rng = np.random.default_rng([int(seed), 211])
        self.angle = self.rng.uniform(0, 360) if cfg.random_dir else float(cfg.to_deg)
        self.speed = float(cfg.speed_mps)
        self.schedule = sorted((dict(e) for e in cfg.schedule), key=lambda e: float(e["t_s"]))
        self.offset = 0.0
        self.gust = np.zeros(2)
        self.vector = self._vector()
        self.last_t = None
        if self.speed < 0 or float(cfg.direction_tau_s) <= 0:
            raise ValueError("Prędkość wiatru musi być >= 0, direction_tau_s > 0")
        for item in self.schedule:
            if float(item.get("speed_mps", self.speed)) < 0:
                raise ValueError("Harmonogram wiatru: speed_mps musi być >= 0")

    def _vector(self):
        ang = np.deg2rad(self.angle + self.offset)
        return self.speed * np.array([np.cos(ang), np.sin(ang)]) + self.gust

    def step(self, tau, dt):
        if self.last_t is not None and tau <= self.last_t:
            return self.vector
        self.last_t = tau
        while self.schedule and float(self.schedule[0]["t_s"]) <= tau:
            item = self.schedule.pop(0)
            self.angle = float(item.get("to_deg", self.angle))
            self.speed = float(item.get("speed_mps", self.speed))
        a = np.exp(-dt / float(self.cfg.direction_tau_s))
        sd = float(self.cfg.direction_sd_deg)
        if sd > 0:
            self.offset = a * self.offset + sd * np.sqrt(1 - a * a) * self.rng.normal()
        if float(self.cfg.gust_sd_mps) > 0:
            g = np.exp(-0.2 * dt)
            self.gust = g * self.gust + float(self.cfg.gust_sd_mps) * np.sqrt((1 - g * g) / 0.4) * self.rng.normal(size=2)
        self.vector = self._vector()
        return self.vector


class Weather:
    def __init__(self, cfg, scene):
        self.cfg = cfg.weather
        self.enabled = bool(self.cfg.enabled)
        self.wind = Wind(self.cfg.wind, cfg.seed)
        self.rain = float(self.cfg.rain.intensity) if self.enabled else 0.0
        self.dark = float(self.cfg.darkness.level) if self.enabled else 0.0
        ice = getattr(self.cfg, "ice", None)
        self.ice = float(ice.level) if (self.enabled and ice is not None) else 0.0
        if not (0 <= self.rain <= 1 and 0 <= self.dark <= 1 and 0 <= self.ice <= 1):
            raise ValueError("Intensywność deszczu, ciemności i śliskości musi należeć do [0, 1]")
        self.cover_mask = np.zeros_like(scene.inside)
        for polygon in scene.covered_tunnels:
            self.cover_mask |= scene._poly_mask(polygon)
        for roof in scene.data.get("zadaszenia", []):
            if "obrys" in roof:
                self.cover_mask |= scene._poly_mask(np.asarray(roof["obrys"], dtype=float))
        self.scene = scene
        self.burnout = cfg.hazard.burnout_s

    @property
    def speed_factor(self):
        f = (1 - self.rain * (1 - float(self.cfg.rain.speed_factor))) * (1 - self.dark * (1 - float(self.cfg.darkness.speed_factor)))
        if self.ice > 0:
            f *= 1 - self.ice * (1 - float(self.cfg.ice.speed_factor))
        return f

    def apply_ice(self, P):
        """Śliskość w parametrach jądra SFM: dłuższe tau (słabsze przyspieszanie), niższy próg przewrócenia."""
        if self.ice <= 0:
            return
        from .engine import P_PTHR, P_TAU
        ic = self.cfg.ice
        P[P_TAU] *= 1 + self.ice * (float(ic.tau_factor) - 1)
        P[P_PTHR] *= 1 - self.ice * (1 - float(ic.fall_threshold_factor))

    def slips(self, speed, dt, rng):
        """Maska poślizgnięć: szansa na sekundę rośnie z kwadratem prędkości (bieg na lodzie)."""
        if self.ice <= 0 or not len(speed):
            return np.zeros(len(speed), dtype=bool)
        ic = self.cfg.ice
        rate = self.ice * float(ic.slip_rate_per_s) * (speed / float(ic.slip_speed_mps)) ** 2
        return rng.random(len(speed)) < 1 - np.exp(-rate * dt)

    @property
    def visibility_factor(self):
        return 1 - self.dark * (1 - float(self.cfg.darkness.visibility_factor))

    @property
    def knowledge_factor(self):
        return 1 - self.dark * (1 - float(self.cfg.darkness.knowledge_factor))

    @property
    def fire_factor(self):
        if not self.enabled:
            return 1.0
        rain = 1 - self.rain * (1 - float(self.cfg.rain.fire_growth_factor))
        return rain * (1 + float(self.cfg.fire.wind_growth_per_mps) * np.linalg.norm(self.wind.vector))

    @property
    def smoke_factor(self):
        return 1 - self.rain * (1 - float(self.cfg.rain.smoke_factor))

    def covered(self, x, y):
        sc = self.scene
        j, i = sc.cell_of(x, y)
        return self.cover_mask[np.clip(j, 0, sc.ny - 1), np.clip(i, 0, sc.nx - 1)]

    def reaction_delay(self, x, y):
        rc = self.cfg.rain
        return self.rain * (float(rc.reaction_delay_s) + float(rc.shelter_exit_delay_s) * self.covered(x, y))

    def shelter_points(self, free):
        """Wolne punkty przy rzeczywistych dachach, bez umieszczania ludzi w ścianach."""
        if not self.cover_mask.any() or not len(free):
            return np.empty((0, 2))
        j, i = np.nonzero(self.cover_mask)
        roofs = np.column_stack((self.scene.xs[i], self.scene.ys[j]))
        d, _ = cKDTree(roofs).query(free)
        return free[d <= float(self.cfg.rain.shelter_radius_m)]

    def fire_zones(self, fires, tau):
        if not self.enabled:
            return []
        zones = []
        w = self.wind.vector
        speed = float(np.linalg.norm(w))
        direction = w / speed if speed > 1e-9 else np.array([1.0, 0.0])
        fc = self.cfg.fire
        stretch = 1 + float(fc.wind_stretch_per_mps) * speed
        for fire in fires:
            age = tau - fire["t"]
            burnout = fire.get("burnout", self.burnout)
            if age < 0 or (burnout is not None and age > float(burnout)):
                continue
            r = float(fc.r0_m) + float(fc.spread_mps) * age * self.fire_factor
            # Elipsa wydłuża się po zawietrznej; po stronie nawietrznej pozostaje r.
            major = r * (1 + stretch) / 2
            center = fire["xy"] + direction * r * (stretch - 1) / 2
            zones.append({"xy": center, "R": r, "major": major, "direction": direction,
                          "cost": float(fc.zone_cost), "push": float(fc.push_mps2)})
        return zones


def zone_distance(zone, x, y):
    """Odległość od środka strefy w jednostkach promienia (okrąg albo elipsa)."""
    dx, dy = x - zone["xy"][0], y - zone["xy"][1]
    if "major" not in zone:
        return np.hypot(dx, dy) / max(zone["R"], 1e-6)
    ux, uy = zone["direction"]
    return np.hypot((dx * ux + dy * uy) / max(zone["major"], 1e-6),
                    (-dx * uy + dy * ux) / max(zone["R"], 1e-6))
