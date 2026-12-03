"""Wybór wyjścia - model rozszerzony (exits.choice.mode = softmax).

  * pierwszy wybór losowy: P(brama) ~ exp(-koszt / temperature_m) - niekoniecznie najbliższa,
  * częściowa znajomość bram; bramę można "odkryć": widząc ją z bliska albo
    naśladując sąsiadów, którzy do niej idą,
  * naśladowanie sąsiadów: brama wybierana przez osoby w pobliżu jest "tańsza" (silniej przy panice),
  * zator wykrywany LOKALNIE: agent, który długo stoi w tłoku daleko od bramy, dolicza swojej bramie karę
    i wybiera ponownie; w podstawowym wariancie zna kolejkę tylko, gdy ją widzi (`see_dist_m`),
  * stopniowa racjonalność: waga informacji o kolejkach = (1 - p)^gamma zamiast progu p = 0.6
    (z dolnym ograniczeniem `rationality_min`),
  * opcjonalnie: szersza brama jest atrakcyjniejsza (`width_bonus_m`).
  * adaptive.enabled: okresowa ocena czasu dojścia i obsługi kolejki, uwzględniająca
    nadchodzących ludzi; asynchroniczne decyzje, próg poprawy i przerwa między zmianami.
    information=shared oznacza wymianę informacji o kolejkach, visible tylko widoczne bramy.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fields import BIG


def _walking_speed(sim, idx):
    speed = sim.A.v0[idx] * sim.weather.speed_factor * sim.hurry
    if sim.dose_mode:
        speed = speed * np.where(sim.A.inj[idx] == 1, float(sim.cfg.injury.light_speed_factor), 1.0)
    return np.maximum(speed, 0.1)


class ExitForecast:
    """Przybliżony termin obsługi: dojście do bramy + ludzie przed agentem.

    Napływ jest uporządkowany według przewidywanego czasu dojścia. Brama
    obsługuje go w tempie os/s, więc osoba na początku kolejki nie dostaje
    kary za osoby stojące za nią. Każda zmiana celu aktualizuje prognozę
    przed decyzją kolejnej osoby.
    """

    def __init__(self, sim, tau):
        self.sim = sim
        A, ec = sim.A, sim.cfg.exits
        ac = ec.choice.adaptive
        if ac.information not in ("shared", "visible") or float(ac.review_s) <= 0:
            raise ValueError("adaptive: information musi być shared/visible, review_s > 0")
        if not (0 < float(ac.min_capacity_factor) <= 1) or float(ac.flow_window_s) <= 0:
            raise ValueError("adaptive: min_capacity_factor musi należeć do (0,1], flow_window_s > 0")
        reference = np.maximum(float(ec.j_ref) * sim.widths, 1e-6)
        window = float(ac.flow_window_s)
        flow = np.array([np.sum((A.exit_k == k) & (A.t_exit > tau - window)) / window for k in range(sim.K)])
        queued = getattr(sim, "nq", np.zeros(sim.K)) >= float(ec.jam_agents)
        self.capacity = np.where(queued, np.clip(flow, reference * float(ac.min_capacity_factor), reference), reference)
        mv = np.flatnonzero((A.state == 1) & (A.target >= 0))
        cost = sim.nav.cost_at(A.x[mv], A.y[mv])
        travel = cost / _walking_speed(sim, mv)[None, :]
        reachable = sim.nav.reachable_at(A.x[mv], A.y[mv])
        self.people, self.arrivals, self.departures = [], [], []
        for k in range(sim.K):
            use = (A.target[mv] == k) & reachable[k]
            self.people.append(dict(zip(mv[use].tolist(), travel[k, use].tolist())))
            self.arrivals.append(None)
            self.departures.append(None)
            self._refresh(k)

    def _refresh(self, k):
        arrivals = np.sort(np.fromiter(self.people[k].values(), dtype=float))
        self.arrivals[k] = arrivals
        rank = np.arange(len(arrivals)) / self.capacity[k]
        self.departures[k] = np.maximum.accumulate(arrivals - rank) + rank + 1 / self.capacity[k] if len(arrivals) else arrivals

    def eta(self, idx, travel):
        out = travel.copy()
        ac = self.sim.cfg.exits.choice.adaptive
        for k, arrivals in enumerate(self.arrivals):
            if not len(arrivals):
                out[k] += 1 / self.capacity[k]
                continue
            ahead = np.searchsorted(arrivals, travel[k], side="right")
            done = np.where(ahead > 0, self.departures[k][np.maximum(ahead - 1, 0)], 0.0)
            # Wyłącz własny udział w prognozie swojej obecnej bramy.
            done -= (self.sim.A.target[idx] == k) / self.capacity[k]
            if ac.information == "visible":
                visible = travel[k] * _walking_speed(self.sim, idx) < float(self.sim.cfg.exits.choice.see_dist_m) * self.sim.weather.visibility_factor
                done = np.where(visible, done, 0.0)
            out[k] = np.maximum(travel[k], done) + 1 / self.capacity[k]
        return out

    def switch(self, i, old, new, arrival):
        self.people[old].pop(int(i), None)
        self._refresh(old)
        if new >= 0:
            self.people[new][int(i)] = float(arrival)
            self._refresh(new)


def _share_grid(sim):
    """Udział bram wśród uciekających w okolicy (siatka o boku = promień naśladowania, blok 3x3)."""
    A, sc = sim.A, sim.scene
    cell = float(sim.cfg.exits.choice.herding.radius_m) * sim.weather.visibility_factor
    x0, y0, x1, y1 = sc.bounds
    gnx, gny = int((x1 - x0) / cell) + 2, int((y1 - y0) / cell) + 2
    cnt = np.zeros((sim.K, gny, gnx))
    mv = np.flatnonzero((A.state == 1) & (A.target >= 0))
    if len(mv):
        cx = np.clip(((A.x[mv] - x0) / cell).astype(int), 0, gnx - 1)
        cy = np.clip(((A.y[mv] - y0) / cell).astype(int), 0, gny - 1)
        np.add.at(cnt, (A.target[mv], cy, cx), 1.0)
        cnt = ndimage.uniform_filter(cnt, size=(1, 3, 3), mode="constant") * 9.0
    tot = cnt.sum(axis=0)
    share = cnt / np.maximum(tot, 1.0)

    def at(x, y):
        cx = np.clip(((x - x0) / cell).astype(int), 0, gnx - 1)
        cy = np.clip(((y - y0) / cell).astype(int), 0, gny - 1)
        return share[:, cy, cx]
    return at


def _totals(sim, idx, share_at, first, forecast=None):
    A, ch = sim.A, sim.cfg.exits.choice
    cost = sim.nav.cost_at(A.x[idx], A.y[idx])                      # (K, n)
    possible = (sim.destination_flags()[:, None] == 1) & (cost < BIG / 2)
    adaptive = bool(ch.adaptive.enabled)
    if adaptive:
        possible &= sim.nav.reachable_at(A.x[idx], A.y[idx])
    feasible = possible & A.knows[idx].T
    none = ~feasible.any(axis=0) & possible.any(axis=0)
    if none.any():          # nie zna żadnej czynnej bramy -> idzie do najbliższej czynnej (i ją poznaje)
        c2 = np.where(possible[:, none], cost[:, none], np.inf)
        kbest = np.argmin(c2, axis=0)
        A.knows[idx[none], kbest] = True
        feasible[kbest, np.flatnonzero(none)] = True
    p = A.p[idx]
    share = share_at(A.x[idx], A.y[idx])
    total = cost - float(ch.herding.weight_m) * (1.0 + p)[None, :] * share
    if float(ch.width_bonus_m) > 0:
        total = total - float(ch.width_bonus_m) * np.log(np.maximum(sim.widths, 0.5))[:, None]
    total = total - sim.gate_bonus[:, None] + sim.gate_risk[:, None]
    if adaptive:
        forecast = forecast or ExitForecast(sim, 0.0)
        speed = _walking_speed(sim, idx)
        travel = cost / speed[None, :]
        # Preferencje szerokości i naśladowanie są rozstrzygnięciem podobnych
        # czasów, a nie powodem wejścia do znacznie dłuższej kolejki.
        preference = total - cost - sim.gate_risk[:, None]
        limit = float(ch.adaptive.preference_cap_s)
        score = forecast.eta(idx, travel) + np.clip(preference / speed[None, :], -limit, limit)
        score += sim.gate_risk[:, None] / speed[None, :]
        if not first:
            score += A.gate_pen[idx].T / speed[None, :]
        total = score * float(sim.cfg.exits.walking_speed_mps)
    elif not first:
        w_r = np.maximum((1.0 - p) ** float(ch.rationality_gamma), float(ch.rationality_min))
        visible = cost < float(ch.see_dist_m) * sim.weather.visibility_factor
        total = total + w_r[None, :] * (np.minimum(sim.queue_pen, 1e6)[:, None] * visible) + A.gate_pen[idx].T
    total = np.where(feasible, total, np.inf)
    return total, cost, share, feasible


def _adaptive_reconsider(sim, idx, share_at, tau, stuck, feasible_cur):
    A, ac = sim.A, sim.cfg.exits.choice.adaptive
    cur = A.target[idx]
    dt = float(sim.cfg.exits.replan_s)
    rational = np.maximum((1 - A.p[idx]) ** float(sim.cfg.exits.choice.rationality_gamma), 0.35)
    review = sim.rng2.random(len(idx)) < -np.expm1(-dt * rational / float(ac.review_s))
    danger = sim.gate_risk[cur] >= max(float(sim.cfg.hazard.nogo_cost), 1.0)
    emergency = ~feasible_cur | danger
    ready = tau - A.last_switch_s[idx] >= float(ac.cooldown_s)
    candidates = np.flatnonzero(((review | stuck) & ready) | emergency)
    if not len(candidates):
        return
    forecast = ExitForecast(sim, tau)
    total, cost, _, feasible = _totals(sim, idx, share_at, first=False, forecast=forecast)
    speed = _walking_speed(sim, idx)
    travel = cost / speed[None, :]
    scale = float(sim.cfg.exits.walking_speed_mps)
    fixed = total - forecast.eta(idx, travel) * scale
    for j in sim.rng2.permutation(candidates):
        i, old = idx[j], int(A.target[idx[j]])
        if not feasible[:, j].any():
            A.target[i] = -1
            A.last_switch_s[i] = tau
            forecast.switch(i, old, -1, 0.0)
            continue
        eta = forecast.eta(np.array([i]), travel[:, j:j + 1])[:, 0]
        score = fixed[:, j] + eta * scale
        best = int(np.argmin(score))
        if not feasible[best, j] or best == old:
            continue
        if not emergency[j]:
            gain = score[old] - score[best]
            threshold = max(float(ac.min_gain_s) * scale, float(ac.min_gain_fraction) * abs(score[old]))
            if gain < threshold:
                continue
        elif feasible_cur[j] and score[best] >= score[old]:
            continue
        A.target[i] = best
        A.n_switch[i] += 1
        A.last_switch_s[i] = tau
        A.stuck_t[i] = 0.0
        forecast.switch(i, old, best, travel[best, j])


def _sample(sim, total, T):
    valid = np.isfinite(total).any(axis=0)
    safe = np.where(valid[None, :], total, 0.0)
    z = -(safe - safe.min(axis=0, keepdims=True)) / max(T, 1e-6)
    pr = np.exp(z)
    pr /= pr.sum(axis=0, keepdims=True)
    cum = np.cumsum(pr, axis=0)
    u = sim.rng2.random(total.shape[1])
    chosen = np.minimum((cum < u[None, :]).sum(axis=0), total.shape[0] - 1)
    return np.where(valid, chosen, -1)


def replan(sim, idx, force=False, tau=0.0):
    if len(idx) == 0:
        return
    A, ch = sim.A, sim.cfg.exits.choice
    adaptive = bool(ch.adaptive.enabled)
    T = float(ch.temperature_m)
    share_at = _share_grid(sim)
    new = A.target[idx] < 0
    if new.any():                                   # --- pierwszy wybór
        i_new = idx[new]
        total, _, _, _ = _totals(sim, i_new, share_at, first=True,
                                  forecast=ExitForecast(sim, tau) if adaptive else None)
        A.target[i_new] = _sample(sim, total, T)
        if adaptive:
            A.last_switch_s[i_new] = tau
            A.last_choice_s[i_new] = tau
            A.choice_x[i_new], A.choice_y[i_new] = A.x[i_new], A.y[i_new]
    rest = idx[~new]
    if len(rest) == 0:
        return
    lj, hd = ch.local_jam, ch.herding
    cur = A.target[rest]
    cols = np.arange(len(rest))
    cost = sim.nav.cost_at(A.x[rest], A.y[rest])
    # --- poznawanie bram: z bliska albo od sąsiadów
    share = share_at(A.x[rest], A.y[rest])
    learn = (cost < float(ch.see_dist_m) * sim.weather.visibility_factor) | ((share > float(hd.learn_frac))
                                             & (sim.rng2.random(share.shape) < float(hd.learn_prob)))
    A.knows[rest] |= learn.T
    if not force:
        dtp = float(sim.cfg.exits.replan_s)
        if adaptive:
            elapsed = np.where(np.isfinite(A.last_choice_s[rest]), np.maximum(tau - A.last_choice_s[rest], 0), 0)
            previous = sim.nav.cost_at(A.choice_x[rest], A.choice_y[rest])[cur, cols]
            progress = (previous - cost[cur, cols]) / np.maximum(elapsed, 1e-6)
            slow = progress < float(ch.adaptive.progress_mps)
            A.stuck_t[rest] = np.where(slow, A.stuck_t[rest] + elapsed, np.maximum(A.stuck_t[rest] - elapsed, 0.0))
            A.gate_pen[rest] *= np.exp(-elapsed / float(lj.memory_s)).astype(np.float32)[:, None]
        else:
            slow = np.hypot(A.vx[rest], A.vy[rest]) < float(lj.slow_mps)
            A.stuck_t[rest] = np.where(slow, A.stuck_t[rest] + dtp, np.maximum(A.stuck_t[rest] - dtp, 0.0))
            A.gate_pen[rest] *= np.float32(np.exp(-dtp / float(lj.memory_s)))
    if adaptive:
        A.last_choice_s[rest] = tau
        A.choice_x[rest], A.choice_y[rest] = A.x[rest], A.y[rest]
    feasible_cur = (sim.destination_flags()[cur] == 1) & (cost[cur, cols] < BIG / 2)
    if adaptive:
        feasible_cur &= sim.nav.reachable_at(A.x[rest], A.y[rest])[cur, cols]
    # --- służby porządkowe: w zasięgu służb agent zna wszystkie bramy i może zostać przekierowany
    st = sim.steward_gates & (sim.open == 1)
    if st.any():
        sc_ = sim.cfg.stewards
        near = (cost[st] < float(sc_.radius_m)).any(axis=0)
        A.knows[rest[near]] = True
        # przekierowuje tylko służba przy bramie, do której agent idzie, i tylko raz (bez odsyłania tam i z powrotem)
        at_own = st[cur] & (cost[cur, cols] < float(sc_.radius_m)) & ~A.redirected[rest]
        cand = at_own & feasible_cur & (sim.rng2.random(len(rest)) < float(sc_.redirect_prob))
        if cand.any():
            ci = np.flatnonzero(cand)
            # służby mają łączność: znają obciążenie KAŻDEJ bramy = liczba osób, które do niej idą,
            # przeliczona na czas oczekiwania (przepływ j_ref * szerokość) i dalej na metry marszu
            ec = sim.cfg.exits
            load = np.bincount(A.target[(A.state == 1) & (A.target >= 0)], minlength=sim.K)
            wait_m = load / np.maximum(float(ec.j_ref) * sim.widths, 1e-6) * float(ec.walking_speed_mps)
            full = cost[:, ci] + wait_m[:, None] - sim.gate_bonus[:, None]
            full = np.where((sim.destination_flags()[:, None] == 1) & (cost[:, ci] < BIG / 2), full, np.inf)
            best = np.argmin(full, axis=0)
            better = full[best, np.arange(len(ci))] < float(sim.cfg.exits.hysteresis) * full[cur[ci], np.arange(len(ci))]
            sw = ci[better & (best != cur[ci])]
            A.target[rest[sw]] = best[better & (best != cur[ci])]
            A.n_switch[rest[sw]] += 1
            A.redirected[rest[sw]] = True
            A.stuck_t[rest[sw]] = 0.0
            if adaptive:
                A.last_switch_s[rest[sw]] = tau
            cur = A.target[rest]
            feasible_cur = (sim.destination_flags()[cur] == 1) & (cost[cur, cols] < BIG / 2)
            if adaptive:
                feasible_cur &= sim.nav.reachable_at(A.x[rest], A.y[rest])[cur, cols]
    w_r = np.maximum((1.0 - A.p[rest]) ** float(ch.rationality_gamma), float(ch.rationality_min))
    stuck = feasible_cur & (A.stuck_t[rest] >= float(lj.patience_s)) & (cost[cur, cols] > float(lj.near_gate_m)) \
        & (sim.rng2.random(len(rest)) < w_r)
    A.gate_pen[rest[stuck], cur[stuck]] += np.float32(lj.penalty_m)
    A.stuck_t[rest[stuck]] = 0.0
    if adaptive:
        _adaptive_reconsider(sim, rest, share_at, tau, stuck, feasible_cur)
        return
    # Zmiana zagrożenia jest powodem ponownego wyboru także bez utknięcia w zatorze.
    if sim._extra_cost_fn(tau) is not None:
        total, _, _, _ = _totals(sim, rest, share_at, first=False)
        best = np.argmin(total, axis=0)
        current = total[cur, cols]
        gain = current - total[best, cols]
        changed = feasible_cur & (best != cur) & (gain > (1 - float(sim.cfg.exits.hysteresis)) * np.maximum(np.abs(current), 1))
        A.target[rest[changed]] = best[changed]
        A.n_switch[rest[changed]] += 1
        A.stuck_t[rest[changed]] = 0
        stuck &= ~changed
    recon = stuck | ~feasible_cur
    if recon.any():
        i_re = rest[recon]
        total, _, _, _ = _totals(sim, i_re, share_at, first=False)
        newt = _sample(sim, total, 0.5 * T)
        A.n_switch[i_re] += (newt != cur[recon]) & feasible_cur[recon]
        A.target[i_re] = newt
