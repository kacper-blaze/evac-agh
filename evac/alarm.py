"""Alarm etapowy (alarm.mode = staged) i gapie.

Stany świadomości: nieświadomy -> zauważył -> zdecydował -> ucieka.
Skąd agent dowiaduje się o zdarzeniu:
  * fala informacji od zdarzenia (promień rośnie z prędkością `info_speed_mps`),
  * uciekający sąsiedzi ("poczta pantoflowa"),
  * dym o wyczuwalnym stężeniu, strefa wykluczenia, huk,
  * komunikat globalny po `global_delay_s` (brak przy awarii nagłośnienia).
Po zauważeniu: zwykli decydują i ruszają z opóźnieniem, panikujący od razu, ignorujący czekają na większość
sąsiadów (jak dotąd), gapie idą na punkt obserwacji przy zdarzeniu.

Reakcja lokalna (wszystkie zdarzenia mają `response: local`, np. mały pożar, płonąca kałuża, petardy):
nie ma komunikatu globalnego, zdarzenie zauważają tylko osoby w `notice_radius_m`. Kto zauważył, zwykle
zostaje na imprezie: będąc bliżej niż `safe_radius_m`, odsuwa się na bezpieczną odległość. Do domu (przez bramę)
idzie tylko część `leave_share`, panikujący i ci, których panika przekroczy 0,5. Po wygaśnięciu zdarzeń impreza
wraca do normy. `escalate_after_s`: jeśli zdarzenie nadal trwa, ogłaszana jest ewakuacja całego terenu.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .agents import (AW_DECIDED, AW_NOTICED, AW_UNAWARE, IDLE, MOVING, T_GAWKER, T_IGNORER, T_PANICKER)


def _span(v):
    if v is None:
        return None
    v = np.atleast_1d(np.asarray(v, dtype=float))
    return (float(v[0]), float(v[-1]))


def start(sim, tau):
    A, al, ev = sim.A, sim.cfg.alarm, sim.events
    sim.alarm_done = True
    sim.phys.e_open[:] = sim.open
    o = ev.origin
    A.dist_event[:] = np.hypot(A.x - o[0], A.y - o[1])
    A.tmove[:] = np.inf
    gd = _span(al.global_delay_s)
    sim.t_global = None if (gd is None or ev.pa_failure) else tau + float(sim.rng2.uniform(*gd))
    if sim.local_mode:
        sim.t_global = None
        sim.res.events.append((tau, "reakcja lokalna - bez komunikatu o ewakuacji"))
    sim.gawk_peak = 0
    if not bool(al.keep_wandering):
        A.mode[:] = 0
        A.v0eff[:] = 0.0
    sim.res.events.append((tau, "zdarzenie (początek alarmu etapowego)"))


def notice(sim, idx, tau):
    """Agenci `idx` właśnie dowiedzieli się o zdarzeniu."""
    A, al, bc, ev = sim.A, sim.cfg.alarm, sim.cfg.behaviour, sim.events
    idx = np.asarray(idx, dtype=int)
    idx = idx[(A.aw[idx] == AW_UNAWARE) & (A.state[idx] == IDLE)]
    n = len(idx)
    if n == 0:
        return
    rng = sim.rng2
    A.aw[idx] = AW_NOTICED
    A.t_notice[idx] = tau
    A.mode[idx] = 0
    A.v0eff[idx] = 0.0
    typ = A.typ[idx]
    dd = rng.uniform(*_span(al.decide_delay_s), n)
    pp = rng.uniform(*_span(al.prep_delay_s), n)
    t_dec = tau + dd
    tm = t_dec + pp
    pan = typ == T_PANICKER
    tm[pan] = tau + rng.uniform(*_span(bc.panic_delay_s), int(pan.sum()))
    if sim.weather.enabled:
        delay = sim.weather.reaction_delay(A.x[idx], A.y[idx])
        tm += delay
        t_dec += delay
    t_dec[pan] = tau
    A.p[idx[pan]] = np.maximum(A.p[idx[pan]], sim.PANICKER_P)
    ign = typ == T_IGNORER
    tm[ign] = np.inf
    t_dec[ign] = np.nan
    # gapie: tylko ci, którzy zauważyli zdarzenie z bliska, i tylko przy zdarzeniach "do oglądania"
    gk = bc.gawkers
    d = np.hypot(A.x[idx] - ev.origin[0], A.y[idx] - ev.origin[1])
    gaw = (typ == T_GAWKER) & ev.watchable & (not sim.shelter_mode) & (d <= float(gk.max_dist_m) * sim.weather.visibility_factor)
    if gaw.any():
        g = idx[gaw]
        tm[gaw] = np.inf
        t_dec[gaw] = np.nan
        A.gawking[g] = True
        lo, hi = _span(gk.watch_dist_m)
        R = rng.uniform(lo, hi, len(g))
        for z in ev.active_zones(tau) + [z for z in ev.zones if tau < z["t"]]:
            R = np.maximum(R, z["rmax"] * 0.5 + 4.0)
        dg = np.maximum(d[gaw], 1e-6)
        ang = np.arctan2(A.y[g] - ev.origin[1], A.x[g] - ev.origin[0]) + rng.uniform(-0.35, 0.35, len(g))
        tx = ev.origin[0] + R * np.cos(ang)
        ty = ev.origin[1] + R * np.sin(ang)
        sc, wf = sim.scene, sim.wf
        iy, ix = sc.cell_of(tx, ty)
        iy, ix = np.clip(iy, 0, sc.ny - 1), np.clip(ix, 0, sc.nx - 1)
        ok = (dg > R) & (wf.walk[iy, ix] > 0) & (wf.d[iy, ix] >= 0.5) & sc.inside[iy, ix]
        if sim.reach is not None:
            ok &= sim.reach[iy, ix]
        go = g[ok]
        A.wx[go], A.wy[go] = tx[ok], ty[ok]
        A.mode[go] = 1
        A.v0eff[go] = 0.8 * A.v0[go] * sim.weather.speed_factor
    if sim.local_mode:
        # zostają (lub odsuwają się), chyba że idą do domu: część leave_share, panikujący, silnie przestraszeni
        stay = ~pan & ~ign & ~gaw & (rng.random(n) >= float(ev.leave_share)) & (A.p[idx] < float(al.local.leave_panic))
        tm[stay] = np.inf
        step_away(sim, idx[stay], tau)
    A.tmove[idx] = tm
    A.t_decide[idx] = t_dec


def step_away(sim, idx, tau):
    """Odsunięcie się od lokalnego zagrożenia na bezpieczną odległość (stan IDLE, marsz do punktu)."""
    A = sim.A
    if not len(idx):
        return
    xy, d, safe = sim.events.safe_targets(A.x[idx], A.y[idx], tau)
    if xy is None:
        return
    close = d < safe
    g = idx[close]
    if not len(g):
        return
    src = xy[close]
    dd = np.maximum(d[close], 1e-6)
    ux = (A.x[g] - src[:, 0]) / dd
    uy = (A.y[g] - src[:, 1]) / dd
    far = safe[close] + 2.0
    tx, ty = src[:, 0] + ux * far, src[:, 1] + uy * far
    sc, wf = sim.scene, sim.wf
    iy, ix = sc.cell_of(tx, ty)
    iy, ix = np.clip(iy, 0, sc.ny - 1), np.clip(ix, 0, sc.nx - 1)
    ok = (wf.walk[iy, ix] > 0) & (wf.d[iy, ix] >= 0.5) & sc.inside[iy, ix]
    if sim.reach is not None:
        ok &= sim.reach[iy, ix]
    # punkt za ścianą: zamiast niego najbliższy wolny punkt w bezpiecznej odległości
    pts = sim.free_pts
    for b in np.flatnonzero(~ok):
        dp = np.hypot(pts[:, 0] - src[b, 0], pts[:, 1] - src[b, 1])
        cand = np.flatnonzero(dp >= far[b])
        if len(cand):
            k = cand[np.argmin(np.hypot(pts[cand, 0] - A.x[g[b]], pts[cand, 1] - A.y[g[b]]))]
            tx[b], ty[b] = pts[k]
    A.wx[g], A.wy[g] = tx, ty
    A.mode[g] = 1
    A.v0eff[g] = A.v0[g] * sim.weather.speed_factor
    sim.stepping[g] = True
    sim.t_step[g] = tau
    sim.stepped[g] = True


def escalate(sim, tau):
    """Zdarzenie lokalne trwa za długo: ogłaszamy ewakuację całego terenu."""
    A, al = sim.A, sim.cfg.alarm
    sim.local_mode = False
    sim.escalated_at = tau
    if not sim.events.pa_failure:
        sim.t_global = tau
    wait = np.flatnonzero((A.state == IDLE) & (A.aw != AW_UNAWARE) & np.isinf(A.tmove) & ~A.gawking
                          & (A.typ != T_IGNORER))
    rng = sim.rng2
    A.tmove[wait] = tau + rng.uniform(*_span(al.decide_delay_s), len(wait)) \
        + rng.uniform(*_span(al.prep_delay_s), len(wait))
    sim.stepping[:] = False
    sim.res.events.append((tau, "eskalacja - ogłoszono ewakuację całego terenu"))


def _local_step(sim, tau):
    A, ev = sim.A, sim.events
    if ev.escalate_at is not None and ev.escalate_at <= tau < ev.end:
        escalate(sim, tau)
        return
    # doszli na bezpieczne miejsce
    w = np.flatnonzero(sim.stepping)
    if len(w):
        arrived = w[(np.hypot(A.wx[w] - A.x[w], A.wy[w] - A.y[w]) < 0.6) | (A.state[w] != IDLE)
                    | (tau - sim.t_step[w] > 30.0)]          # nie może dojść (przeszkoda) - zostaje, gdzie jest
        stop = arrived[A.state[arrived] == IDLE]
        A.mode[stop] = 0
        A.v0eff[stop] = 0.0
        sim.stepping[arrived] = False
    # świadomi, którzy zostali: zagrożenie podeszło bliżej (rosnąca kałuża, nowe zdarzenie) -> odsuwają się
    aware = np.flatnonzero((A.state == IDLE) & (A.aw != AW_UNAWARE) & np.isinf(A.tmove) & ~A.gawking
                           & ~sim.stepping)
    step_away(sim, aware[~(tau - sim.t_step[aware] < 60.0)], tau)     # ponowna próba najwcześniej po 60 s
    # silnie przestraszeni (dym, huki) jednak idą do domu
    scared = aware[(A.p[aware] >= float(sim.cfg.alarm.local.leave_panic)) & (A.typ[aware] != T_IGNORER) & (A.state[aware] == IDLE)]
    A.tmove[scared] = tau + sim.rng2.uniform(0.0, 2.0, len(scared))
    sim.stepping[scared] = False
    # po wygaśnięciu wszystkich zdarzeń impreza wraca do normy
    if not sim.local_over and tau >= ev.end + 20.0:
        sim.local_over = True
        back = np.flatnonzero((A.state == IDLE) & (A.aw != AW_UNAWARE) & np.isinf(A.tmove) & ~sim.stepping)
        A.aw[back] = AW_UNAWARE
        A.gawking[back] = False
        A.mode[back] = 0
        A.v0eff[back] = 0.0
        sim.res.events.append((tau, f"zagrożenie minęło - {len(back)} os. wraca do zabawy"))


def step(sim, tau, dt):
    A, al, ev = sim.A, sim.cfg.alarm, sim.events
    rng = sim.rng2
    un = np.flatnonzero((A.aw == AW_UNAWARE) & (A.state == IDLE))
    glob = sim.t_global is not None and tau >= sim.t_global
    if glob:
        sim.res.events.append((tau, f"komunikat globalny (nieświadomych wcześniej: {len(un)})"))
        sim.t_global = None
    if len(un):
        m = np.zeros(len(un), dtype=bool)
        if tau >= ev.t0 and not ev.pa_failure:              # fala informacji / komunikacji
            R = float(al.info_speed_mps) * (tau - ev.t0)
            wave = A.dist_event[un] <= R
            if al.wave_range_m is not None:
                wave &= A.dist_event[un] <= float(al.wave_range_m) * sim.weather.visibility_factor
            if sim.local_mode:                              # małe zdarzenie: widzą je tylko pobliscy
                wave &= A.dist_event[un] <= float(ev.notice_radius) * sim.weather.visibility_factor
            m |= wave
        if glob:                                            # komunikat globalny
            m[:] = True
        wom = al.word_of_mouth
        mv = np.flatnonzero(A.state == MOVING)
        if len(mv) and float(wom.rate_per_s) > 0 and not m.all():
            tree = cKDTree(np.column_stack((A.x[mv], A.y[mv])))
            k = tree.query_ball_point(np.column_stack((A.x[un], A.y[un])), r=float(wom.radius_m),
                                      return_length=True)
            m |= rng.random(len(un)) < 1.0 - np.exp(-float(wom.rate_per_s) * k * dt)
        m |= A.smoke[un] > float(al.smoke_notice_conc)
        for z in ev.active_zones(tau):
            m |= np.hypot(A.x[un] - z["xy"][0], A.y[un] - z["xy"][1]) <= z["R"] + 3.0
        notice(sim, un[m], tau)
    A.aw[(A.aw == AW_NOTICED) & (A.t_decide <= tau)] = AW_DECIDED
    if sim.local_mode:
        _local_step(sim, tau)
    # ---- gapie
    A.gawking &= A.state == IDLE
    g = np.flatnonzero(A.gawking)
    sim.gawk_peak = max(sim.gawk_peak, len(g))
    if len(g):
        gk = sim.cfg.behaviour.gawkers
        watch = tau - A.t_notice[g]
        leave = (A.smoke[g] > float(gk.leave_smoke_conc)) | (A.p[g] > float(gk.leave_panic)) \
            | (watch > float(gk.max_watch_s))
        if len(g) < float(gk.leave_frac_of_peak) * sim.gawk_peak:
            leave |= watch > float(gk.min_watch_s)
        for z in ev.active_zones(tau):
            leave |= np.hypot(A.x[g] - z["xy"][0], A.y[g] - z["xy"][1]) <= z["R"] + 2.0
        tired = g[(A.mode[g] == 1) & (watch > 40.0)]        # nie doszedł na punkt (przeszkoda) - ogląda stąd
        A.mode[tired] = 0
        A.v0eff[tired] = 0.0
        L = g[leave]
        A.gawking[L] = False
        A.mode[L] = 0
        A.v0eff[L] = 0.0
        if sim.local_mode:          # małe zdarzenie: po obejrzeniu wracają do zabawy, do domu tylko przestraszeni
            L = L[A.p[L] > float(gk.leave_panic)]
        A.tmove[L] = tau + rng.uniform(0.0, 2.0, len(L))
