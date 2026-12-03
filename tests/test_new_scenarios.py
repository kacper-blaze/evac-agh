"""Scenariusze z zajęć: spirytus, wybuch gazu, petardy, wiele ognisk, koparka, grill + fajerwerki, ślisko."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evac.agents import FALLEN, INJ_LIGHT, MOVING
from evac.config import _merge, load_config
from evac.engine import P_PTHR, P_TAU
from evac.sim import Simulation

SCENARIO = os.path.join(os.path.dirname(__file__), "..", "scenarios", "etap2.yaml")
NEW_EVENTS = ("spirytus", "wybuch_gazu", "petardy", "wiele_ognisk", "grill_fajerwerki", "koparka", "sama_koparka")


@pytest.fixture
def map_path(tmp_path):
    # ściana w środku (x = 20, y 0..30) - pojazd musi ją objechać od północy
    data = {"granica": [[0, 0], [40, 0], [40, 40], [0, 40]],
            "wyjscia": [{"id": "W1", "odcinek": [[0, 16], [0, 24]]},
                        {"id": "W2", "odcinek": [[40, 16], [40, 24]]}],
            "przeszkody": [{"id": "M1", "obrys": [[19.5, 0], [20.5, 0], [20.5, 30], [19.5, 30]]}],
            "grille": [{"id": "G1", "xy": [8, 8]}, {"id": "G2", "xy": [32, 8]}, {"id": "G3", "xy": [8, 34]}]}
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def simulation(path, events, weather="bez_wiatru", over=None):
    opts = {"seed": 13, "agents": {"count": 30, "party_phase_s": 0, "group_share": 0},
            "grid": {"wall_cell_m": 0.5, "nav_cell_m": 1},
            "sim": {"dt_s": 0.02, "coarse_dt_s": 0.2, "t_max_s": 0.6},
            "alarm": {"mode": "staged", "global_delay_s": [20, 20]},
            "behaviour": {"ignore_alarm_share": 0, "panic_initial_share": 0},
            "exits": {"choice": {"mode": "softmax"}},
            "events": events}
    cfg, _ = load_config(overrides=_merge(opts, over or {}), weather=weather)
    return Simulation(cfg, path, backend="numpy", record=False)


def test_presets_load():
    for event in NEW_EVENTS:
        cfg, raw = load_config(SCENARIO, event=event)
        assert raw["events"] == raw["event_presets"][event]
    cfg, _ = load_config(SCENARIO, event="pozar", weather="slisko")
    assert cfg.weather.ice.level == 1.0 and cfg.weather.enabled


def test_count_uses_distinct_grills_and_prev_reuses_place(map_path):
    sim = simulation(map_path, [{"type": "fire", "at": "grill", "count": 3, "t_spread_s": 30},
                                {"type": "firecrackers", "at": "prev", "count": 5, "duration_s": 10, "spread_m": 3}])
    fires = sim.events.fires
    assert len(fires) == 3
    assert len({tuple(f["xy"]) for f in fires}) == 3
    assert fires[0]["t"] == 0 and all(0 <= f["t"] <= 30 for f in fires)
    bangs = sim.events.bangs
    assert len(bangs) == 5 and bangs[0]["t"] == 0 and max(b["t"] for b in bangs) <= 10
    assert all(np.hypot(*(b["xy"] - fires[-1]["xy"])) <= 3 + 1e-9 for b in bangs)
    sim2 = simulation(map_path, [{"type": "explosion", "at": "grill"}, {"type": "fire", "t_s": 2, "at": "prev"}])
    assert np.allclose(sim2.events.zones[0]["xy"], sim2.events.fires[0]["xy"])


def test_firecracker_panic_and_casualty(map_path):
    sim = simulation(map_path, [{"type": "firecrackers", "xy": [30, 20], "count": 1, "spread_m": 0,
                                 "casualty_prob": 1.0, "panic_peak": 0.5}])
    sim.A.x[0], sim.A.y[0] = 30.2, 20
    sim.A.x[1:], sim.A.y[1:] = 5 + np.arange(sim.A.n - 1) * 0.5, 38
    p0 = sim.A.p.copy()
    sim._alarm(0)
    sim.events.step(0, 0.2)
    assert sim.A.inj[0] == INJ_LIGHT and (sim.A.inj > 0).sum() == 1
    assert sim.A.p[0] > p0[0]


def test_spill_grows_then_burns_out(map_path):
    sim = simulation(map_path, [{"type": "spill", "xy": [30, 20], "r0_m": 0.5, "growth_mps": 0.5,
                                 "r_max_m": 3, "burnout_s": 10}])
    sim._alarm(0)
    for tau in (0, 2, 9):
        sim.events.step(tau, 0.2)
    z = sim.events.zones[0]
    assert z["R"] == 3 and sim.active_zones(9)
    sim.events.step(10, 0.2)
    assert z["R"] == 0 and not sim.events.active_zones(10)


def test_vehicle_drives_around_wall_and_hits_person(map_path):
    sim = simulation(map_path, [{"type": "vehicle", "from": [10, 10], "to": [30, 10], "speed_mps": 5,
                                 "radius_m": 1.0, "severe_share": 0}])
    v = sim.events.vehicles[0]
    sc = sim.scene
    j, i = sc.cell_of(v["path"][:, 0], v["path"][:, 1])
    assert (sim.wf.walk[j, i] > 0).all()               # trasa nie przechodzi przez ścianę
    assert v["path"][:, 1].max() > 30                  # objeżdża ścianę od północy
    assert v["cum"][-1] > 40
    sim.A.x[:], sim.A.y[:] = 5, 38                     # wszyscy z dala od trasy...
    k = int(np.argmin(np.hypot(*(v["path"] - [20, 33]).T)))
    sim.A.x[0], sim.A.y[0] = v["path"][k]              # ...poza jedną osobą na drodze
    sim._alarm(0)
    tau = 0.0
    while not v["finished"]:
        sim.events.step(tau, 0.2)
        tau += 0.2
    assert np.allclose(v["xy"], [30, 10], atol=1e-6)
    assert v["hits"] == 1 and sim.A.state[0] == FALLEN and sim.A.inj[0] >= INJ_LIGHT
    assert sim.events.active_zones(tau)                # zaparkowana koparka nadal jest przeszkodą


def test_slippery_ground(map_path):
    dry = simulation(map_path, [{"type": "fire", "xy": [30, 20]}])
    ice = simulation(map_path, [{"type": "fire", "xy": [30, 20]}], weather="slisko",
                     over={"weather": {"ice": {"slip_rate_per_s": 1.0}}})
    assert ice.weather.speed_factor < dry.weather.speed_factor
    assert ice.phys.P[P_TAU] > dry.phys.P[P_TAU]
    assert ice.phys.P[P_PTHR] < dry.phys.P[P_PTHR]
    A = ice.A
    A.state[:] = MOVING
    A.vx[:] = 2.0
    A.vy[:] = 0.0
    for _ in range(10):
        ice._slips(0.0, 0.2)
    assert ice.n_slips > 0 and (A.state == FALLEN).sum() == ice.n_slips
    dry.A.state[:] = MOVING
    dry.A.vx[:] = 2.0
    dry._slips(0.0, 0.2)
    assert dry.n_slips == 0


def test_local_response_keeps_party_going(map_path):
    local = {"type": "fire", "xy": [30, 20], "burnout_s": 2, "response": "local", "safe_radius_m": 6,
             "notice_radius_m": 10, "leave_share": 0.0}
    over = {"agents": {"count": 60}, "sim": {"t_max_s": 120}, "behaviour": {"gawkers": {"share": 0}}}
    sim = simulation(map_path, [local], over=over)
    assert sim.local_mode and sim.events.end == 2
    A = sim.A
    A.x[:30], A.y[:30] = 5 + np.arange(30) % 6, 30 + np.arange(30) // 6 * 1.5     # daleko (ok. 25 m)
    A.x[30:], A.y[30:] = 30 + np.cos(np.arange(30)) * 3, 20 + np.sin(np.arange(30)) * 3   # blisko pożaru
    res = sim.run()
    assert sim.t_global is None                        # bez komunikatu o ewakuacji
    assert (A.state == 2).sum() == 0                   # nikt nie poszedł do bramy
    assert sim.stepped[30:].sum() > 0 and sim.stepped[:30].sum() == 0
    near = np.hypot(A.x[30:] - 30, A.y[30:] - 20)
    assert np.median(near) > 5                         # odsunęli się od ognia
    assert sim.local_over and res.t_end < 120          # po zagrożeniu symulacja kończy się sama
    assert res.extra["reakcja"] == "lokalna"


def test_local_response_escalates_to_evacuation(map_path):
    ev = {"type": "fire", "xy": [30, 20], "response": "local", "escalate_after_s": 1, "notice_radius_m": 5}
    sim = simulation(map_path, [ev], over={"sim": {"t_max_s": 300}})
    res = sim.run()
    assert res.extra["eskalacja_s"] != "" and not sim.local_mode
    assert (sim.A.state == 2).sum() == sim.A.n         # po eskalacji wszyscy ewakuowani


def test_mixed_events_mean_full_evacuation(map_path):
    sim = simulation(map_path, [{"type": "spill", "xy": [30, 20], "response": "local"},
                                {"type": "explosion", "xy": [10, 10]}])
    assert not sim.events.local_only and not sim.local_mode


def test_run_writes_per_scenario_folder(tmp_path):
    from run import main
    main([SCENARIO, "--event", "spirytus", "--n", "40", "--tmax", "1", "--party", "0", "--no-video",
          "--backend", "numpy", "--out", str(tmp_path), "--tag", "t1"])
    assert os.path.isfile(tmp_path / "t1" / "t1_summary.csv")
    assert not list(tmp_path.glob("*.csv"))


def test_new_scenarios_run_and_render(map_path, tmp_path):
    from evac.render import render_video
    from evac.stats import summarize
    events = [{"type": "fire", "at": "grill"},
              {"type": "firecrackers", "t_s": 0.2, "at": "prev", "count": 3, "duration_s": 0.3},
              {"type": "spill", "xy": [30, 30]},
              {"type": "vehicle", "from": [10, 10], "to": [30, 10]}]
    sim = simulation(map_path, events, weather="slisko")
    sim.record = True
    res = sim.run()
    assert res.frames[-1]["vehicles"][0] is not None
    s = summarize(res)
    assert {"poslizgniecia", "potraceni_przez_pojazd", "slisko_poziom"} <= set(s)
    assert os.path.isfile(render_video(res, str(tmp_path / "new.mp4"), fps=2, dpi=30))
