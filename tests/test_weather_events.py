"""Niezależne czynniki, transport chmur, reakcja ludzi i skutki zdarzeń."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evac.agents import EVACUATED, FALLEN, IDLE, INJ_SEVERE, MOVING, SHELTERED
from evac.config import load_config
from evac.fields import SmokeAdv
from evac.sim import Simulation
from evac.stats import summarize
from evac.weather import Wind, zone_distance
from run import make_tag
from run_matrix import aggregate

SCENARIO = os.path.join(os.path.dirname(__file__), "..", "scenarios", "etap2.yaml")


@pytest.fixture
def map_path(tmp_path):
    data = {"granica": [[0, 0], [40, 0], [40, 40], [0, 40]],
            "wyjscia": [{"id": "W1", "odcinek": [[0, 16], [0, 24]]},
                         {"id": "W2", "odcinek": [[40, 16], [40, 24]]}],
            "tunele": [{"wyjscie": "W1", "wektor": [-4, 0]},
                       {"wyjscie": "W2", "wektor": [4, 0]}]}
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def simulation(path, weather="bez_wiatru", events=None, over=None, backend="numpy"):
    opts = {"seed": 13, "agents": {"count": 30, "party_phase_s": 0, "group_share": 0},
            "grid": {"wall_cell_m": 0.5, "nav_cell_m": 1},
            "sim": {"dt_s": 0.02, "coarse_dt_s": 0.2, "t_max_s": 0.6},
            "alarm": {"mode": "staged", "global_delay_s": [20, 20]},
            "behaviour": {"ignore_alarm_share": 0, "panic_initial_share": 0},
            "exits": {"choice": {"mode": "softmax", "herding": {"weight_m": 0}, "temperature_m": 0.001}},
            "events": events if events is not None else [{"type": "fire", "xy": [20, 20]}]}
    from evac.config import _merge
    cfg, _ = load_config(overrides=_merge(opts, over or {}), weather=weather)
    return Simulation(cfg, path, backend=backend, record=False)


def test_factors_are_independent():
    for map_name in ("plot_gora", "plot_dol", "oba_ploty", "bez_plotow"):
        for event in ("pozar", "wybuch", "gaz", "huk", "pakunek", "konstrukcja", "tlum", "burza", "zlozone"):
            for weather in ("bez_wiatru", "deszcz", "ciemnosc", "zmiana_wiatru"):
                cfg, raw = load_config(SCENARIO, map_name=map_name, event=event, weather=weather)
                assert raw["events"] == raw["event_presets"][event]
                assert cfg.map == raw["map_presets"][map_name]
                assert cfg.weather_name == weather and cfg.weather.enabled
    with pytest.raises(KeyError, match="Nieznana pogoda"):
        load_config(weather="nieznana")
    cfg, _ = load_config(SCENARIO, weather="deszcz", sets=["weather.rain.intensity=0.25"])
    assert cfg.weather.rain.intensity == 0.25


def test_wind_schedule_and_reproducible_slow_direction():
    cfg, _ = load_config(weather="zmiana_wiatru")
    wind = Wind(cfg.weather.wind, 3)
    assert np.allclose(wind.step(0, 0.25), [1.5, 0])
    assert np.allclose(wind.step(119.75, 0.25), [1.5, 0])
    assert np.allclose(wind.step(120, 0.25), [0, 1.5])
    cfg, _ = load_config(weather="wiatr_zmienny")
    a, b = Wind(cfg.weather.wind, 7), Wind(cfg.weather.wind, 7)
    path = np.array([a.step(t, 0.25).copy() for t in np.arange(0, 10, 0.25)])
    other = np.array([b.step(t, 0.25).copy() for t in np.arange(0, 10, 0.25)])
    assert np.array_equal(path, other)
    assert np.allclose(np.linalg.norm(path, axis=1), 1.5)
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 0.5


def test_transport_follows_changing_wind_and_rain_reduces_emission(map_path):
    dry = simulation(map_path, "wiatr", over={"hazard": {"growth_s": 0, "blocked_by_buildings": False},
                                             "weather": {"wind": {"schedule": [{"t_s": 3, "to_deg": 90}]}}})
    sm = dry.smoke
    for t in np.arange(0, 3, 0.1):
        dry.weather.wind.step(t, 0.1)
        sm.step(0.1, t)
    x = sm.x0 + (np.arange(sm.nx) + 0.5) * sm.h
    y = sm.y0 + (np.arange(sm.ny) + 0.5) * sm.h
    assert (sm.c.sum(axis=0) * x).sum() / sm.c.sum() > 21
    for t in np.arange(3, 6, 0.1):
        dry.weather.wind.step(t, 0.1)
        sm.step(0.1, t)
    assert (sm.c.sum(axis=1) * y).sum() / sm.c.sum() > 22
    assert np.isfinite(sm.c).all() and (sm.c >= 0).all()
    wet = simulation(map_path, "deszcz", over={"hazard": {"growth_s": 0}})
    calm = simulation(map_path, "bez_wiatru", over={"hazard": {"growth_s": 0}})
    wet.smoke.step(0.2, 0)
    calm.smoke.step(0.2, 0)
    assert wet.smoke.c.sum() < calm.smoke.c.sum()


def test_fire_elongates_downwind_and_rain_slows_growth(map_path):
    windy = simulation(map_path, "wiatr")
    wet = simulation(map_path, "deszcz")
    calm = simulation(map_path)
    z = windy.active_zones(60)[0]
    assert z["major"] > z["R"]
    assert z["xy"][0] > 20
    assert zone_distance(z, 25.0, 20.0) < zone_distance(z, 15.0, 20.0)
    assert wet.active_zones(60)[0]["R"] < calm.active_zones(60)[0]["R"]
    assert wet.smoke._src_factor(10) < calm.smoke._src_factor(10) < windy.smoke._src_factor(10)


def test_rain_darkness_and_shelter_reaction(map_path):
    dry, wet, dark = simulation(map_path), simulation(map_path, "deszcz"), simulation(map_path, "ciemnosc")
    assert np.allclose(wet.A.r - dry.A.r, 0.08)
    assert dark.A.knows.sum() < dry.A.knows.sum()
    assert dark.weather.visibility_factor == pytest.approx(0.35)
    # Pod dachem agent czeka dłużej przed wyjściem na deszcz.
    assert wet.weather.reaction_delay(np.array([-2, 20]), np.array([20, 20])).tolist() == [10, 4]
    for sim in (dry, wet, dark):
        sim._alarm(0)
        sim.A.state[:] = MOVING
        sim._psychology(0, 0.2)
    assert wet.A.v0eff.mean() < dry.A.v0eff.mean()
    assert dark.A.v0eff.mean() < dry.A.v0eff.mean()
    assert wet.weather.covered(wet.A.x, wet.A.y).mean() > 0.4


def test_hazard_changes_gate_without_waiting_for_jam(map_path):
    sim = simulation(map_path)
    A = sim.A
    A.x[:] = A.y[:] = 20
    A.state[:] = MOVING
    A.knows[:] = True
    A.target[:] = 0
    # Tylko zachodnia brama staje się niebezpieczna; agent jeszcze się nie zatrzymał.
    sim.gate_risk[:] = [100, 0]
    sim._replan(np.arange(A.n), tau=10)
    assert (A.target == 1).all()
    assert (A.n_switch == 1).all()
    sim.gate_risk[:] = [0, 100]
    sim._replan(np.arange(A.n), tau=12)
    assert (A.target == 0).all()
    assert (A.n_switch == 2).all()


@pytest.mark.parametrize("backend", ["numpy", "loops"])
def test_storm_arrives_under_roof_without_counting_as_evacuation(map_path, backend):
    sim = simulation(map_path, "deszcz", events=[{"type": "storm"}], backend=backend)
    sim.A.x[:] = -2
    sim.A.y[:] = np.linspace(17, 23, sim.A.n)
    sim._alarm(0)
    sim.events.step(0, 0.2)
    sim.A.state[:] = MOVING
    sim._shelter_arrivals(0)
    assert (sim.A.state == SHELTERED).all()
    before = sim.A.x.copy()
    sim.phys.step(0)
    assert np.array_equal(sim.A.x, before)
    sim._stats(0)
    result = summarize(sim.res)
    assert result["w_schronieniu"] == sim.A.n
    assert result["ewakuowani"] == 0 and result["nie_wyszli_pozostali"] == 0


def test_explosion_collapse_gas_and_initial_crowd(map_path):
    for kind in ("explosion", "collapse"):
        sim = simulation(map_path, events=[{"type": kind, "xy": [20, 20], "casualties": 4, "severe_share": 0.5}])
        sim.A.x[:] = 20 + np.arange(sim.A.n) * 0.1
        sim.A.y[:] = 20
        sim._alarm(0)
        sim.events.step(0, 0.2)
        assert (sim.A.inj > 0).sum() == 4
        assert (sim.A.inj == INJ_SEVERE).sum() == 2
        assert (sim.A.state == FALLEN).sum() == 2
        if kind == "collapse":
            assert sim.wf.walk[sim.scene.cell_of(20, 20)] == 0
        assert sim.smoke is None
    gas = simulation(map_path, "wiatr", events=[{"type": "gas", "xy": [20, 20]}])
    assert gas.smoke is None and isinstance(gas.gas, SmokeAdv)
    gas.run()
    assert gas.gas.c.sum() > 0
    assert gas.gas.decay < gas.cfg.hazard.decay_per_s * 3
    assert np.allclose(gas.gas.wind, [1.5 * gas.cfg.gas.wind_factor, 0])
    crowd = simulation(map_path, events=[{"type": "crowd", "xy": [20, 20], "share": 1, "radius_m": 5}])
    assert crowd.smoke is None and crowd.gas is None
    assert np.hypot(crowd.A.x - 20, crowd.A.y - 20).mean() < 5
    assert not crowd.active_zones(0)


def test_pa_failure_obeys_event_time(map_path):
    sim = simulation(map_path, events=[{"type": "fire", "xy": [20, 20]}, {"type": "pa_failure", "t_s": 5}])
    sim._alarm(0)
    sim.events.step(0, 0.2)
    assert not sim.events.pa_failure and sim.t_global == 20
    sim.events.step(5, 0.2)
    assert sim.events.pa_failure and sim.t_global is None


def test_matrix_keeps_maps_weathers_and_events_separate():
    rows = [{"mapa": m, "scenariusz_bram": "normalny", "zestaw_zdarzen": e,
             "pogoda": w, "N": 10, "odsetek_ewakuowanych_%": val}
            for m in ("a", "b") for e in ("pozar", "huk") for w in ("deszcz", "wiatr") for val in (20, 40)]
    agg = aggregate(rows)
    assert len(agg) == 8
    assert all(r["ziaren"] == 2 and r["odsetek_ewakuowanych_%"] == 30 for r in agg)
    a, _ = load_config(SCENARIO, weather="deszcz", event="huk", map_name="plot_gora")
    b, _ = load_config(SCENARIO, weather="wiatr", event="huk", map_name="plot_gora")
    assert make_tag(a) != make_tag(b)


def test_unreachable_gates_do_not_get_selected(map_path):
    from evac.choice import _sample, _share_grid, _totals
    sim = simulation(map_path)
    sim.open[:] = 0
    total, _, _, feasible = _totals(sim, np.arange(sim.A.n), _share_grid(sim), first=True)
    assert not feasible.any()
    assert (_sample(sim, total, 1) == -1).all()


def test_new_events_and_fire_ellipse_render(map_path, tmp_path):
    from evac.render import render_video
    events = [{"type": "fire", "xy": [20, 20]}, {"type": "gas", "xy": [20, 20]},
              {"type": "explosion", "xy": [20, 20]}, {"type": "bang", "xy": [20, 20]},
              {"type": "collapse", "xy": [10, 10], "r0_m": 1},
              {"type": "package", "xy": [5, 30], "r0_m": 1},
              {"type": "crowd", "xy": [30, 30], "share": 0.1}]
    sim = simulation(map_path, "wiatr", events=events)
    sim.record = True
    res = sim.run()
    assert res.frames[-1]["fire_zones"]
    assert res.frames[-1]["smoke"].any()
    assert os.path.isfile(render_video(res, str(tmp_path / "weather.mp4"), fps=2, dpi=30))


def test_rain_large_population_starts_without_body_overlap():
    from scipy.spatial import cKDTree
    from run import resolve_map
    cfg, _ = load_config(SCENARIO, weather="deszcz_i_wiatr", event="pozar")
    sim = Simulation(cfg, resolve_map(cfg, SCENARIO), backend="numpy", record=False)
    A = sim.A
    pos = np.column_stack((A.x, A.y))
    pairs = cKDTree(pos).query_pairs(2 * A.r.max() + 0.02, output_type="ndarray")
    i, j = pairs.T
    assert (np.linalg.norm(pos[i] - pos[j], axis=1) >= A.r[i] + A.r[j] + 0.02).all()


def test_adaptive_choice_integrates_with_full_simulation(map_path):
    sim = simulation(map_path, events=[{"type": "bang", "xy": [20, 20]}], over={
        "alarm": {"decide_delay_s": [0, 0], "prep_delay_s": [0, 0]},
        "sim": {"t_max_s": 2}, "exits": {"choice": {"adaptive": {"enabled": True}}}})
    result = sim.run()
    assert np.isfinite(sim.A.x).all() and np.isfinite(sim.A.y).all()
    assert (sim.A.target >= 0).all()
    assert np.isfinite(sim.A.last_switch_s).all()
    assert summarize(result)["wybor_adaptacyjny"] == 1
    assert sum(result.ts[-1][f"heading_{e}"] for e in result.exit_ids) == result.ts[-1]["moving"]
