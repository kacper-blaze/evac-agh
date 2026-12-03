"""Zmiana wyjścia według czasu dojścia i kolejki, bez znajomości wyniku symulacji."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evac.agents import EVACUATED, MOVING
from evac.choice import ExitForecast, replan
from evac.config import load_config
from evac.fields import Nav
from evac.geometry import Scene


class TwoGates:
    def __init__(self):
        self.allowed = np.array([True, True])

    def cost_at(self, x, y):
        return np.array([x + 1, 101 - x], dtype=float)

    def reachable_at(self, x, y):
        return np.broadcast_to(self.allowed[:, None], (2, len(x))).copy()


def crowd(n=150):
    cfg, _ = load_config(overrides={"hazard": {"enabled": False}, "exits": {"choice": {
        "mode": "softmax", "temperature_m": 0.001, "herding": {"weight_m": 0, "learn_prob": 0},
        "adaptive": {"enabled": True, "review_s": 0.001}}}})
    A = SimpleNamespace(n=n, x=np.full(n, 50.0), y=np.full(n, 20.0), vx=np.ones(n), vy=np.zeros(n),
                        state=np.full(n, MOVING), target=np.zeros(n, dtype=int), v0=np.full(n, 1.3),
                        p=np.zeros(n), inj=np.zeros(n), knows=np.ones((n, 2), dtype=bool),
                        gate_pen=np.zeros((n, 2)), stuck_t=np.zeros(n), n_switch=np.zeros(n, dtype=int),
                        t_exit=np.full(n, np.nan), exit_k=np.full(n, -1), redirected=np.zeros(n, dtype=bool),
                        last_choice_s=np.full(n, np.nan), last_switch_s=np.full(n, -np.inf),
                        choice_x=np.full(n, 50.0), choice_y=np.full(n, 20.0))
    sim = SimpleNamespace(cfg=cfg, A=A, K=2, open=np.ones(2, dtype=int), nav=TwoGates(), hurry=1,
                          weather=SimpleNamespace(speed_factor=1, visibility_factor=1), dose_mode=False,
                          scene=SimpleNamespace(bounds=(0, 0, 100, 40)), widths=np.ones(2), nq=np.zeros(2),
                          gate_bonus=np.zeros(2), gate_risk=np.zeros(2), queue_pen=np.zeros(2),
                          steward_gates=np.zeros(2, dtype=bool), rng2=np.random.default_rng(42))
    sim.destination_flags = lambda: sim.open
    return sim


def test_queue_reconsidered_without_hazard_or_being_stuck():
    sim = crowd()
    replan(sim, np.arange(sim.A.n), tau=20)
    counts = np.bincount(sim.A.target, minlength=2)
    assert (counts > 40).all(), counts
    assert 0 < (sim.A.n_switch > 0).sum() < sim.A.n
    assert (sim.A.stuck_t == 0).all()


def test_freed_gate_becomes_attractive_again():
    sim = crowd(240)
    A = sim.A
    A.target[60:] = 1
    group = np.arange(60)
    replan(sim, group, tau=20)
    assert (A.target[group] == 0).all()
    A.state[60:] = EVACUATED
    replan(sim, group, tau=22)
    assert (A.target[group] == 1).sum() > 5


def test_front_of_queue_does_not_detour_because_of_people_behind():
    sim = crowd(150)
    sim.A.x[:] = np.linspace(1, 70, sim.A.n)
    replan(sim, np.array([0]), tau=20)
    assert sim.A.target[0] == 0
    assert sim.A.n_switch[0] == 0


def test_cooldown_and_minimum_gain_prevent_back_and_forth():
    sim = crowd()
    A = sim.A
    replan(sim, np.arange(A.n), tau=20)
    switched = np.flatnonzero(A.target == 1)
    A.state[A.target == 0] = EVACUATED
    sim.gate_risk[1] = 30
    replan(sim, switched, tau=22)
    assert (A.target[switched] == 1).all()
    replan(sim, switched, tau=36)
    assert (A.target[switched] == 0).any()
    sim = crowd(1)
    sim.A.x[:] = 49
    replan(sim, np.array([0]), tau=20)
    assert sim.A.target[0] == 0  # oszczędność rzędu sekund nie wystarcza


def test_closed_gate_overrides_cooldown_and_no_route_is_not_invented():
    sim = crowd(10)
    sim.A.last_switch_s[:] = 100
    sim.open[0] = 0
    replan(sim, np.arange(10), tau=101, force=True)
    assert (sim.A.target == 1).all()
    sim.open[:] = 0
    replan(sim, np.arange(10), tau=102, force=True)
    assert (sim.A.target == -1).all()


@pytest.mark.parametrize("unknown", [True, False])
def test_unknown_or_unreachable_gate_is_not_selected(unknown):
    sim = crowd()
    if unknown:
        sim.A.knows[:, 1] = False
    else:
        sim.nav.allowed[1] = False
    replan(sim, np.arange(sim.A.n), tau=20)
    assert (sim.A.target == 0).all()


def test_net_progress_detects_shuffling_and_forced_checks_do_not_add_wait():
    sim = crowd(1)
    sim.cfg.exits.choice.adaptive.review_s = 1e20
    A = sim.A
    A.choice_x[:] = 45
    A.last_choice_s[:] = 0
    A.vx[:] = 2
    replan(sim, np.array([0]), tau=2)
    assert A.stuck_t[0] == 2
    replan(sim, np.array([0]), tau=3, force=True)
    assert A.stuck_t[0] == 2
    replan(sim, np.array([0]), tau=4)
    assert A.stuck_t[0] == 3


def test_information_scope_and_forecast_update_after_switch():
    sim = crowd()
    forecast = ExitForecast(sim, 0)
    idx = np.array([sim.A.n - 1])
    travel = sim.nav.cost_at(sim.A.x[idx], sim.A.y[idx]) / sim.A.v0[idx]
    eta = forecast.eta(idx, travel)
    assert eta[0, 0] > eta[1, 0] + 60
    forecast.switch(int(idx[0]), 0, 1, travel[1, 0])
    assert len(forecast.arrivals[0]) == sim.A.n - 1
    assert len(forecast.arrivals[1]) == 1
    sim.cfg.exits.choice.adaptive.information = "visible"
    eta = ExitForecast(sim, 0).eta(idx, travel)
    assert np.allclose(eta[0], eta[1])  # żadnej kolejki nie widać z 50 m


def test_panicked_people_still_reconsider_and_seed_is_reproducible():
    a, b = crowd(), crowd()
    a.A.p[:] = b.A.p[:] = 1
    replan(a, np.arange(a.A.n), tau=20)
    replan(b, np.arange(b.A.n), tau=20)
    assert (a.A.target == 1).any()
    assert np.array_equal(a.A.target, b.A.target)


def test_navigation_reachability_does_not_fill_across_fence():
    cfg, _ = load_config(overrides={"grid": {"wall_cell_m": 0.5, "nav_cell_m": 1}})
    scene = Scene({"granica": [[0, 0], [100, 0], [100, 40], [0, 40]],
                   "wyjscia": [{"id": "W1", "odcinek": [[0, 16], [0, 24]]},
                                {"id": "W2", "odcinek": [[100, 16], [100, 24]]}],
                   "przeszkody": [{"id": "P", "rodzaj": "płot", "linia": [[50, 0], [50, 40]], "grubosc_m": 1}]}, cfg)
    nav = Nav(scene, scene.wall_fields([1, 1]), [1, 1], cfg)
    x, y = np.array([25., 75.]), np.array([20., 20.])
    assert (nav.cost_at(x, y) < 1e6).all()  # stare wypełnienie kosztów nie dowodzi osiągalności
    assert np.array_equal(nav.reachable_at(x, y), [[True, False], [False, True]])
