import numpy as np
import pytest

from task2drone.cave_evolution import (
    MOUNTS,
    Genome,
    build_candidate,
    initial_population,
    next_population,
)
from task2drone.cave_live_study import CASES


def test_continuous_arm_build_changes_inertia_and_preserves_sensor_assembly():
    spec = CASES["shaft_dark"]
    _, compact = build_candidate(Genome(0.105, "depth_thermal"), spec)
    _, midpoint = build_candidate(Genome(0.1125, "depth_thermal"), spec)
    assert midpoint.arm_length_m == 0.1125
    assert midpoint.components == compact.components
    assert midpoint.total_mass_kg == pytest.approx(compact.total_mass_kg + 0.020)
    assert midpoint.inertia_diagonal_kg_m2[2] > compact.inertia_diagonal_kg_m2[2]


def test_population_covers_sensor_types_and_mutates_real_valued_arms():
    rng = np.random.default_rng(24)
    initial = initial_population(rng)
    assert len(initial) == 4
    assert {g.bundle for g in initial} == set(MOUNTS)
    elite, runner_up = initial[:2]
    nxt = next_population(rng, elite, runner_up)
    assert nxt[0] == elite
    assert len(set(nxt)) == 4
    assert all(0.105 <= g.arm_m <= 0.150 for g in nxt)
    assert all(g.arm_m not in (0.105, 0.120, 0.150) for g in nxt)
