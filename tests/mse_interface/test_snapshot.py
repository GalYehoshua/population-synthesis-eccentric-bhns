from types import SimpleNamespace

import numpy as np
import pytest

from bhns_scatter.mse_interface.snapshot import snapshot_from_particles
from bhns_scatter.physics.kerr import spin_frequency_from_chi
from bhns_scatter.tests.builders import BH, MS, NS, body, orbit, triple


class TestBody:
    def test_type_flags(self):
        assert body(0, 2.8, BH).is_bh and body(0, 2.8, BH).is_compact
        assert body(0, 1.4, NS).is_ns and not body(0, 1.4, NS).is_bh
        assert not body(0, 20.0, MS).is_compact

    def test_bh_chi_from_spin_vector(self):
        omega = spin_frequency_from_chi(2.8, 0.9)
        assert body(0, 2.8, BH, spin=(0.0, 0.0, omega)).chi == pytest.approx(0.9)

    def test_chi_only_for_bh(self):
        assert body(0, 1.4, NS, spin=(0.0, 0.0, 1.0)).chi is None


class TestOrbit:
    def test_periapsis(self):
        assert orbit(3, 0, 1, 10.0, 0.9).periapsis == pytest.approx(1.0)

    def test_angular_momentum_direction(self):
        assert np.allclose(orbit(3, 0, 1, 1.0, 0.0, incl=0.0).h_unit, (0, 0, 1))
        assert np.allclose(orbit(3, 0, 1, 1.0, 0.0, incl=np.pi / 2, lan=0.0).h_unit, (0, -1, 0))


class TestSnapshot:
    def test_hierarchy(self):
        s = triple()
        assert s.inner_orbit.index == 3
        assert s.outer_orbit.index == 4
        assert [b.index for b in s.inner_bodies] == [0, 1]
        assert s.tertiary.index == 2

    def test_mutual_inclination(self):
        assert triple(incl=(0.0, 1.2)).mutual_inclination == pytest.approx(1.2)

    def test_missing_outer_orbit(self):
        s = triple()
        s = s.__class__(time=0, bodies=s.bodies, orbits=s.orbits[:1], integration_flag=0, error_code=0)
        assert s.outer_orbit is None and s.tertiary is None and s.mutual_inclination is None

    def test_all_compact(self):
        assert not triple().all_compact
        assert triple(kws=(BH, NS, BH)).all_compact

    def test_bh_ns_pair(self):
        assert triple(kws=(BH, NS, MS)).inner_is_bh_ns
        assert triple(kws=(NS, BH, MS)).inner_is_bh_ns
        assert not triple(kws=(BH, BH, MS)).inner_is_bh_ns

    def test_summary_is_json_friendly(self):
        d = triple(t=5.0).summary()
        assert d["t"] == 5.0 and d["kw"] == [MS, MS, MS] and len(d["a"]) == 2


def test_snapshot_from_mse_like_particles():
    b = [SimpleNamespace(is_binary=False, index=i, mass=m, stellar_type=1, radius=0.1,
                         spin_vec_x=0.0, spin_vec_y=0.0, spin_vec_z=1.0) for i, m in enumerate((25, 15, 30))]
    inner = SimpleNamespace(is_binary=True, index=3, child1=b[0], child2=b[1], a=10.0, e=0.1, INCL=0.0, LAN=0.0)
    outer = SimpleNamespace(is_binary=True, index=4, child1=inner, child2=b[2], a=200.0, e=0.3, INCL=1.0, LAN=0.5)
    s = snapshot_from_particles([*b, inner, outer], time=1.0, integration_flag=0, error_code=0)
    assert s.inner_orbit.a == 10.0 and s.outer_orbit.child1 == 3
    assert s.bodies[2].mass == 30
    assert s.mutual_inclination == pytest.approx(1.0)
