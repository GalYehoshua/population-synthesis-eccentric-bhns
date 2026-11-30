import numpy as np
import pytest

from bhns_scatter.physics.orbits import mutual_inclination


def test_coplanar_is_zero():
    assert mutual_inclination(0.3, 1.0, 0.3, 1.0) == pytest.approx(0.0, abs=1e-7)


def test_reference_plane_inner_orbit():
    # Inner orbit in reference plane: mutual inclination equals outer inclination.
    assert mutual_inclination(0.0, 0.0, 1.2, 2.5) == pytest.approx(1.2)


def test_opposite_nodes_add_inclinations():
    assert mutual_inclination(0.2, 0.0, 0.3, np.pi) == pytest.approx(0.5)


def test_symmetric():
    a = mutual_inclination(0.4, 0.1, 1.3, 2.0)
    b = mutual_inclination(1.3, 2.0, 0.4, 0.1)
    assert a == pytest.approx(b)
