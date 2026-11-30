import pytest

from bhns_scatter.mse_interface.settings import MSESettings


def test_defaults_are_batch_friendly():
    s = MSESettings()
    assert s.include_flybys is False
    assert s.verbose_flag == 0
    # Compact-object collisions at the physical radii (MSE's evolve_system uses 100x).
    assert s.compact_collision_radius_factor == 1.0


def test_dict_roundtrip():
    s = MSESettings(end_time=1e8, kick_distribution=3)
    assert MSESettings.from_dict(s.to_dict()) == s


def test_rejects_unknown_kick_distribution():
    with pytest.raises(ValueError):
        MSESettings(kick_distribution=9)
