import numpy as np
import pytest

from bhns_scatter.sampling.distributions import (
    Fixed,
    IsotropicInclination,
    LogUniform,
    Uniform,
    make_distribution,
)

N = 20_000


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def draw(dist, rng, n=N):
    return np.array([dist.sample(rng) for _ in range(n)])


class TestUniform:
    def test_samples_within_bounds(self, rng):
        x = draw(Uniform(2.0, 5.0), rng)
        assert x.min() >= 2.0 and x.max() <= 5.0

    def test_mean(self, rng):
        assert draw(Uniform(2.0, 5.0), rng).mean() == pytest.approx(3.5, abs=0.03)

    def test_pdf(self):
        d = Uniform(2.0, 5.0)
        assert d.pdf(3.0) == pytest.approx(1.0 / 3.0)
        assert d.pdf(6.0) == 0.0

    def test_invalid_bounds(self):
        with pytest.raises(ValueError):
            Uniform(5.0, 2.0)


class TestLogUniform:
    def test_log_is_uniform(self, rng):
        x = draw(LogUniform(1.0, 100.0), rng)
        assert x.min() >= 1.0 and x.max() <= 100.0
        # median of log-uniform on [1, 100] is 10
        assert np.median(x) == pytest.approx(10.0, rel=0.05)

    def test_pdf_normalised(self):
        d = LogUniform(1.0, 100.0)
        grid = np.linspace(1.0, 100.0, 200_001)
        assert np.trapezoid(d.pdf(grid), grid) == pytest.approx(1.0, rel=1e-4)

    def test_requires_positive_low(self):
        with pytest.raises(ValueError):
            LogUniform(0.0, 10.0)


class TestFixed:
    def test_always_same(self, rng):
        assert set(draw(Fixed(0.02), rng, n=10)) == {0.02}

    def test_pdf_is_unit_weight(self):
        assert Fixed(0.02).pdf(0.02) == 1.0
        assert Fixed(0.02).pdf(0.03) == 0.0


class TestIsotropicInclination:
    def test_full_sphere_cos_uniform(self, rng):
        i = draw(IsotropicInclination(0.0, np.pi), rng)
        assert np.cos(i).mean() == pytest.approx(0.0, abs=0.02)
        # isotropic: P(cos i in [-0.5, 0.5]) = 0.5
        assert np.mean(np.abs(np.cos(i)) < 0.5) == pytest.approx(0.5, abs=0.02)

    def test_window_bounds(self, rng):
        i = draw(IsotropicInclination(0.7, 2.4), rng)
        assert i.min() >= 0.7 and i.max() <= 2.4

    def test_pdf_normalised(self):
        d = IsotropicInclination(0.7, 2.4)
        grid = np.linspace(0.7, 2.4, 100_001)
        assert np.trapezoid(d.pdf(grid), grid) == pytest.approx(1.0, rel=1e-6)

    def test_invalid_bounds(self):
        with pytest.raises(ValueError):
            IsotropicInclination(-0.1, 1.0)


class TestFactory:
    def test_builds_from_spec(self):
        assert make_distribution({"type": "uniform", "low": 1, "high": 2}) == Uniform(1, 2)
        assert make_distribution({"type": "fixed", "value": 3}) == Fixed(3)

    def test_unknown_type(self):
        with pytest.raises(ValueError, match="Unknown distribution"):
            make_distribution({"type": "gaussian"})
