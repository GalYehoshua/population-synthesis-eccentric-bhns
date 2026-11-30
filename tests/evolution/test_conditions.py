import numpy as np
import pytest

from bhns_scatter.evolution.conditions import (
    RunSettings,
    check_bhns_eccentricity,
    check_compact_pair,
    check_error,
    check_merger,
    check_unbound,
    check_zlk_viability,
    classify_bhns_merger,
    spin_orbit_angle,
)
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.mse_interface.snapshot import Snapshot
from bhns_scatter.physics.kerr import spin_frequency_from_chi
from bhns_scatter.physics.tidal import NeutronStar
from bhns_scatter.tests.builders import BH, MS, NS, body, collision_event, orbit, triple

SETTINGS = RunSettings()


@pytest.mark.parametrize("ecc,expected", [(0.79, False), (0.8, False), (0.800001, True), (1.01, False)])
@pytest.mark.parametrize("kws", [(BH, NS, MS), (NS, BH, MS)])
def test_eccentric_stop_is_strict_and_does_not_wait_for_tertiary(ecc, expected, kws):
    snap = triple(kws=kws, e=(ecc, 0.1))
    result = check_bhns_eccentricity(snap, RunSettings(bhns_eccentricity_threshold=0.8))
    assert (result is not None) is expected
    if expected:
        assert result[0] is Outcome.BHNS_ECCENTRIC
        assert result[1]["eccentricity"] == ecc
        assert result[1]["detection"] == "evolution-checkpoint"


def test_eccentric_stop_disabled_by_default_and_requires_bh_ns():
    assert check_bhns_eccentricity(triple(kws=(BH, NS, MS), e=(0.9, 0.1)), SETTINGS) is None
    for kws in ((BH, BH, MS), (NS, NS, MS), (BH, MS, NS)):
        assert check_bhns_eccentricity(
            triple(kws=kws, e=(0.9, 0.1)), RunSettings(bhns_eccentricity_threshold=0.8),
        ) is None


@pytest.mark.parametrize("ecc,detected", [(0.9, False), (0.900001, True)])
def test_e09_threshold_is_strict(ecc, detected):
    snap = triple(kws=(BH, NS, MS), e=(ecc, 0.1))
    result = check_bhns_eccentricity(snap, RunSettings(bhns_eccentricity_threshold=0.9))
    assert (result is not None) is detected


@pytest.mark.parametrize("value", [-0.1, 1, float("nan"), True])
def test_invalid_eccentricity_threshold(value):
    with pytest.raises(ValueError, match="bhns_eccentricity_threshold"):
        RunSettings(bhns_eccentricity_threshold=value)


def test_eccentricity_settings_roundtrip_preserves_disabled_legacy_shape():
    assert "bhns_eccentricity_threshold" not in RunSettings().to_dict()
    enabled = RunSettings(bhns_eccentricity_threshold=0.8)
    assert RunSettings.from_dict(enabled.to_dict()) == enabled


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf"), True])
def test_invalid_compact_checkpoint_interval(interval):
    with pytest.raises(ValueError, match="compact_checkpoint_interval_yr"):
        RunSettings(compact_checkpoint_interval_yr=interval)


def test_compact_checkpoint_settings_preserve_legacy_shape():
    assert "compact_checkpoint_interval_yr" not in RunSettings().to_dict()
    enabled = RunSettings(compact_checkpoint_interval_yr=10.0)
    assert RunSettings.from_dict(enabled.to_dict()) == enabled


def spin(m, chi, direction=(0, 0, 1)):
    return tuple(spin_frequency_from_chi(m, chi) * np.asarray(direction, float))


class TestError:
    def test_ok(self):
        assert check_error(triple()) is None

    @pytest.mark.parametrize("code", [35, 36])
    def test_wall_time(self, code):
        assert check_error(triple(error_code=code))[0] is Outcome.WALL_TIME

    def test_other_error(self):
        out, details = check_error(triple(error_code=24))
        assert out is Outcome.ERROR and details["error_code"] == 24


class TestUnbound:
    def test_bound(self):
        assert check_unbound(triple()) is None

    def test_outer_orbit_lost(self):
        s = triple()
        s = Snapshot(s.time, s.bodies, s.orbits[:1], 0, 0)
        assert check_unbound(s)[0] is Outcome.DISRUPTED

    def test_merged_system_is_not_unbound(self):
        s = Snapshot(0.0, (body(0, 3.0, BH), body(2, 30.0, MS)), (orbit(5, 0, 2, 100.0, 0.1),), 0, 0)
        assert check_unbound(s) is None


class TestCompactPair:
    def test_waits_while_stars_remain(self):
        assert check_compact_pair(triple(kws=(BH, MS, MS))) is None

    def test_bh_ns_ok(self):
        assert check_compact_pair(triple(kws=(BH, NS, MS))) is None

    def test_bh_bh_rejected(self):
        out, details = check_compact_pair(triple(kws=(BH, BH, MS)))
        assert out is Outcome.WRONG_REMNANTS
        assert details["inner_types"] == [BH, BH]


class TestZLKViability:
    def compact(self, **kw):
        defaults = dict(kws=(BH, NS, BH), masses=(2.8, 1.4, 8.0), a=(1.0, 20.0), e=(0.1, 0.3), incl=(0.0, np.radians(85)))
        defaults.update(kw)
        return triple(**defaults)

    def test_viable(self):
        assert check_zlk_viability(self.compact(), end_time=1e10, settings=SETTINGS) is None

    def test_outside_window_and_weak_octupole(self):
        s = self.compact(incl=(0.0, np.radians(10)), e=(0.1, 0.0))
        out, details = check_zlk_viability(s, 1e10, SETTINGS)
        assert out is Outcome.ZLK_INACTIVE and details["reason"] == "inclination"

    def test_octupole_rescues_low_inclination(self):
        s = self.compact(incl=(0.0, np.radians(30)), a=(1.0, 8.0), e=(0.1, 0.7))
        assert check_zlk_viability(s, 1e10, SETTINGS) is None

    def test_too_slow(self):
        # t_ZLK ~ 3e8 yr > remaining 1e8 yr
        out, details = check_zlk_viability(self.compact(a=(1.0, 2000.0)), 1e8, SETTINGS)
        assert out is Outcome.ZLK_INACTIVE and details["reason"] == "timescale"

    def test_quenched_by_1pn(self):
        out, details = check_zlk_viability(self.compact(a=(0.01, 2.0)), 1e10, SETTINGS)
        assert out is Outcome.ZLK_INACTIVE and details["reason"] == "1pn_quenched"

    def test_can_be_disabled(self):
        s = self.compact(a=(1.0, 2000.0))
        assert check_zlk_viability(s, 1e8, RunSettings(check_zlk_viability=False)) is None


class TestSpinOrbitAngle:
    def test_aligned(self):
        bh = body(0, 2.8, BH, spin=spin(2.8, 0.9))
        assert spin_orbit_angle(bh, orbit(3, 0, 1, 1.0, 0.0)) == pytest.approx(0.0)

    def test_antialigned(self):
        bh = body(0, 2.8, BH, spin=spin(2.8, 0.9, (0, 0, -1)))
        assert spin_orbit_angle(bh, orbit(3, 0, 1, 1.0, 0.0)) == pytest.approx(np.pi)

    def test_zero_spin(self):
        assert spin_orbit_angle(body(0, 2.8, BH), orbit(3, 0, 1, 1.0, 0.0)) == 0.0


class TestClassifyMerger:
    ns = NeutronStar(1.4, 12.0)

    def test_quasi_circular_high_spin_disrupts(self):
        out, d = classify_bhns_merger(2.8, 0.95, 0.0, 0.0, self.ns, SETTINGS)
        assert out is Outcome.BHNS_DISRUPTION and d["remnant_mass"] > 0 and d["regime"] == "quasi_circular"

    def test_quasi_circular_heavy_nonspinning_plunges(self):
        out, d = classify_bhns_merger(10.0, 0.0, 0.0, 0.0, self.ns, SETTINGS)
        assert out is Outcome.BHNS_PLUNGE

    def test_eccentric_nonspinning_plunges(self):
        out, d = classify_bhns_merger(2.8, 0.0, 0.0, 0.9, self.ns, SETTINGS)
        assert out is Outcome.BHNS_PLUNGE and d["regime"] == "eccentric"

    def test_eccentric_high_spin_disrupts(self):
        out, _ = classify_bhns_merger(2.8, 0.95, 0.0, 0.9, self.ns, SETTINGS)
        assert out is Outcome.BHNS_DISRUPTION

    def test_misaligned_spin_loses_benefit(self):
        out, d = classify_bhns_merger(2.8, 0.95, np.pi, 0.9, self.ns, SETTINGS)
        assert out is Outcome.BHNS_PLUNGE and d["chi_eff"] == pytest.approx(-0.95)


class TestMerger:
    def bhns_prev(self, chi=0.95):
        return triple(kws=(BH, NS, BH), masses=(2.8, 1.4, 8.0), a=(0.01, 1.0), e=(0.99, 0.1),
                      spins=[spin(2.8, chi), (0, 0, 0), (0, 0, 0)])

    def after_merger(self):
        return Snapshot(1.0, (body(5, 4.1, BH), body(2, 8.0, BH)), (orbit(6, 5, 2, 1.0, 0.1),), 0, 0)

    def test_no_merger(self):
        assert check_merger(triple(), triple(), [], SETTINGS) is None

    def test_bhns_merger_uses_log_eccentricity(self):
        log = [{"event_flag": 8, "index1": 0, "index2": 1, "eccentricity": 0.02}]
        out, d = check_merger(self.bhns_prev(), self.after_merger(), log, SETTINGS)
        assert out is Outcome.BHNS_DISRUPTION
        assert d["eccentricity"] == pytest.approx(0.02) and d["chi"] == pytest.approx(0.95)

    def test_bhns_merger_falls_back_to_previous_orbit(self):
        out, d = check_merger(self.bhns_prev(chi=0.0), self.after_merger(), [], SETTINGS)
        assert d["eccentricity"] == pytest.approx(0.99)
        assert out is Outcome.BHNS_PLUNGE

    def test_stellar_merger_is_early(self):
        prev = triple()
        snap = Snapshot(1.0, (body(5, 40.0, MS), body(2, 30.0, MS)), (orbit(6, 5, 2, 200.0, 0.3),), 0, 0)
        out, d = check_merger(prev, snap, [], SETTINGS)
        assert out is Outcome.EARLY_MERGER and sorted(d["lost_bodies"]) == [0, 1]

    def test_tertiary_merger_is_other(self):
        prev = self.bhns_prev()
        snap = Snapshot(1.0, (body(0, 2.8, BH), body(5, 9.4, BH)), (orbit(6, 0, 5, 1.0, 0.1),), 0, 0)
        assert check_merger(prev, snap, [], SETTINGS)[0] is Outcome.OTHER_MERGER

    def test_event_aware_uses_collision_state_not_previous_eccentricity(self):
        previous = self.bhns_prev()
        collision = triple(kws=(BH, NS, BH), masses=(2.8, 1.4, 8.0), e=(0.02, 0.1),
                           spins=[spin(2.8, 0.95), (0, 0, 0), (0, 0, 0)])
        out, details = check_merger(previous, self.after_merger(), [collision_event(collision)],
                                    RunSettings(event_aware_mergers=True), assigned={0})
        assert out is Outcome.BHNS_DISRUPTION
        assert details["eccentricity"] == pytest.approx(0.02)
        assert details["collision_time_yr"] == 0.5

    def test_formation_and_merger_in_same_interval_is_unresolved_if_spin_not_assigned(self):
        collision = triple(kws=(BH, NS, MS), masses=(2.8, 1.4, 8.0), e=(0.95, 0.1))
        out, details = check_merger(triple(), self.after_merger(), [collision_event(collision)],
                                    RunSettings(event_aware_mergers=True, bhns_eccentricity_threshold=0.9),
                                    assigned=set())
        assert out is Outcome.MERGER_UNRESOLVED
        assert "bh_spin_not_assigned" in details["reasons"]
        assert details["collision_types"] == [BH, NS]
        assert details["eccentricity"] == 0.95 and details["eccentric_at_collision"] is True

    def test_missing_event_state_is_unresolved_not_a_previous_orbit_guess(self):
        out, details = check_merger(self.bhns_prev(), self.after_merger(), [],
                                    RunSettings(event_aware_mergers=True), assigned={0})
        assert out is Outcome.MERGER_UNRESOLVED
        assert "collision_snapshot_unavailable" in details["reasons"]

    def test_invalid_collision_orbit_is_unresolved(self):
        event = collision_event(self.bhns_prev())
        event["collision_snapshot"]["orbits"][0]["e"] = None
        out, details = check_merger(self.bhns_prev(), self.after_merger(), [event],
                                    RunSettings(event_aware_mergers=True), assigned={0})
        assert out is Outcome.MERGER_UNRESOLVED
        assert details["reasons"] == ["invalid_collision_state"]

    def test_collision_at_threshold_is_not_above_threshold(self):
        event = collision_event(triple(kws=(BH, NS, MS), e=(0.9, 0.1)))
        out, details = check_merger(triple(), self.after_merger(), [event],
                                    RunSettings(event_aware_mergers=True, bhns_eccentricity_threshold=0.9),
                                    assigned=set())
        assert out is Outcome.MERGER_UNRESOLVED
        assert details["eccentric_at_collision"] is False

    def test_event_is_detected_even_if_one_collision_body_survives(self):
        prev = self.bhns_prev()
        snap = Snapshot(1, (body(0, 4.1, BH), body(2, 8.0, BH)), (orbit(6, 0, 2, 1, 0.1),), 0, 0)
        out, _ = check_merger(prev, snap, [collision_event(prev)], RunSettings(event_aware_mergers=True),
                              assigned={0})
        assert out is Outcome.BHNS_DISRUPTION

    def test_direct_nbody_collision_keeps_bhns_uncertain_without_orbit(self):
        collision = collision_event(triple(kws=(BH, NS, MS), integration_flag=1))
        collision["collision_snapshot"]["orbits"] = []
        out, details = check_merger(self.bhns_prev(), self.after_merger(), [collision],
                                    RunSettings(event_aware_mergers=True), assigned={0})
        assert out is Outcome.MERGER_UNRESOLVED
        assert "collision_orbit_unavailable" in details["reasons"]

    def test_stellar_collision_stays_early_with_actual_event_state(self):
        out, details = check_merger(triple(), self.after_merger(), [collision_event(triple())],
                                    RunSettings(event_aware_mergers=True), assigned=set())
        assert out is Outcome.EARLY_MERGER
        assert details["collision_types"] == [MS, MS]

    def test_event_aware_mergers_setting_preserves_legacy_serialization(self):
        assert "event_aware_mergers" not in RunSettings().to_dict()
        enabled = RunSettings(event_aware_mergers=True)
        assert RunSettings.from_dict(enabled.to_dict()) == enabled
