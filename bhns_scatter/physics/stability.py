"""Dynamical stability of hierarchical triples."""

import numpy as np


def mardling_aarseth_rp_out_crit(a_in, q_out, e_out, i_mut):
    """Critical outer pericentre (same units as ``a_in``) from Mardling & Aarseth (2001).

    Identical to MSE's ``compute_rp_out_crit_MA01`` (src/structure.cpp), which MSE uses
    to decide when to switch from secular to direct N-body integration.
    ``q_out = m3 / (m1 + m2)``, ``i_mut`` in radians.
    """
    if not 0.0 <= e_out < 1.0:
        raise ValueError(f"e_out must be in [0, 1), got {e_out}")
    shape = ((1.0 + q_out) * (1.0 + e_out) / np.sqrt(1.0 - e_out)) ** 0.4
    return a_in * 2.8 * shape * (1.0 - 0.3 * i_mut / np.pi)


def is_mardling_aarseth_stable(m1, m2, m3, a_in, a_out, e_out, i_mut) -> bool:
    q_out = m3 / (m1 + m2)
    return bool(a_out * (1.0 - e_out) > mardling_aarseth_rp_out_crit(a_in, q_out, e_out, i_mut))
