"""Shared builders for synthetic snapshots (no MSE needed)."""

from bhns_scatter.mse_interface.snapshot import Body, Orbit, Snapshot

BH, NS, MS = 14, 13, 1


def body(index, mass, kw, spin=(0.0, 0.0, 0.0), radius=1e-5):
    return Body(index=index, mass=mass, stellar_type=kw, radius=radius, spin_vec=spin)


def orbit(index, child1, child2, a, e, incl=0.0, lan=0.0):
    return Orbit(index=index, child1=child1, child2=child2, a=a, e=e, inclination=incl, lan=lan)


def triple(t=0.0, kws=(MS, MS, MS), masses=(25.0, 15.0, 30.0), a=(10.0, 200.0), e=(0.05, 0.3),
           incl=(0.0, 1.4), spins=None, integration_flag=0, error_code=0):
    spins = spins or [(0.0, 0.0, 0.0)] * 3
    bodies = tuple(body(i, m, k, s) for i, (m, k, s) in enumerate(zip(masses, kws, spins)))
    orbits = (orbit(3, 0, 1, a[0], e[0], incl[0]), orbit(4, 3, 2, a[1], e[1], incl[1]))
    return Snapshot(time=t, bodies=bodies, orbits=orbits, integration_flag=integration_flag, error_code=error_code)


def collision_event(snap, pair=(0, 1), time=0.5):
    return {
        "event_flag": 8, "time": time, "integration_flag": snap.integration_flag,
        "index1": pair[0], "index2": pair[1], "binary_index": 3, "eccentricity": -1,
        "collision_snapshot": {
            "bodies": [
                {"index": b.index, "mass": b.mass, "stellar_type": b.stellar_type,
                 "radius": b.radius, "spin_vec": list(b.spin_vec),
                 "position": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]}
                for b in snap.bodies
            ],
            "orbits": [
                {"index": o.index, "child1": o.child1, "child2": o.child2,
                 "a": o.a, "e": o.e, "h_vec": list(o.h_unit)}
                for o in snap.orbits
            ],
        },
    }
