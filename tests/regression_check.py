#!/usr/bin/env python
"""
Regression checks for TrackEff.

Runs a fixed, deterministic set of Belle II tracks through several
configurations, runs some sanity checks, and either saves the results
as a reference CSV or compares them with an existing one.

Usage
-----
    # freeze the current results
    python tests/regression_check.py --save tests/reference_v2.0.0.csv

    # after a change: compare with the reference (non-zero exit code on any difference)
    python tests/regression_check.py --compare tests/reference_v2.0.0.csv

    # run against another checkout of the code (e.g. an old tag in a git worktree)
    python tests/regression_check.py --repo /path/to/checkout --compare tests/reference_v2.0.0.csv

    # slow (pre-numba) versions: limit the number of random tracks
    python tests/regression_check.py --n-random 30 --compare ...

The script imports the code from --repo (default: the repository root) and
works with both APIs:
  * v1.x / v2.x : track_propagation_in_CDC.CDC, Trajectory(..., min_steps_in_SL0_cell, min_steps_in_outer_cell), .CDChits
  * PR #1       : track_propagation_in_DC.DC(geometry.belle2_cdc.BELLE2),
                  Trajectory(..., min_steps_in_small_cell, min_steps_in_large_cell), .DChits

Thresholds in CONFIGS use the v2.0.0 meaning: a cell is hit if nSteps > threshold.
The PR uses nSteps >= threshold, so the adapter passes threshold + 1 to it.
"""

import argparse
import importlib
import inspect
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(HERE)

# (name, step_size, threshold_SL0 / small cells, threshold_outer / large cells)
CONFIGS = [
    ("step0.10_thr2-10", 0.10, 2, 10),  # README default
    ("step0.05_thr2-10", 0.05, 2, 10),
    ("step0.50_thr2-10", 0.50, 2, 10),
    ("step0.10_thr4-9", 0.10, 4, 9),    # == PR #1 defaults (>=5, >=10)
]

N_LAYERS_BELLE2 = 56
FLOAT_RTOL = 1e-9
FLOAT_ATOL = 1e-12


# ---------------------------------------------------------------------------
# Track sample
# ---------------------------------------------------------------------------
def handpicked_tracks():
    t = []

    def add(name, q, px, py, pz, x=0.0, y=0.0, z=0.0):
        t.append(dict(name=name, q=q, px=px, py=py, pz=pz, prodVtxX=x, prodVtxY=y, prodVtxZ=z))

    add("readme_example", 1, 1.10, 0.89, -0.29, 4.39, 3.21, -1.27)
    add("readme_example_neg", -1, 1.10, 0.89, -0.29, 4.39, 3.21, -1.27)
    add("high_pt_central", 1, 3.0, 0.5, 0.2)
    add("high_pt_neg", -1, -2.0, -2.5, 0.4)
    add("low_pt_curler", 1, 0.08, 0.05, 0.02)     # curls inside the CDC
    add("mid_pt_curler", -1, 0.15, -0.12, 0.05)
    add("forward", 1, 0.4, 0.3, 2.5)              # leaves through the forward endplate
    add("backward", -1, 0.3, -0.4, -1.2)          # leaves through the backward endplate
    add("pz_zero", 1, 0.5, 0.5, 0.0)
    add("displaced_vtx", 1, 0.6, 0.2, 0.1, 30.0, 10.0, 5.0)   # starts inside the CDC
    add("displaced_vtx_neg_pz", -1, 0.6, 0.2, -0.3, 30.0, 10.0, 5.0)
    add("vtx_outside_cdc", 1, 1.0, 0.0, 0.0, 130.0, 0.0, 0.0)  # expected 0 hits
    add("along_x_axis", 1, 1.0, 0.0, 0.1)
    add("along_y_axis", -1, 0.0, 1.0, -0.1)
    return t


def random_tracks(n, seed=42, pool=1000):
    # Always draw `pool` tracks and keep the first n, so that rnd000..rnd{n-1}
    # are the same tracks whatever n is (needed to compare a subset with the reference).
    assert n <= pool
    rng = np.random.default_rng(seed)
    pt = rng.uniform(0.05, 3.0, pool)
    phi = rng.uniform(-np.pi, np.pi, pool)
    tanl = rng.uniform(-1.2, 2.0, pool)
    q = rng.choice([-1, 1], pool)
    vx = rng.normal(0.0, 0.3, pool)
    vy = rng.normal(0.0, 0.3, pool)
    vz = rng.normal(0.0, 1.0, pool)
    return [
        dict(name=f"rnd{i:03d}", q=int(q[i]),
             px=float(pt[i] * np.cos(phi[i])), py=float(pt[i] * np.sin(phi[i])), pz=float(pt[i] * tanl[i]),
             prodVtxX=float(vx[i]), prodVtxY=float(vy[i]), prodVtxZ=float(vz[i]))
        for i in range(n)
    ]


def mirrored(track):
    """Mirror x -> -x and flip the charge: in a uniform Bz the CDC response must be identical."""
    m = dict(track)
    m["name"] = track["name"] + "_mirror"
    m["q"] = -track["q"]
    m["px"] = -track["px"]
    m["prodVtxX"] = -track["prodVtxX"]
    return m


# ---------------------------------------------------------------------------
# API adapter
# ---------------------------------------------------------------------------
class Api:
    def __init__(self, repo):
        sys.path.insert(0, repo)
        if os.path.exists(os.path.join(repo, "track_propagation_in_CDC.py")):
            self.mod = importlib.import_module("track_propagation_in_CDC")
            self.flavour = "CDC"
            self.detector = self.mod.CDC({})
        elif os.path.exists(os.path.join(repo, "track_propagation_in_DC.py")):
            self.mod = importlib.import_module("track_propagation_in_DC")
            geo = importlib.import_module("geometry.belle2_cdc")
            self.flavour = "DC"
            self.detector = self.mod.DC(geo.BELLE2)
        else:
            sys.exit(f"No TrackEff module found in {repo}")

        params = inspect.signature(self.mod.Trajectory.__init__).parameters
        if "min_steps_in_SL0_cell" in params:
            self._thr = lambda a, b: dict(min_steps_in_SL0_cell=a, min_steps_in_outer_cell=b)
        elif "min_steps_in_small_cell" in params:
            # PR uses >=, v2.0.0 uses >
            self._thr = lambda a, b: dict(min_steps_in_small_cell=a + 1, min_steps_in_large_cell=b + 1)
        else:
            sys.exit(f"Unknown Trajectory signature: {list(params)}")

        self.has_numba = hasattr(self.mod, "batch_count_hits") and hasattr(self.detector, "fast_layer_edges")

    def trajectory(self, track, step, thr_a, thr_b):
        d = {k: v for k, v in track.items() if k != "name"}
        traj = self.mod.Trajectory(d, self.detector, step, **self._thr(thr_a, thr_b))
        hits = traj.CDChits if hasattr(traj, "CDChits") else traj.DChits
        return traj, int(hits)

    def numba_hits(self, trajs, step, thr_a, thr_b):
        det = self.detector
        arr = lambda attr: np.array([float(getattr(t, attr)) for t in trajs])
        return self.mod.batch_count_hits(
            step,
            arr("s0"), arr("omega"), arr("tanLambda"), arr("phi0"), arr("x0"), arr("y0"), arr("z0"),
            arr("prodVtxX"), arr("prodVtxY"), arr("prodVtxZ"), arr("pz"),
            float(det.rho_min[0]), float(det.layers.rho_max.max()),
            *[float(v) for P in (det.A, det.B, det.C, det.D, det.E, det.F) for v in P],
            det.fast_layer_edges, det.fast_bin_to_layer_id, det.fast_cell_dphi,
            thr_a, thr_b,
        ).astype(int)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
HELIX = ["d0", "phi0", "omega", "tanLambda", "z0", "s0"]


def run(api, tracks):
    rows = []
    for cname, step, a, b in CONFIGS:
        t0 = time.time()
        trajs = []
        for tr in tracks:
            traj, hits = api.trajectory(tr, step, a, b)
            trajs.append(traj)
            row = dict(track=tr["name"], config=cname, step=step, thr_a=a, thr_b=b, hits=hits,
                       n_points=int(len(traj.points)),
                       meanStepsPerCell=float(traj.meanStepsPerCell) if traj.meanStepsPerCell is not None else np.nan)
            row.update({h: float(getattr(traj, h)) for h in HELIX})
            rows.append(row)
        if api.has_numba:
            nh = api.numba_hits(trajs, step, a, b)
            for row, h in zip(rows[-len(tracks):], nh):
                row["hits_numba"] = int(h)
        print(f"  {cname:<20s} {len(tracks)} tracks in {time.time() - t0:6.1f} s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def sanity_checks(df, n_mirror_pairs):
    failures = 0

    def report(title, bad, fatal=True, cols=("track", "config", "hits")):
        nonlocal failures
        tag = "FAIL" if (fatal and len(bad)) else ("WARN" if len(bad) else "ok  ")
        print(f"[{tag}] {title}: {len(bad)} issue(s)")
        if len(bad):
            print(bad[list(cols)].head(25).to_string(index=False))
            if len(bad) > 25:
                print(f"       ... and {len(bad) - 25} more")
            if fatal:
                failures += 1

    # 1. pandas path vs numba path
    if "hits_numba" in df:
        bad = df[df.hits != df.hits_numba]
        # Known on v2.0.0: count_hits_numba resets its counter at a gap between superlayers
        # without testing the cell it just left, so it misses one cell per gap (8 for a full track).
        # It also counts revisited cells again, while Trajectory counts them once.
        # Kept as a warning; hits_numba is still compared with the reference.
        report("Trajectory (pandas) vs batch_count_hits (numba)", bad, fatal=False,
               cols=("track", "config", "hits", "hits_numba", "n_points"))
    else:
        print("[skip] numba path not available in this version")

    # 2. range
    bad = df[df.hits < 0]
    report("hits >= 0", bad)
    # CDChits counts cells, not layers: curlers and small steps can exceed the number of layers
    bad = df[df.hits > N_LAYERS_BELLE2]
    report(f"hits > {N_LAYERS_BELLE2} layers (curlers / small steps, informative)", bad, fatal=False)
    bad = df[(df.track == "vtx_outside_cdc") & (df.hits != 0)]
    report("track produced outside the CDC has 0 hits", bad)

    # 3. charge / mirror symmetry
    base = df[~df.track.str.endswith("_mirror")]
    mir = df[df.track.str.endswith("_mirror")].copy()
    mir["track"] = mir.track.str[: -len("_mirror")]
    m = base.merge(mir, on=["track", "config"], suffixes=("", "_mirror"))
    bad = m[m.hits != m.hits_mirror]
    report(f"mirror symmetry (x->-x, q->-q) on {n_mirror_pairs} tracks", bad,
           cols=("track", "config", "hits", "hits_mirror"))

    # 4. step-size stability (informative only)
    ref = df[df.config == "step0.05_thr2-10"].set_index("track").hits
    cur = df[df.config == "step0.10_thr2-10"].set_index("track").hits
    diff = (cur - ref).dropna()
    big = diff[diff.abs() > 2]
    print(f"[info] step 0.10 vs 0.05: mean |dhits| = {diff.abs().mean():.2f}, "
          f"max = {int(diff.abs().max())}, tracks with |dhits| > 2: {len(big)}")
    return failures


# ---------------------------------------------------------------------------
# Comparison with reference
# ---------------------------------------------------------------------------
def compare(df, ref_path):
    ref = pd.read_csv(ref_path)
    key = ["track", "config"]
    m = ref.merge(df, on=key, how="outer", suffixes=("_ref", "_new"), indicator=True)

    n_diff = 0
    only_ref = m[m._merge == "left_only"]
    only_new = m[m._merge == "right_only"]
    if len(only_ref):
        print(f"[note] {len(only_ref)} reference rows not produced in this run (e.g. --n-random smaller)")
    if len(only_new):
        print(f"[DIFF] {len(only_new)} rows not present in the reference")
        n_diff += len(only_new)
    m = m[m._merge == "both"]

    common = [c for c in df.columns if c in ref.columns and c not in key]
    missing = sorted(set(ref.columns) - set(df.columns))
    if missing:
        print(f"[note] columns in the reference but not in this run, not compared: {missing}")

    for c in common:
        r, n = m[c + "_ref"], m[c + "_new"]
        if pd.api.types.is_numeric_dtype(r) and pd.api.types.is_numeric_dtype(n):
            same = np.isclose(r.astype(float), n.astype(float), rtol=FLOAT_RTOL, atol=FLOAT_ATOL, equal_nan=True)
        else:
            same = (r.astype(str) == n.astype(str)).values
        bad = m[~same]
        if len(bad):
            n_diff += len(bad)
            print(f"\n[DIFF] column '{c}': {len(bad)} / {len(m)} rows differ")
            show = bad[key + [c + "_ref", c + "_new"]]
            print(show.head(30).to_string(index=False))
            if len(bad) > 30:
                print(f"       ... and {len(bad) - 30} more")
            if c in ("hits", "hits_numba"):
                d = (bad[c + "_new"] - bad[c + "_ref"])
                print(f"       new - ref: mean {d.mean():+.2f}, min {int(d.min()):+d}, max {int(d.max()):+d}")

    if n_diff == 0:
        print(f"[ok  ] identical to reference on {len(m)} rows ({len(common)} columns compared)")
    return n_diff


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--save", metavar="CSV", help="write results to CSV (reference)")
    g.add_argument("--compare", metavar="CSV", help="compare results with reference CSV")
    p.add_argument("--repo", default=DEFAULT_REPO, help="directory containing the TrackEff code to test")
    p.add_argument("--n-random", type=int, default=200, help="number of random tracks (default 200)")
    p.add_argument("--n-mirror", type=int, default=30, help="random tracks also run mirrored (default 30)")
    p.add_argument("--dump", metavar="CSV", help="also write this run's results to CSV")
    args = p.parse_args()

    api = Api(os.path.abspath(args.repo))
    print(f"Code under test: {api.mod.__file__} (API: {api.flavour}, numba path: {api.has_numba})")

    rnd = random_tracks(args.n_random)
    hand = handpicked_tracks()
    mirror_src = hand + rnd[: args.n_mirror]
    tracks = hand + rnd + [mirrored(t) for t in mirror_src]
    print(f"{len(tracks)} tracks x {len(CONFIGS)} configurations")

    df = run(api, tracks)
    print()
    failures = sanity_checks(df, len(mirror_src))

    if args.dump:
        df.to_csv(args.dump, index=False, float_format="%.17g")
    if args.save:
        df.to_csv(args.save, index=False, float_format="%.17g")
        print(f"\nReference written to {args.save} ({len(df)} rows)")
    n_diff = 0
    if args.compare:
        print(f"\nComparing with {args.compare}")
        n_diff = compare(df, args.compare)

    print(f"\nSummary: {failures} sanity check(s) failed, {n_diff} difference(s) with reference")
    sys.exit(1 if (failures or n_diff) else 0)


if __name__ == "__main__":
    main()
