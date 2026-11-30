# P38 Hoberman drop / throw harness (review evidence for #50)

This is the harness behind the P38 rows in #50's description. It lives on a separate branch so that reviewers can run it. It is not meant to be merged.

A Hoberman sphere (a looped mechanism with 7 coordinates) is dropped or thrown onto the ground. The harness runs Steel (or MJWarp) on 1 to N worlds and compares each run against a float64 reference.

## Files

| File | Role |
|---|---|
| `f4_p38.py` | Entry point. Runs the scene, times the CUDA-graph replay and measures sampled worlds against the reference. |
| `dc_p38.py` | Model build, solvers, metrics, reference comparison (`f4_p38` imports it). |
| `cc_common.py` | World sampling, float64 pose reconstruction, penetration statistics, timers. |
| `p38_hoberman_geometry.py` | Closed-form poses in the scissor angle phi, contact spheres, mass properties (pure NumPy). |
| `p38_hoberman_reference.py` | The float64 reference integrator: Kane's method in (p, R, phi), Moreau stepping, hard Coulomb contact. |
| `p43h_common.py` | Scenario defaults and initial states. |
| `p38_hoberman_compare.py` | Reference comparison helpers. |
| `p43h_reference.py` | Regenerates the reference files below. |
| `refs/ref_{drop,throw}_best.npz` + `.json` | The float64 references used for the #50 numbers (dt 1.25e-5 s). |

## Setup

Use the Newton tree under test, such as #50's head (`vishal/steel-sparse-direct-contacts`), with its `sim` extra installed (`uv sync --extra sim`). Then run the commands from this folder:

```bash
export PYTHONPATH=/path/to/newton:$PWD
export P43_REF_DIR=$PWD/refs
```

## The #50 rows

Drop, 1 world:

```bash
python f4_p38.py --solver steel --substeps 2 --iters 1 \
  --steel-overrides '{"closure_direct_factor": "sparse", "closure_direct_contacts": "elim", "closure_direct_eps": 0.001, "mass_solve": "articulated_body", "closure_direct_contact_sweeps": 4}' \
  --steel-kw update_mass_matrix_interval=1 baumgarte=0.2 \
  --scenario drop --nconmax 48 --worlds 1 --out-dir out --label drop_w1
```

- **Throw:** use the same command with `--substeps 16`, `"closure_direct_contact_sweeps": 16`, `baumgarte=0.5` and `--scenario throw`.
- **World ladders (1,024 / 65,536):** add `--contact-max-per-world 48 --steel-contact-rows 128` and `"closure_ds_timing": true` in the overrides. Above 41 worlds the probe reads Steel's per-world phase timers.
- **MJWarp:** use `--solver mujoco`.

Each run writes `<label>.json` to `--out-dir`. It holds the timing (mean ms per frame) and, for world 0 and the sampled worlds, the impact angle against the reference, the loop gap, penetration (peak / p99 / mean) and COM error.

## Regenerating the references

This runs on CPU and takes about 4 minutes per scenario at dt 1.25e-5:

```bash
python p43h_reference.py --scenario drop --dt 1.25e-5 --out-dir refs --label ref_drop_best
python p43h_reference.py --scenario throw --dt 1.25e-5 --out-dir refs --label ref_throw_best
```

The drop lands on 10 capsule tips with 7 DOF, which is statically indeterminate. The reference therefore uses an equal relative compliance on every contact row, then an exact stick solve, then semismooth Newton. Different PGS orders would give different, equally valid Coulomb solutions.
