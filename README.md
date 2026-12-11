# Anonymous experiment code

This project was completed with the assistance of Codex. Use `run.py` as the entry point for the presets below. Every parameter point
uses the same **50 paired seeds**, listed in `experiment_config.py`. Baseline and
preprocessed methods receive the same seeded instance and hints.

## Experiment presets

| Suite | Parameters | Configurations | Jobs |
|---|---|---|---:|
| `perfect` | k=190,...,210; m=10,100,200 | Baseline/full at m=10,200; four-method ablation at m=100 | 8400 |
| `mixed` | 15 PA/MP/MPA points; k2=195, m=100 | Baseline versus QRCP+MaxVol+Shear | 1500 |
| `hard` | (k,m)=(184,200),(186,100) | QRCP, QRCP+MaxVol, QRCP+MaxVol+Shear | 300 |
| `random` | (k,m)=(195,100) | Random unimodular control | 50 |
| `diagnostics` | k=190,195,200,205,210; m=10,100,200 | Four preprocessing configurations, without lattice reduction | 250 |

The full method uses **QRCP+MaxVol+Shear**, including in the mixed-hint preset.
MaxVol and shear stop at improvement thresholds 1e-6 and 1e-4, respectively.
Shear coefficients are {-2,-1,1,2}. Both iteration caps are zero, meaning **no
cap and threshold stopping**, not disabling a stage. Local threshold stopping
does not imply global optimality. The mixed constructor uses these same
threshold defaults.

## Dependencies

Install SageMath with NumPy, SciPy and fpylll, and install Flatter separately.
`sage` and `flatter` must be on PATH; Flatter's shared library must also be
discoverable. The implementation inherits your library search path, with no
machine-specific directory embedded in the code.

The tested environment is SageMath 9.5 / Python 3.10.12, NumPy 1.21.5,
SciPy 1.8.0 and fpylll 0.5.2dev on Ubuntu 22.04.5. Flatter is invoked as
`flatter -v INPUT OUTPUT`. Dependencies and binaries are not bundled.
Matplotlib is **not** required.

### Installation and dependency checks (Linux)

Install SageMath and Flatter before running experiments. Python packages must
be importable by **SageMath's Python**, not only by your default `python3`.
For example, on Ubuntu 22.04 with the relevant package repositories enabled:

```sh
sudo apt-get update
sudo apt-get install sagemath python3-numpy python3-scipy python3-fpylll
```

Install Flatter separately using its upstream build instructions. This package
does not download or install dependencies automatically. Check the environment:

```sh
command -v sage
command -v flatter
sage --version
sage -python -c 'import sys, numpy, scipy, fpylll; from sage.all import ZZ, matrix; print(sys.version); print("NumPy", numpy.__version__); print("SciPy", scipy.__version__); print("fpylll", fpylll.__version__)'
ldd "$(command -v flatter)"
```

If either executable is missing, install it or add its installation directory
to `PATH`. If a Python import fails, repair the corresponding dependency in
the SageMath environment. The `ldd` output must not contain `not found` for a
dynamically linked Flatter executable. For a statically linked executable,
`ldd` may instead report that it is not dynamic.

### Flatter shared-library configuration

An error such as `libflatter.so: cannot open shared object file` means the
executable was found but its shared library was not. For a non-system
installation, replace the example prefix below with your own installation
prefix, then run these commands **in the same shell** as the experiments:

```sh
FLATTER_PREFIX=/path/to/flatter-install
export PATH="$FLATTER_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$FLATTER_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$(command -v flatter)"
```

Use `lib64` instead of `lib` if that is where your installation puts the
library. Any other missing libraries must also be installed or made
discoverable. A correctly configured system-wide installation may need no
`LD_LIBRARY_PATH` override. No author-specific path belongs in this setting.

After resolving dependencies, run the quick checks below from the directory
containing `run.py`. Use a writable extraction directory: SageMath creates
local `.sage.py` files, and experiments create their own output files. A
successful small-instance test verifies basic operation; it does not certify
completion of the full 50-seed experiment matrix.

The runner restricts BLAS/OpenMP to one thread per attack. Different hardware,
library versions and floating-point behavior can change running times and
occasionally reduction/search outcomes. Bit-for-bit results or identical wall
times are not promised; parameter settings and paired instance seeds are fixed.

## Quick checks

From the extracted directory:

```sh
python3 run.py check
python3 run.py list --suite all
python3 run.py smoke --output outputs/smoke
```

`SHA256SUMS` and `LICENSE` must remain alongside `run.py`. The checksum list
covers the eight distributed source/documentation files, excluding itself.
On Linux, `sha256sum -c SHA256SUMS` provides an additional integrity check.
If you intentionally edit a distributed file, its old checksum will no longer
match; keep an unmodified copy for verification. Generated outputs and SageMath
build products are not part of the checksum list.

`check` validates presets and file checksums without SageMath. `list` reports
the selected experiment count without launching attacks. `smoke` runs three
small correctness-test instances with baseline and full preprocessing, checking
hint consistency, target membership, secret recovery from actual BKZ output,
and rejection of an invalid candidate. These small unit tests are separate
from the 50-seed experimental presets.

The two `.sage` sources are prepared automatically before an experiment.
Generated `.sage.py` files are local build products, not extra source to ship.

## Run a single experiment first

```sh
python3 run.py run --suite mixed --mode qrcp-maxvol-shear --k1 0 --k3 5 --seed 271828 --dry-run
python3 run.py run --suite mixed --mode qrcp-maxvol-shear --k1 0 --k3 5 --seed 271828 --output outputs/mixed_one
python3 run.py run --suite perfect --k 210 --m 10 --mode qrcp-maxvol-shear --seed 271828 --output outputs/perfect_one
python3 run.py run --suite diagnostics --k 195 --seed 271828 --output outputs/diagnostic_one
```

The default run limit is **one matching job**. `--dry-run` prints commands only.
`--limit 0` explicitly runs every matching job, including all 50 seeds unless
a seed filter is supplied. Attack trials can take hours; avoid launching the
complete matrix unintentionally.

## Run all 50 paired trials at a point or an entire suite

```sh
python3 run.py run --suite mixed --k1 0 --k3 5 --limit 0 --output outputs/mixed_point
python3 run.py run --suite perfect --k 195 --m 100 --limit 0 --output outputs/ablation_point
python3 run.py run --suite mixed --limit 0 --output outputs/mixed_all
python3 run.py run --suite diagnostics --limit 0 --output outputs/diagnostics_all
python3 run.py run --suite hard --limit 0 --output outputs/hard_all
python3 run.py run --suite random --limit 0 --output outputs/random_all
```

On Linux, add `--cpus 0,1` for two pinned workers, or a comma-separated list of
17 available logical CPU IDs for 17 workers. Choose one logical CPU per physical
core on your machine. Without `--cpus`, execution is sequential. Existing CSV
or log files are not overwritten; use a fresh output directory for repeats.
CSV results and logs are generated only when you run the code, not shipped in
the archive. Non-recovery at the configured beta limit is retained as a result.

## Model, timing and stopping

The Kyber512 generator uses q=3329 and centered-binomial secret/error with
eta=3. Hint coefficients are uniform integers in [-1664,1664]. Perfect values
are exact integer inner products; modular values reduce them modulo 2;
approximate values are ell=<s,y>-epsilon with independent uniform
epsilon in {-1,0,1}. Mixed generation resamples until [W Y] has full column rank.
The objective uses the sampling distributions' theoretical standard deviations:
sigma=sqrt(3/2) for the CBD(eta=3) secret/error and
sigma_epsilon=sqrt(2/3) for uniform {-1,0,1} hint errors. For a custom uniform
integer error in [-B,B], its variance is B(B+1)/3; for CBD(eta), it is eta/2.
Attack records include the model variances used in preprocessing.

Perfect and random runs cap terminal BKZ at 40; hard and mixed runs cap it at
50. Perfect, hard and random runs require exact target recovery by default:
every basis row is checked for the target or its negative, independently of
the first row's length. Finding only a short non-target vector does not end
these runs successfully. Mixed attacks reconstruct and verify the secret.
The `--exact-target` runner option and `--require-exact-target` driver option
remain accepted for compatibility; neither is needed to enable exact checking.
In synthetic experiments, the known secret is used only for target construction
and success checks, not supplied to lattice reduction. `phase` identifies the
stopping stage; `exact_target_found` (perfect/hard/random) or `success` (mixed)
identifies verified recovery. A missing verification is not proof of recovery.

These defaults follow the paper's exact-recovery criterion and variance
definitions. Historical runs using norm stopping or approximate model
parameters can produce different terminal beta values and timings.

End-to-end wall times start after instance/hint generation and include
preprocessing, basis construction and lattice reduction. Mixed times also
include pre-attack membership checks. Preprocessing-only diagnostics record
timings separately from full attacks; stage increments can be obtained by
paired differences of nested configurations, not by mixing diagnostic and
attack timers. The perfect driver reports beta=0 when recovery is detected
after Flatter, before the terminal progressive BKZ loop; its preliminary
SIS-only BKZ stage, if reached, is still included in the measured time.

## Source files and attribution

- `experiment_config.py`: the 50 seeds and all preset parameters.
- `run.py`: configuration checks, command generation and optional pinned execution.
- `code/reproduce_fig8_kyber.sage`: perfect-hint attack and preprocessing stages.
- `code/mixed_hints_preprocessing.sage`: mixed-hint preprocessing and exact basis construction.
- `code/mixed_hints_full_attack.py`: mixed-hint generation, recovery and small tests.
- `code/target_length_diagnostics.py`: target-length and objective diagnostics.

The baseline follows Cao, Jiang and Cheng, *Refined Attack on LWE with Hints:
Constructing Lattice via Gaussian Elimination* (CRYPTO 2025). The original Mulan
Permissive Software License, Version 2, is retained in `LICENSE`. Scholarly
attribution is retained; submission-author identities and private paths are not.
