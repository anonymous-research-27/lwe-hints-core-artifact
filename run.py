#!/usr/bin/env python3
"""Run synthetic LWE-with-hints experiments from code and fixed paired seeds."""
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import experiment_config as C

ROOT = Path(__file__).resolve().parent
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def jobs(suite):
    out = []
    if suite == "perfect":
        for m in C.M_VALUES:
            modes = C.ABLATION_MODES if m == 100 else C.PERFECT_MODES
            for k in C.PERFECT_K:
                for seed in C.SEEDS:
                    for mode in modes:
                        out.append(dict(suite=suite, k=k, m=m, seed=seed, mode=mode))
    elif suite == "mixed":
        for family, k1, k2, k3 in C.MIXED_POINTS:
            for seed in C.SEEDS:
                for mode in C.MIXED_MODES:
                    out.append(dict(suite=suite, family=family, k1=k1, k2=k2, k3=k3,
                                    m=C.MIXED_M, seed=seed, mode=mode))
    elif suite == "hard":
        for k, m in C.HARD_POINTS:
            for seed in C.SEEDS:
                for mode in C.HARD_MODES:
                    out.append(dict(suite=suite, k=k, m=m, seed=seed, mode=mode))
    elif suite == "random":
        k, m = C.RANDOM_POINT
        out = [dict(suite=suite, k=k, m=m, seed=seed, mode="random-unimodular") for seed in C.SEEDS]
    elif suite == "diagnostics":
        out = [dict(suite=suite, k=k, seed=seed, mode="all", m_values=list(C.M_VALUES))
               for k in C.DIAGNOSTIC_K for seed in C.SEEDS]
    else:
        raise ValueError(f"unknown suite: {suite}")
    return out


def check_configuration():
    if len(C.SEEDS) != 50 or len(set(C.SEEDS)) != 50:
        raise ValueError("exactly 50 distinct paired seeds are required")
    if C.MIXED_MODES != ("none", "qrcp-maxvol-shear"):
        raise ValueError("mixed preset must compare baseline with QRCP+MaxVol+Shear")
    if C.MAXVOL_CAP != 0 or C.SHEAR_CAP != 0:
        raise ValueError("full presets must use uncapped threshold termination")
    # The mixed driver delegates these thresholds to its constructor defaults.
    if (C.ETA_MV, C.ETA_SH) != (1e-6, 1e-4):
        raise ValueError("mixed constructor thresholds must also be updated if these defaults change")
    counts = {}
    for suite in C.SUITES:
        selected = jobs(suite)
        identifiers = [job_name(j, False) for j in selected]
        if len(identifiers) != len(set(identifiers)) or len(selected) != C.EXPECTED_JOBS[suite]:
            raise ValueError(f"unexpected job count or duplicate job in {suite}")
        counts[suite] = len(selected)
    print("Configuration verified: 50 paired seeds per point, mixed baseline/full, threshold-stopped full preprocessing.")
    print(json.dumps(counts, sort_keys=True))


def check_hashes():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {relative}")
    print("Source checksums verified.")


def environment():
    env = os.environ.copy()
    env.update({name: "1" for name in THREAD_VARS})
    env.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONDONTWRITEBYTECODE="1")
    return env


def prepare():
    if shutil.which("sage") is None:
        raise RuntimeError("SageMath must be installed and available on PATH")
    for name in ("reproduce_fig8_kyber.sage", "mixed_hints_preprocessing.sage"):
        subprocess.run(["sage", "--preparse", str(ROOT / "code" / name)], check=True, env=environment())


def job_name(job, exact_target):
    if job["suite"] == "mixed":
        point = f"{job['family']}_k1_{job['k1']}_k2_{job['k2']}_k3_{job['k3']}_m{job['m']}"
    elif job["suite"] == "diagnostics":
        point = f"k{job['k']}_m" + "-".join(map(str, job["m_values"]))
    else:
        point = f"k{job['k']}_m{job['m']}"
    exact = "_exact" if exact_target and job["suite"] in ("perfect", "hard") else ""
    return f"{job['suite']}_{point}_{job['mode']}_seed{job['seed']}{exact}"


def command(job, out, exact_target=True):
    seed = str(job["seed"])
    if job["suite"] == "diagnostics":
        cmd = ["sage", "-python", str(ROOT / "code/target_length_diagnostics.py"),
               "--seed", seed, "--k", str(job["k"]), "--m-values", *map(str, job["m_values"])]
    elif job["suite"] == "mixed":
        profile = f"{job['family']}-{job['k1']}-{job['k2']}-{job['k3']}"
        custom = f"{profile}:{job['k1']}:{job['k2']}:{job['k3']}:2:1"
        cmd = ["sage", "-python", str(ROOT / "code/mixed_hints_full_attack.py"),
               "--kyber-pilot", "--custom-profile", custom, "--profiles", profile,
               "--modes", job["mode"], "--seeds", seed, "--m-lwe", str(job["m"]),
               "--max-beta", str(C.MIXED_MAX_BETA), "--maxvol-exchanges", str(C.MAXVOL_CAP),
               "--shear-updates", str(C.SHEAR_CAP), "--shear-coeffs", *map(str, C.SHEAR_COEFFS)]
    else:
        cmd = ["sage", str(ROOT / "code/reproduce_fig8_kyber.sage"), "--seed", seed,
               "--points", f"{job['k']}:{job['m']}", "--preprocess", job["mode"],
               "--max-blocksize", str(C.HARD_MAX_BETA if job["suite"] == "hard" else C.PERFECT_MAX_BETA),
               "--maxvol-exchanges", str(C.MAXVOL_CAP), "--shear-updates", str(C.SHEAR_CAP),
               "--eta-mv", str(C.ETA_MV), "--eta-sh", str(C.ETA_SH),
               "--shear-coeffs", *map(str, C.SHEAR_COEFFS)]
        if exact_target or job["suite"] == "random":
            cmd.append("--require-exact-target")
        if job["suite"] == "random":
            cmd.extend(["--random-operations", str(C.RANDOM_OPERATIONS)])
    return [*cmd, "--out", str(out)]


def selected_jobs(args):
    selected = [job for suite in (C.SUITES if args.suite == "all" else (args.suite,)) for job in jobs(suite)]
    for key in ("seed", "k", "k1", "k2", "k3", "mode"):
        value = getattr(args, key)
        if value is not None:
            selected = [j for j in selected if j.get(key) == value]
    if args.m is not None:
        selected = [j for j in selected if j.get("m") == args.m or args.m in j.get("m_values", [])]
        selected = [{**j, "m_values": [args.m]} if j["suite"] == "diagnostics" else j for j in selected]
    if not selected:
        raise ValueError("no configured experiment matches the selected filters")
    return selected


def run_jobs(selected, args):
    if args.limit:
        selected = selected[:args.limit]
    out = args.output.resolve()
    pairs = [(j, out / (job_name(j, args.exact_target) + ".csv")) for j in selected]
    if args.dry_run:
        for job, path in pairs:
            print(shlex.join(command(job, path, args.exact_target)))
        return
    cpus = [int(c) for c in args.cpus.split(",")] if args.cpus else []
    if cpus and (len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0)):
        raise ValueError("--cpus must contain distinct logical CPUs available to this process")
    for _, path in pairs:
        if path.exists() or path.with_suffix(".log").exists():
            raise FileExistsError(f"Use a new output directory; refusing to overwrite {path.name}")
    prepare()
    out.mkdir(parents=True, exist_ok=True)
    def worker(partition, cpu):
        for job, path in partition:
            cmd = command(job, path, args.exact_target)
            if cpu is not None:
                cmd = ["taskset", "-c", str(cpu), *cmd]
            with path.with_suffix(".log").open("x") as log:
                subprocess.run(cmd, check=True, env=environment(), stdout=log, stderr=subprocess.STDOUT)
            with path.open(newline="") as handle:
                result = list(csv.DictReader(handle))
            expected = 4 * len(job["m_values"]) if job["suite"] == "diagnostics" else 1
            if len(result) != expected:
                raise RuntimeError(f"unexpected result count in {path.name}")
            # A beta-limit non-recovery is a valid experimental result, not a successful recovery.
            status = "diagnostic" if job["suite"] == "diagnostics" else result[0].get("success", result[0].get("phase"))
            print(f"Completed {path.name}: {status}", flush=True)
    workers = len(cpus) or 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, pairs[i::workers], cpus[i] if cpus else None) for i in range(workers)]
        for future in futures:
            future.result()


def smoke(output):
    output = output.resolve()
    if (output / "small_test.json").exists():
        raise FileExistsError("Use a new output directory for a repeat smoke test")
    prepare()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sage", "-python", str(ROOT / "code/mixed_hints_full_attack.py"),
                    "--small-test", "--seeds", "101", "202", "303", "--out", str(output / "small_test.json")],
                   check=True, env=environment())
    reports = json.loads((output / "small_test.json").read_text())
    if len(reports) != 6 or not all(r["target_member"] and r["recovered_secret_exact"] and r["non_target_rejected"] for r in reports):
        raise RuntimeError("small-instance correctness tests failed")
    print("Six small-instance membership/recovery tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "list", "run", "smoke"))
    parser.add_argument("--suite", choices=(*C.SUITES, "all"), default="perfect")
    for key in ("seed", "k", "m", "k1", "k2", "k3"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--mode", choices=("none", "qrcp", "qrcp-maxvol", "qrcp-maxvol-shear", "random-unimodular", "all"))
    parser.add_argument("--limit", type=int, default=1, help="Maximum jobs to run; 0 explicitly selects all matching jobs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--cpus", help="Comma-separated logical CPUs; one single-threaded worker per CPU")
    parser.add_argument("--exact-target", action="store_true", default=True,
                        help="Require exact target recovery (default; retained for compatibility)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    check_configuration()
    if args.action == "check":
        check_hashes()
    elif args.action == "smoke":
        smoke(args.output)
    elif args.action == "list":
        selected = selected_jobs(args)
        print(json.dumps(dict(Counter(j["suite"] for j in selected)), sort_keys=True))
        print(f"Selected {len(selected)} jobs before the run limit. No attacks were started.")
    else:
        run_jobs(selected_jobs(args), args)


if __name__ == "__main__":
    main()
