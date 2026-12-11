#!/usr/bin/env sage-python
"""Measure transformed target lengths without running Flatter or BKZ."""

import argparse
import csv
import hashlib
import importlib.util
import math
import random
import time
from pathlib import Path

import numpy as np
from sage.all import ZZ, identity_matrix, matrix, vector


ROOT = Path(__file__).resolve().parent
GENERATED_DRIVER = ROOT / "reproduce_fig8_kyber.sage.py"
SOURCE_DRIVER = ROOT / "reproduce_fig8_kyber.sage"

METHODS = (
    ("baseline", "none"),
    ("qrcp", "qrcp"),
    ("qrcp_maxvol", "qrcp-maxvol"),
    ("qrcp_maxvol_shear", "qrcp-maxvol-shear"),
)

FIELDS = (
    "seed",
    "k",
    "m",
    "method",
    "mode",
    "target_norm",
    "target_norm_sq",
    "baseline_target_norm",
    "target_norm_ratio",
    "secret_tail_norm",
    "secret_tail_norm_sq",
    "baseline_secret_tail_norm",
    "secret_tail_norm_ratio",
    "error_head_norm",
    "error_head_norm_sq",
    "e_inv_tail_frobenius",
    "e_inv_tail_frobenius_sq",
    "max_abs_e",
    "max_abs_e_inv",
    "rho",
    "log_rho",
    "qrcp_log_rho",
    "maxvol_log_rho",
    "maxvol_log_rho_delta",
    "shear_updates",
    "shear_stopped_by",
    "shear_log_rho_delta",
    "maxvol_exchanges",
    "preprocess_seconds",
    "source_driver_sha256",
)


def load_driver():
    spec = importlib.util.spec_from_file_location("cao_attack_driver", GENERATED_DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def max_abs(M):
    return max(abs(int(value)) for value in M.list())


def build_rows(driver, seed, k, m_values):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    _, s_np, e_np, q = driver.kyberGen(512)
    V_np, _ = driver.generateHints(s_np, q, k, centered=True)
    V = matrix(ZZ, V_np).transpose()
    s = matrix(ZZ, vector(s_np))
    e = matrix(ZZ, vector(e_np))
    n = len(s_np)
    baseline_tail = (s.transpose()[k:]).transpose()
    baseline_tail_sq = int(baseline_tail.norm() ** 2)
    source_hash = sha256(SOURCE_DRIVER)

    rows = []
    for m in m_values:
        error_head = (e.transpose()[:m]).transpose()
        error_sq = int(error_head.norm() ** 2)
        baseline_target_sq = error_sq + baseline_tail_sq + 1
        baseline_target_norm = math.sqrt(baseline_target_sq)

        for method, mode in METHODS:
            started = time.time()
            E, E_inv, info = driver.unimodular_preprocess_perfect_hints(
                V,
                m,
                mode=mode,
                maxvol_exchanges=0,
                shear_updates=0,
                eta_mv=1e-6,
                eta_sh=1e-4,
                shear_coeffs=(-2, -1, 1, 2),
                sigma=driver.DEFAULT_SIGMA,
            )
            preprocess_seconds = time.time() - started
            # The original campaign filled baseline rho in a separate pass.
            # Compute it here, outside the timed preprocessing region.
            if mode == "none":
                info["rho"], info["log_rho"] = driver.preprocessing_rho(
                    V, identity_matrix(ZZ, n), m, sigma=driver.DEFAULT_SIGMA, E_inv=E_inv
                )
            transformed_secret = s * E_inv
            secret_tail = (transformed_secret.transpose()[k:]).transpose()
            secret_tail_sq = int(secret_tail.norm() ** 2)
            target_sq = error_sq + secret_tail_sq + 1
            frobenius_sq = sum(
                int(E_inv[row, col]) ** 2
                for row in range(n)
                for col in range(k, n)
            )
            rows.append(
                {
                    "seed": seed,
                    "k": k,
                    "m": m,
                    "method": method,
                    "mode": mode,
                    "target_norm": math.sqrt(target_sq),
                    "target_norm_sq": target_sq,
                    "baseline_target_norm": baseline_target_norm,
                    "target_norm_ratio": math.sqrt(target_sq / baseline_target_sq),
                    "secret_tail_norm": math.sqrt(secret_tail_sq),
                    "secret_tail_norm_sq": secret_tail_sq,
                    "baseline_secret_tail_norm": math.sqrt(baseline_tail_sq),
                    "secret_tail_norm_ratio": math.sqrt(secret_tail_sq / baseline_tail_sq),
                    "error_head_norm": math.sqrt(error_sq),
                    "error_head_norm_sq": error_sq,
                    "e_inv_tail_frobenius": math.sqrt(frobenius_sq),
                    "e_inv_tail_frobenius_sq": frobenius_sq,
                    "max_abs_e": max_abs(E),
                    "max_abs_e_inv": max_abs(E_inv),
                    "rho": info.get("rho"),
                    "log_rho": info.get("log_rho"),
                    "qrcp_log_rho": info.get("qrcp_log_rho"),
                    "maxvol_log_rho": info.get("maxvol_log_rho"),
                    "maxvol_log_rho_delta": info.get("maxvol_log_rho_delta"),
                    "shear_updates": info.get("shear_updates"),
                    "shear_stopped_by": info.get("shear_stopped_by"),
                    "shear_log_rho_delta": info.get("shear_log_rho_delta"),
                    "maxvol_exchanges": info.get("maxvol_exchanges"),
                    "preprocess_seconds": preprocess_seconds,
                    "source_driver_sha256": source_hash,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--m-values", type=int, nargs="+", default=[10, 100, 200])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    driver = load_driver()
    rows = build_rows(driver, args.seed, args.k, args.m_values)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
