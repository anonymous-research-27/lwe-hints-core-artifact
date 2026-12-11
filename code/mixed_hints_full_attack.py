#!/usr/bin/env sage-python
"""Independent mixed-hints correctness and full-attack driver.

This file deliberately does not modify the established perfect-hints driver or
the mixed-basis constructor.  It imports their pre-parsed modules and adds:

* reproducible modular/perfect/approximate hint generation;
* exact target-membership checks;
* exact secret recovery and verification from a returned lattice vector;
* a progressive-BKZ loop whose success condition is exact secret recovery.

Run with:
    sage -python mixed_hints_full_attack.py --small-test
"""

import argparse
import csv
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from fpylll import BKZ, FPLLL, GSO, IntegerMatrix, LLL
from fpylll.algorithms.bkz2 import BKZReduction
from sage.all import ZZ, diagonal_matrix, identity_matrix, matrix, vector


ROOT = Path(__file__).resolve().parent


def load_local_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse established implementations without changing either source file.
PERFECT = load_local_module("established_perfect_driver", "reproduce_fig8_kyber.sage.py")
MIXED = load_local_module("established_mixed_constructor", "mixed_hints_preprocessing.sage.py")


def random_matrix_zz(rng, rows, cols, lo, hi):
    return matrix(ZZ, rows, cols, [rng.randint(lo, hi) for _ in range(rows * cols)])


def centered_binomial(rng, eta):
    return sum(rng.randrange(2) for _ in range(2 * eta)) - eta


def make_mixed_hints(
    rng,
    secret,
    k1,
    k2,
    k3,
    modulus=2,
    epsilon_bound=1,
    coeff_bound=4,
    epsilon_eta=None,
):
    """Generate internally consistent modular, perfect, and approximate hints."""
    n = secret.ncols()
    while True:
        V = random_matrix_zz(rng, n, k1, -coeff_bound, coeff_bound)
        W = random_matrix_zz(rng, n, k2, -coeff_bound, coeff_bound)
        Y = random_matrix_zz(rng, n, k3, -coeff_bound, coeff_bound)
        Z = MIXED.horizontal_join(W, Y)
        if Z.rank() == k2 + k3:
            break

    moduli = [int(modulus)] * k1
    M = diagonal_matrix(ZZ, moduli)
    exact_modular = secret * V
    ell_v = [int(exact_modular[0, i] % moduli[i]) for i in range(k1)]
    ell_w = [int(x) for x in (secret * W).list()]
    if epsilon_eta is None:
        epsilon = [rng.randint(-epsilon_bound, epsilon_bound) for _ in range(k3)]
        epsilon_model = "bounded_uniform"
    else:
        epsilon = [centered_binomial(rng, epsilon_eta) for _ in range(k3)]
        epsilon_model = f"cbd_eta_{epsilon_eta}"
    exact_approx = secret * Y
    # Convention in the paper: <s,y_i> = ell_y_i + epsilon_i.
    ell_y = [int(exact_approx[0, i] - epsilon[i]) for i in range(k3)]
    return {
        "M": M,
        "V": V,
        "W": W,
        "Y": Y,
        "ell_v": ell_v,
        "ell_w": ell_w,
        "ell_y": ell_y,
        "epsilon": epsilon,
        "epsilon_model": epsilon_model,
        "moduli": moduli,
    }


def verify_hint_equations(secret, hints):
    modular = secret * hints["V"]
    for i, modulus in enumerate(hints["moduli"]):
        if int(modular[0, i] - hints["ell_v"][i]) % modulus != 0:
            return False
    if [int(x) for x in (secret * hints["W"]).list()] != hints["ell_w"]:
        return False
    approx = secret * hints["Y"]
    return all(
        int(approx[0, i]) == hints["ell_y"][i] + hints["epsilon"][i]
        for i in range(len(hints["epsilon"]))
    )


def target_vector(error, hints, aux, m):
    E_inv = aux["E_inv"]
    k2 = hints["W"].ncols()
    k3 = hints["Y"].ncols()
    r = k2 + k3
    u = error["secret"] * E_inv
    u_h = [int(x) for x in u[0, r:].list()]
    return vector(ZZ, [-int(x) for x in error["lwe_error"][:m]] + hints["epsilon"] + u_h + [-1])


def exact_row_membership(basis, target):
    coeff = basis.solve_left(target)
    integral = all(x in ZZ for x in coeff)
    return integral and coeff * basis == target, coeff


def certified_row_membership(basis, target, instance, hints, aux):
    """Build the target row-combination from the construction proof."""
    q = int(instance["q"])
    A = instance["A"]
    b = instance["b"]
    secret = instance["secret"]
    E_inv = aux["E_inv"]
    G = aux["G"]
    D = aux["D"]
    k1 = hints["V"].ncols()
    k2 = hints["W"].ncols()
    k3 = hints["Y"].ncols()
    r = k2 + k3
    m = A.ncols()
    s = k1 + k2

    modular_exact = secret * hints["V"]
    modular_quotients = []
    for i, modulus in enumerate(hints["moduli"]):
        delta = int(hints["ell_v"][i]) - int(modular_exact[0, i])
        if delta % int(modulus) != 0:
            return False, None
        modular_quotients.append(delta // int(modulus))

    u = secret * E_inv
    x_full = matrix(ZZ, 1, k1 + A.nrows(), modular_quotients + [int(v) for v in u.list()])
    z_full = G.solve_left(x_full)
    if not all(x in ZZ for x in z_full.list()):
        return False, None

    z_s = z_full[:, :s]
    ell_ex = matrix(ZZ, 1, s, list(hints["ell_v"]) + list(hints["ell_w"]))
    if z_s * D != ell_ex:
        return False, None

    z_g = z_full[:, s:]
    residual = secret * A - b
    target_first = matrix(ZZ, 1, m, list(target[:m]))
    q_part = target_first - residual
    q_coeffs = []
    for value in q_part.list():
        if int(value) % q != 0:
            return False, None
        q_coeffs.append(int(value) // q)

    coeff = vector(ZZ, q_coeffs + [int(v) for v in z_g.list()] + [-1])
    return coeff * basis == target, coeff


def recover_and_verify(candidate, instance, hints, aux):
    """Recover s exactly; return None for every non-target candidate."""
    tau = vector(ZZ, candidate)
    if tau[-1] == 1:
        tau = -tau
    if tau[-1] != -1:
        return None

    m = instance["A"].ncols()
    k2 = hints["W"].ncols()
    k3 = hints["Y"].ncols()
    r = k2 + k3
    n = instance["A"].nrows()
    h = n - r
    if len(tau) != m + k3 + h + 1:
        return None

    epsilon_hat = vector(ZZ, tau[m : m + k3])
    u_h = matrix(ZZ, 1, h, list(tau[m + k3 : -1]))
    Z_e = aux["E"] * MIXED.horizontal_join(hints["W"], hints["Y"])
    Z_r = Z_e[:r, :]
    Z_h = Z_e[r:, :]
    rhs = matrix(ZZ, 1, r, hints["ell_w"] + hints["ell_y"])
    if k3:
        for j in range(k3):
            rhs[0, k2 + j] += epsilon_hat[j]
    try:
        u_r = (rhs - u_h * Z_h) * Z_r.inverse()
    except (ArithmeticError, ValueError, ZeroDivisionError):
        return None
    if not all(x in ZZ for x in u_r.list()):
        return None

    u = matrix(ZZ, 1, n, u_r.list() + u_h.list())
    recovered = u * aux["E"]
    if recovered != instance["secret"]:
        return None
    if not verify_hint_equations(recovered, hints):
        return None

    q = instance["q"]
    residual = recovered * instance["A"] - instance["b"]
    recovered_error = [int(x) % q for x in residual.list()]
    # b = sA + e (mod q), hence sA - b = -e (mod q).
    expected_error = [(-int(x)) % q for x in instance["lwe_error"]]
    if recovered_error != expected_error:
        return None
    return recovered


def find_recovered_secret(integer_basis, instance, hints, aux):
    for i in range(integer_basis.nrows):
        recovered = recover_and_verify(list(integer_basis[i]), instance, hints, aux)
        if recovered is not None:
            return recovered, i
    return None, None


def matrix_max_entry_bits(basis):
    nrows = basis.nrows() if callable(basis.nrows) else basis.nrows
    ncols = basis.ncols() if callable(basis.ncols) else basis.ncols
    largest = 0
    for i in range(nrows):
        for j in range(ncols):
            largest = max(largest, abs(int(basis[i, j])))
    return largest.bit_length()


def progressive_attack(
    basis,
    instance,
    hints,
    aux,
    max_beta=30,
    check_lll=True,
    post_flatter_lll=False,
    instrument_bkz_lll=False,
):
    """Run the paper's Flatter-to-BKZ path and verify exact secret recovery."""
    flatter_started = time.perf_counter()
    reduced = IntegerMatrix.from_matrix(PERFECT.flatter_reduce(basis))
    flatter_seconds = time.perf_counter() - flatter_started
    flatter_max_entry_bits = matrix_max_entry_bits(reduced)
    post_flatter_lll_seconds = 0.0
    if post_flatter_lll:
        lll_started = time.perf_counter()
        LLL.reduction(reduced)
        post_flatter_lll_seconds = time.perf_counter() - lll_started

    bkz_lll_by_beta = {}

    def result(phase, beta, row, recovered, beta_seconds):
        bkz_seconds = sum(item["seconds"] for item in beta_seconds)
        bkz_lll_stats = [bkz_lll_by_beta[key] for key in sorted(bkz_lll_by_beta)]
        bkz_lll_seconds = (
            sum(item["seconds"] for item in bkz_lll_stats)
            if instrument_bkz_lll
            else None
        )
        return {
            "phase": phase,
            "beta": beta,
            "row": row,
            "recovered": recovered,
            "flatter_seconds": flatter_seconds,
            "flatter_max_entry_bits": flatter_max_entry_bits,
            "post_flatter_lll_seconds": post_flatter_lll_seconds,
            "bkz_seconds": bkz_seconds,
            "bkz_lll_seconds": bkz_lll_seconds,
            "bkz_tour_seconds": (
                max(0.0, bkz_seconds - bkz_lll_seconds)
                if instrument_bkz_lll
                else None
            ),
            "bkz_beta_seconds": beta_seconds,
            "bkz_lll_by_beta": bkz_lll_stats,
        }

    if check_lll:
        recovered, row = find_recovered_secret(reduced, instance, hints, aux)
        if recovered is not None:
            phase = "LLL" if post_flatter_lll else "Flatter"
            return result(phase, 0, row, recovered, [])

    gso = GSO.Mat(reduced, float_type="mpfr")
    gso.update_gso()
    bkz = BKZReduction(gso)
    active_beta = [None]
    if instrument_bkz_lll:
        original_bkz_lll = bkz.lll_obj

        class TimedBKZLLL:
            def __call__(self, *args, **kwargs):
                started = time.perf_counter()
                try:
                    return original_bkz_lll(*args, **kwargs)
                finally:
                    beta = active_beta[0]
                    stats = bkz_lll_by_beta.setdefault(
                        beta, {"beta": beta, "calls": 0, "seconds": 0.0}
                    )
                    stats["calls"] += 1
                    stats["seconds"] += time.perf_counter() - started

            def __getattr__(self, name):
                return getattr(original_bkz_lll, name)

        # Diagnostic-only wrapper around fpylll's internal LLL calls.
        bkz.lll_obj = TimedBKZLLL()
    beta_seconds = []
    for beta in range(5, max_beta + 1):
        print(f"mixed BKZ-{beta}", flush=True)
        params = BKZ.Param(beta, strategies=BKZ.DEFAULT_STRATEGY, max_loops=8, flags=BKZ.MAX_LOOPS)
        active_beta[0] = beta
        beta_started = time.perf_counter()
        bkz(params)
        beta_seconds.append({"beta": beta, "seconds": time.perf_counter() - beta_started})
        recovered, row = find_recovered_secret(gso.B, instance, hints, aux)
        if recovered is not None:
            return result("BKZ", beta, row, recovered, beta_seconds)
    return result("not_found", None, None, None, beta_seconds)


def make_small_instance(seed):
    rng = random.Random(seed)
    n, m, q = 12, 6, 97
    secret = random_matrix_zz(rng, 1, n, -2, 2)
    A = random_matrix_zz(rng, n, m, 0, q - 1)
    lwe_error = [rng.randint(-1, 1) for _ in range(m)]
    b_exact = secret * A + matrix(ZZ, 1, m, lwe_error)
    b = matrix(ZZ, 1, m, [int(x) % q for x in b_exact.list()])
    return {"A": A, "b": b, "q": q, "secret": secret, "lwe_error": lwe_error}


def make_kyber512_instance(seed, m_lwe=100):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    A, s, e, q = PERFECT.kyberGen(512)
    if m_lwe <= 0 or m_lwe > A.shape[1]:
        raise ValueError(f"m_lwe must be in 1..{A.shape[1]}")
    A = np.ascontiguousarray(A[:, :m_lwe])
    e = np.ascontiguousarray(e[:m_lwe])
    b = (s.dot(A) + e) % q
    return {
        "A": matrix(ZZ, A),
        "b": matrix(ZZ, vector(b)),
        "q": int(q),
        "secret": matrix(ZZ, vector(s)),
        "lwe_error": [int(x) for x in e],
    }


def kyber_mixed_hints_for_profile(seed, secret, profile, q):
    rng = random.Random(seed ^ 0xA51C2026)
    coeff_bound = (int(q) - 1) // 2
    return make_mixed_hints(
        rng,
        secret,
        k1=profile["k1"],
        k2=profile["k2"],
        k3=profile["k3"],
        modulus=profile.get("modulus", 2),
        epsilon_bound=profile.get("epsilon_bound", 1),
        coeff_bound=coeff_bound,
        epsilon_eta=profile.get("epsilon_eta"),
    )


MIXED_PROFILES = {
    "P": {"k1": 0, "k2": 200, "k3": 0, "modulus": 2, "epsilon_bound": 0},
    "P+A": {"k1": 0, "k2": 150, "k3": 50, "modulus": 2, "epsilon_bound": 1},
    "M+P": {"k1": 50, "k2": 150, "k3": 0, "modulus": 2, "epsilon_bound": 0},
    "M+P+A": {"k1": 40, "k2": 120, "k3": 40, "modulus": 2, "epsilon_bound": 1},
    "M+P+A-sigma2": {"k1": 40, "k2": 120, "k3": 40, "modulus": 2, "epsilon_bound": 2},
    "M+P+A-sigma4": {"k1": 40, "k2": 120, "k3": 40, "modulus": 2, "epsilon_bound": 4},
    "P+A-190-10": {"k1": 0, "k2": 190, "k3": 10, "modulus": 2, "epsilon_bound": 1},
    "M+P-10-190": {"k1": 10, "k2": 190, "k3": 0, "modulus": 2, "epsilon_bound": 0},
    "M+P+A-10-190-10": {"k1": 10, "k2": 190, "k3": 10, "modulus": 2, "epsilon_bound": 1},
}


def parse_custom_profile(spec):
    """Parse legacy bounded profiles or NAME:K1:K2:K3:MODULUS:CBD:ETA."""
    parts = spec.split(":")
    if len(parts) not in (4, 6, 7):
        raise argparse.ArgumentTypeError(
            "custom profile must be NAME:K1:K2:K3, "
            "NAME:K1:K2:K3:MODULUS:EPSILON_BOUND, or "
            "NAME:K1:K2:K3:MODULUS:CBD:ETA"
        )
    name = parts[0]
    if not name:
        raise argparse.ArgumentTypeError("custom profile name must not be empty")
    try:
        k1, k2, k3 = (int(parts[i]) for i in range(1, 4))
        modulus = int(parts[4]) if len(parts) >= 6 else 2
        if len(parts) == 7:
            if parts[5].lower() != "cbd":
                raise argparse.ArgumentTypeError("seven-field profiles require the CBD marker")
            epsilon_eta = int(parts[6])
            epsilon_bound = epsilon_eta
        else:
            epsilon_eta = None
            epsilon_bound = int(parts[5]) if len(parts) == 6 else (0 if k3 == 0 else 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer in custom profile {spec!r}") from exc
    if min(k1, k2, k3) < 0:
        raise argparse.ArgumentTypeError("custom profile dimensions must be nonnegative")
    if modulus <= 0:
        raise argparse.ArgumentTypeError("custom profile modulus must be positive")
    if epsilon_bound < 0:
        raise argparse.ArgumentTypeError("custom profile epsilon bound must be nonnegative")
    if epsilon_eta is not None and epsilon_eta <= 0:
        raise argparse.ArgumentTypeError("CBD eta must be positive")
    return name, {
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "modulus": modulus,
        "epsilon_bound": epsilon_bound,
        "epsilon_eta": epsilon_eta,
    }


def profile_sigma_epsilon(profile):
    eta = profile.get("epsilon_eta")
    if eta is not None:
        return math.sqrt(eta / 2.0)
    bound = profile.get("epsilon_bound", 1)
    return math.sqrt(bound * (bound + 1) / 3.0)


def profile_catalog(custom_profiles):
    profiles = dict(MIXED_PROFILES)
    for spec in custom_profiles:
        name, profile = parse_custom_profile(spec)
        profiles[name] = profile
    return profiles


def construct(instance, hints, mode):
    return MIXED.construct_mixed_reduced_basis(
        instance["A"],
        instance["b"],
        instance["q"],
        hints["M"],
        hints["V"],
        hints["W"],
        hints["Y"],
        hints["ell_v"],
        hints["ell_w"],
        hints["ell_y"],
        preprocess_mode=mode,
        maxvol_exchanges=4,
        shear_updates=4,
    )


def construct_with_params(instance, hints, mode, maxvol_exchanges, shear_updates, shear_coeffs, sigma_epsilon):
    return MIXED.construct_mixed_reduced_basis(
        instance["A"],
        instance["b"],
        instance["q"],
        hints["M"],
        hints["V"],
        hints["W"],
        hints["Y"],
        hints["ell_v"],
        hints["ell_w"],
        hints["ell_y"],
        preprocess_mode=mode,
        maxvol_exchanges=maxvol_exchanges,
        shear_updates=shear_updates,
        shear_coeffs=tuple(shear_coeffs),
        sigma_epsilon=sigma_epsilon,
    )


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    try:
        if value in ZZ:
            return int(value)
    except TypeError:
        pass
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def run_small_test(seeds):
    reports = []
    for seed in seeds:
        instance = make_small_instance(seed)
        rng = random.Random(seed ^ 0x5A17)
        hints = make_mixed_hints(rng, instance["secret"], k1=2, k2=4, k3=2, modulus=2, epsilon_bound=1)
        if not verify_hint_equations(instance["secret"], hints):
            raise AssertionError("generated hint equations are inconsistent")

        for mode in ("none", "qrcp-maxvol-shear"):
            started = time.perf_counter()
            basis, aux = construct(instance, hints, mode)
            target = target_vector({**instance, "secret": instance["secret"]}, hints, aux, instance["A"].ncols())
            member, coeff = exact_row_membership(basis, target)
            if not member:
                raise AssertionError(f"target is not an integral row-lattice member: seed={seed}, mode={mode}")
            recovered_from_target = recover_and_verify(target, instance, hints, aux)
            if recovered_from_target != instance["secret"]:
                raise AssertionError(f"exact recovery from target failed: seed={seed}, mode={mode}")
            corrupted = vector(ZZ, target)
            corrupted[-1] = 0
            if recover_and_verify(corrupted, instance, hints, aux) is not None:
                raise AssertionError(f"non-target candidate was accepted: seed={seed}, mode={mode}")
            # Force at least one BKZ tour in the correctness suite so that the
            # same exact-recovery predicate used by future full experiments is
            # exercised on an actual BKZ output, not only on an LLL output.
            attack = progressive_attack(basis, instance, hints, aux, max_beta=20, check_lll=False)
            if attack["recovered"] != instance["secret"]:
                raise AssertionError(f"LLL/BKZ did not recover exact secret: seed={seed}, mode={mode}")
            reports.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "n": instance["A"].nrows(),
                    "m": instance["A"].ncols(),
                    "k1": hints["V"].ncols(),
                    "k2": hints["W"].ncols(),
                    "k3": hints["Y"].ncols(),
                    "target_member": True,
                    "membership_coeff_integral": all(x in ZZ for x in coeff),
                    "recovered_secret_exact": True,
                    "non_target_rejected": True,
                    "attack_phase": attack["phase"],
                    "beta": attack["beta"],
                    "flatter_seconds": attack["flatter_seconds"],
                    "flatter_max_entry_bits": attack["flatter_max_entry_bits"],
                    "post_flatter_lll_seconds": attack["post_flatter_lll_seconds"],
                    "bkz_seconds": attack["bkz_seconds"],
                    "bkz_lll_seconds": attack["bkz_lll_seconds"],
                    "bkz_tour_seconds": attack["bkz_tour_seconds"],
                    "bkz_lll_by_beta": attack["bkz_lll_by_beta"],
                    "seconds": time.perf_counter() - started,
                }
            )
    return reports


def run_kyber_precheck(seeds, profile_names, profile_map, modes, m_lwe, maxvol_exchanges, shear_updates, shear_coeffs):
    reports = []
    for seed in seeds:
        instance = make_kyber512_instance(seed, m_lwe=m_lwe)
        for profile_name in profile_names:
            profile = profile_map[profile_name]
            hints = kyber_mixed_hints_for_profile(seed, instance["secret"], profile, instance["q"])
            if not verify_hint_equations(instance["secret"], hints):
                raise AssertionError(f"generated hints inconsistent: seed={seed}, profile={profile_name}")
            for mode in modes:
                started = time.perf_counter()
                basis, aux = construct_with_params(
                    instance,
                    hints,
                    mode,
                    maxvol_exchanges=maxvol_exchanges,
                    shear_updates=shear_updates,
                    shear_coeffs=shear_coeffs,
                    sigma_epsilon=profile_sigma_epsilon(profile),
                )
                target = target_vector(instance, hints, aux, instance["A"].ncols())
                member, coeff = certified_row_membership(basis, target, instance, hints, aux)
                if not member:
                    raise AssertionError(f"target not in row lattice: seed={seed}, profile={profile_name}, mode={mode}")
                recovered = recover_and_verify(target, instance, hints, aux)
                if recovered != instance["secret"]:
                    raise AssertionError(f"target recovery failed: seed={seed}, profile={profile_name}, mode={mode}")
                corrupted = vector(ZZ, target)
                corrupted[-1] = 0
                if recover_and_verify(corrupted, instance, hints, aux) is not None:
                    raise AssertionError(f"non-target accepted: seed={seed}, profile={profile_name}, mode={mode}")
                metadata = json_ready(aux["metadata"])
                reports.append(
                    {
                        "seed": int(seed),
                        "profile": profile_name,
                        "mode": mode,
                        "n": instance["A"].nrows(),
                        "m": instance["A"].ncols(),
                        "q": instance["q"],
                        "k1": profile["k1"],
                        "k2": profile["k2"],
                        "k3": profile["k3"],
                        "epsilon_bound": profile.get("epsilon_bound", 1),
                        "epsilon_model": hints["epsilon_model"],
                        "basis_rows": basis.nrows(),
                        "basis_cols": basis.ncols(),
                        "target_member": True,
                        "membership_coeff_integral": all(x in ZZ for x in coeff),
                        "recovered_secret_exact": True,
                        "non_target_rejected": True,
                        "seconds": time.perf_counter() - started,
                        **{f"pre_{k}": v for k, v in metadata.items()},
                    }
                )
    return reports


def append_csv_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def completed_pilot_keys(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    keys = set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("success") != "True":
                continue
            keys.add(
                (
                    int(row["seed"]),
                    row["profile"],
                    row["mode"],
                    int(row["pre_m"]),
                    int(row["k1"]),
                    int(row["k2"]),
                    int(row["k3"]),
                )
            )
    return keys


def pilot_key(seed, profile_name, mode, m_lwe, profile):
    return (
        int(seed),
        profile_name,
        mode,
        int(m_lwe),
        int(profile["k1"]),
        int(profile["k2"]),
        int(profile["k3"]),
    )


def run_kyber_pilot(
    seeds,
    profile_names,
    profile_map,
    modes,
    m_lwe,
    max_beta,
    out_csv,
    maxvol_exchanges,
    shear_updates,
    shear_coeffs,
    post_flatter_lll,
    instrument_bkz_lll=False,
    rerun_existing=False,
):
    rows = []
    completed = set() if rerun_existing else completed_pilot_keys(out_csv)
    for seed in seeds:
        instance = make_kyber512_instance(seed, m_lwe=m_lwe)
        for profile_name in profile_names:
            profile = profile_map[profile_name]
            hints = kyber_mixed_hints_for_profile(seed, instance["secret"], profile, instance["q"])
            if not verify_hint_equations(instance["secret"], hints):
                raise AssertionError(f"generated hints inconsistent: seed={seed}, profile={profile_name}")
            for mode in modes:
                key = pilot_key(seed, profile_name, mode, m_lwe, profile)
                if key in completed:
                    print(
                        json.dumps(
                            {
                                "status": "skipped_existing",
                                "seed": int(seed),
                                "profile": profile_name,
                                "mode": mode,
                                "m_lwe": int(m_lwe),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    continue
                started = time.perf_counter()
                cpu_started = time.process_time()
                basis, aux = construct_with_params(
                    instance,
                    hints,
                    mode,
                    maxvol_exchanges=maxvol_exchanges,
                    shear_updates=shear_updates,
                    shear_coeffs=shear_coeffs,
                    sigma_epsilon=profile_sigma_epsilon(profile),
                )
                precheck_target = target_vector(instance, hints, aux, instance["A"].ncols())
                member, _ = certified_row_membership(basis, precheck_target, instance, hints, aux)
                if not member:
                    raise AssertionError(f"target not in row lattice: seed={seed}, profile={profile_name}, mode={mode}")
                basis_max_entry_bits = matrix_max_entry_bits(basis)
                attack_started = time.perf_counter()
                attack = progressive_attack(
                    basis,
                    instance,
                    hints,
                    aux,
                    max_beta=max_beta,
                    post_flatter_lll=post_flatter_lll,
                    instrument_bkz_lll=instrument_bkz_lll,
                )
                recovered = attack["recovered"] == instance["secret"]
                row = {
                    "seed": int(seed),
                    "profile": profile_name,
                    "mode": mode,
                    "k1": profile["k1"],
                    "k2": profile["k2"],
                    "k3": profile["k3"],
                    "epsilon_bound": profile.get("epsilon_bound", 1),
                    "epsilon_model": hints["epsilon_model"],
                    "beta": attack["beta"],
                    "phase": attack["phase"],
                    "row": attack["row"],
                    "success": bool(recovered),
                    "seconds": time.perf_counter() - started,
                    "cpu_seconds": time.process_time() - cpu_started,
                    "attack_seconds": time.perf_counter() - attack_started,
                    "basis_max_entry_bits": basis_max_entry_bits,
                    "flatter_seconds": attack["flatter_seconds"],
                    "flatter_max_entry_bits": attack["flatter_max_entry_bits"],
                    "post_flatter_lll_seconds": attack["post_flatter_lll_seconds"],
                    "bkz_seconds": attack["bkz_seconds"],
                    "bkz_lll_seconds": attack["bkz_lll_seconds"],
                    "bkz_tour_seconds": attack["bkz_tour_seconds"],
                    "bkz_beta_seconds": json.dumps(attack["bkz_beta_seconds"], separators=(",", ":")),
                    "bkz_lll_by_beta": json.dumps(attack["bkz_lll_by_beta"], separators=(",", ":")),
                    **{f"pre_{k}": v for k, v in json_ready(aux["metadata"]).items()},
                }
                rows.append(row)
                append_csv_rows(out_csv, [row])
                completed.add(key)
                print(json.dumps(json_ready(row), sort_keys=True), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-test", action="store_true")
    parser.add_argument("--kyber-precheck", action="store_true")
    parser.add_argument("--kyber-pilot", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--profiles", nargs="+", default=["P+A", "M+P", "M+P+A"])
    parser.add_argument("--custom-profile", action="append", default=[])
    parser.add_argument("--modes", nargs="+", choices=["none", "qrcp", "qrcp-maxvol", "qrcp-maxvol-shear"], default=["none", "qrcp-maxvol-shear"])
    parser.add_argument("--m-lwe", type=int, default=100)
    parser.add_argument("--max-beta", type=int, default=30)
    parser.add_argument("--maxvol-exchanges", type=int, default=20)
    parser.add_argument("--shear-updates", type=int, default=8)
    parser.add_argument("--shear-coeffs", nargs="+", type=int, default=[-2, -1, 1, 2])
    lll_group = parser.add_mutually_exclusive_group()
    lll_group.add_argument(
        "--post-flatter-lll",
        action="store_true",
        help="legacy diagnostic path: run an additional fpylll LLL after Flatter",
    )
    lll_group.add_argument(
        "--skip-post-flatter-lll",
        action="store_true",
        help="deprecated compatibility flag; Flatter-to-BKZ is now the default",
    )
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument(
        "--instrument-bkz-lll",
        action="store_true",
        help="diagnostic-only timing wrapper for fpylll's internal LLL calls",
    )
    parser.add_argument("--out", default="results/mixed_hints_correctness/small_test.json")
    args = parser.parse_args()
    selected = sum([args.small_test, args.kyber_precheck, args.kyber_pilot])
    if selected != 1:
        parser.error("select exactly one of --small-test, --kyber-precheck, or --kyber-pilot")

    FPLLL.set_precision(120)
    out = ROOT / args.out
    profiles = profile_catalog(args.custom_profile)
    unknown_profiles = sorted(set(args.profiles) - set(profiles))
    if unknown_profiles:
        parser.error("unknown profile(s): " + ", ".join(unknown_profiles))
    if args.small_test:
        reports = run_small_test(args.seeds)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(json_ready(reports), indent=2, sort_keys=True) + "\n")
    elif args.kyber_precheck:
        reports = run_kyber_precheck(
            args.seeds,
            args.profiles,
            profiles,
            args.modes,
            args.m_lwe,
            args.maxvol_exchanges,
            args.shear_updates,
            args.shear_coeffs,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(json_ready(reports), indent=2, sort_keys=True) + "\n")
    else:
        reports = run_kyber_pilot(
            args.seeds,
            args.profiles,
            profiles,
            args.modes,
            args.m_lwe,
            args.max_beta,
            out,
            args.maxvol_exchanges,
            args.shear_updates,
            args.shear_coeffs,
            args.post_flatter_lll,
            args.instrument_bkz_lll,
            args.rerun_existing,
        )
    print(json.dumps({"status": "passed", "cases": len(reports), "output": str(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
