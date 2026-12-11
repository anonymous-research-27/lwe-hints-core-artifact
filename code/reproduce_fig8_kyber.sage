import argparse
import csv
import math
import os
import random
import subprocess
import tempfile
import time

import numpy as np
from scipy.linalg import qr
from fpylll import BKZ as BKZ_FPYLLL, FPLLL, GSO, IntegerMatrix
from fpylll.algorithms.bkz2 import BKZReduction as BKZ2
from random import randrange


# Standard deviations of CBD(eta=3) and uniform {-1, 0, 1}, respectively.
DEFAULT_SIGMA = math.sqrt(3.0 / 2.0)
DEFAULT_SIGMA_EPSILON = math.sqrt(2.0 / 3.0)


def contains_exact_target(basis, target):
    """Check every row, independently of the length or position of the first."""
    rows = basis.nrows() if callable(basis.nrows) else basis.nrows
    return any(vector(ZZ, list(basis[i])) in (target, -target) for i in range(rows))


def result_row(k, mm_lwe, beta, started, phase, pre_info, cpu_started=None, exact_target_found=None):
    seconds = time.time() - started
    preprocess_seconds = pre_info.get("preprocess_seconds")
    attack_seconds = None
    if preprocess_seconds is not None:
        attack_seconds = seconds - preprocess_seconds
    row = {
        "k": k,
        "m": mm_lwe,
        "beta": beta,
        "seconds": seconds,
        "preprocess_seconds": preprocess_seconds,
        "attack_seconds": attack_seconds,
        "phase": phase,
        "cpu_seconds": None if cpu_started is None else time.process_time() - cpu_started,
        "exact_target_found": exact_target_found,
    }
    row.update(pre_info)
    return row


def flatter_reduce(L):
    rows = []
    for i in range(L.nrows()):
        rows.append("[" + " ".join(str(L[i, j]) for j in range(L.ncols())) + "]")
    payload = "[\n" + "\n".join(rows) + "\n]"

    with tempfile.TemporaryDirectory(prefix="cao_lwe_") as td:
        in_path = os.path.join(td, "in.txt")
        out_path = os.path.join(td, "out.txt")
        with open(in_path, "w") as f:
            f.write(payload)
        env = os.environ.copy()
        # Use the caller's library search path; no machine-specific directories.
        subprocess.check_output(["flatter", "-v", in_path, out_path], env=env)

        parsed = []
        with open(out_path, "r") as f:
            for line in f:
                line = line.lstrip("[").rstrip("\n").rstrip("]")
                if len(line) == 0:
                    break
                parsed.append([int(x) for x in line.split(" ") if x and x != "]"])

    M = matrix(ZZ, len(parsed), len(parsed[0]))
    for i, row in enumerate(parsed):
        for j, value in enumerate(row):
            M[i, j] = value
    return M


def binomial_dist(eta):
    s = 0
    for _ in range(eta):
        s += randrange(2)
    return s


def binomial_vec(n, eta):
    return np.array([binomial_dist(2 * eta) - eta for _ in range(n)])


def uniform_vec(n, a, b):
    return np.array([randrange(a, b) for _ in range(n)])


def rotMatrix(poly, cyclotomic=False):
    n = len(poly)
    A = np.array([[0] * n for _ in range(n)])
    for i in range(n):
        for j in range(n):
            c = -1 if cyclotomic and j < i else 1
            A[i][j] = c * poly[(j - i) % n]
    return A


def module(polys, rows, cols):
    blocks = []
    for i in range(rows):
        row = []
        for j in range(cols):
            row.append(rotMatrix(polys[i * cols + j], cyclotomic=True))
        blocks.append(row)
    return np.block(blocks)


def kyberGen(variant):
    if variant not in [512, 768, 1024]:
        raise NotImplementedError("kyberGen supports only 512, 768, 1024")
    n = 256
    q = 3329
    k = variant // n
    eta = 3 if k == 2 else 2
    s = binomial_vec(variant, eta)
    e = binomial_vec(variant, eta)
    polys = [uniform_vec(n, 0, q) for _ in range(k * k)]
    A = module(polys, k, k)
    return A, s, e, q


def generateHints(s, q, k, centered):
    n = len(s)
    V = []
    L = []
    for _ in range(k):
        if centered:
            v = np.array([randrange(-int((q - 1) / 2), int((q + 1) / 2)) for _ in range(n)])
        else:
            v = np.array([randrange(q) for _ in range(n)])
        V.append(v)
        L.append(int(v.dot(s)))
    return V, L


def centered_mod_matrix(M, q):
    M = matrix(ZZ, M)
    for i in range(M.nrows()):
        for j in range(M.ncols()):
            if M[i, j] > q // 2:
                M[i, j] -= q
    return M


def target_norm_sq(e, s_tail, mm):
    return (
        ((e.transpose()[:mm]).transpose()).norm() ** 2
        + s_tail.norm() ** 2
        + 1.5
    )


def permutation_matrix_from_order(order):
    n = len(order)
    E = zero_matrix(ZZ, n, n)
    for new_pos, old_pos in enumerate(order):
        E[new_pos, old_pos] = 1
    return E


def qrcp_initialization(Z):
    """Algorithm 1 in the tex: QRCP on Z^T, returned as a row permutation."""
    n = Z.nrows()
    r = Z.ncols()
    X = np.array(Z.transpose(), dtype=np.float64)
    _, _, piv = qr(X, pivoting=True, mode="economic")
    selected = list(map(int, piv[:r]))
    rest = [i for i in range(n) if i not in set(selected)]
    order = selected + rest
    return selected, permutation_matrix_from_order(order), order


def maxvol_local_exchange(Z, order, eta_mv=1e-6, max_exchanges=50):
    """Algorithm 2 in the tex: local row exchanges after QRCP.

    max_exchanges=0 means no exchange cap; stop only at the threshold.
    """
    n = Z.nrows()
    r = Z.ncols()
    Z_np = np.array(Z, dtype=np.float64)
    Zcur = Z_np[order, :]
    K = np.linalg.inv(Zcur[:r, :])
    C = Zcur @ K
    exchanges = 0

    while True:
        if max_exchanges > 0 and exchanges >= max_exchanges:
            break
        tail = np.abs(C[r:, :])
        off_j, i_star = np.unravel_index(np.argmax(tail), tail.shape)
        j_star = r + int(off_j)
        i_star = int(i_star)
        c_j = C[j_star, :].copy()
        pivot_gain = abs(c_j[i_star])
        if pivot_gain <= 1.0 + eta_mv:
            break

        delta = np.zeros(r)
        delta[i_star] = 1.0
        denom = c_j[i_star]
        K = K - np.outer(K[:, i_star], c_j - delta) / denom
        C_hat = C - np.outer(C[:, i_star], c_j - delta) / denom
        C_hat[[i_star, j_star], :] = C_hat[[j_star, i_star], :]
        C = C_hat
        Zcur[[i_star, j_star], :] = Zcur[[j_star, i_star], :]
        order[i_star], order[j_star] = order[j_star], order[i_star]
        exchanges += 1

    return order[:r], permutation_matrix_from_order(order), order, exchanges


def rho_log_value(H, E_inv, r, d, sigma=DEFAULT_SIGMA, c_sigma=1.0):
    sign, log_det_abs = np.linalg.slogdet(H[:r, :])
    if sign == 0:
        return float("-inf")
    n = E_inv.nrows()
    E_inv_np = np.array(E_inv, dtype=np.float64)
    tail_norm_sq = np.linalg.norm(E_inv_np[:, r:n]) ** 2
    return float(log_det_abs / d - 0.5 * np.log(sigma ** 2 * tail_norm_sq + c_sigma))


def preprocessing_rho(Z, E, mm_lwe, sigma=DEFAULT_SIGMA, E_inv=None):
    """Evaluate the paper's rho objective after a preprocessing stage."""
    n = Z.nrows()
    r = Z.ncols()
    d = mm_lwe + n - r + 1
    c_sigma = mm_lwe * sigma ** 2 + 1.0
    if E_inv is None:
        E_inv = E.inverse()
    H = np.array(E * Z, dtype=np.float64)
    log_rho = rho_log_value(H, E_inv, r, d, sigma=sigma, c_sigma=c_sigma)
    rho = float(np.exp(log_rho)) if log_rho < 700 else float("inf")
    return rho, log_rho


def random_unimodular_preprocessor(Z, mm_lwe, seed, operations=512, coeffs=(-2, -1, 1, 2), sigma=DEFAULT_SIGMA):
    """Apply unfiltered random elementary row additions to the identity."""
    n = Z.nrows()
    rng = random.Random(int(seed))
    E = identity_matrix(ZZ, n)
    E_inv = identity_matrix(ZZ, n)
    for _ in range(operations):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        c = int(rng.choice(tuple(coeffs)))
        E[i, :] = E[i, :] + c * E[j, :]
        E_inv[:, j] = E_inv[:, j] - c * E_inv[:, i]
    rho, log_rho = preprocessing_rho(Z, E, mm_lwe, sigma=sigma, E_inv=E_inv)
    return E, E_inv, {
        "mode": "random-unimodular",
        "random_operations": int(operations),
        "random_coeffs": " ".join(str(c) for c in coeffs),
        "transformation_seed": int(seed),
        "maxvol_exchanges": 0,
        "shear_updates": 0,
        "rho": rho,
        "log_rho": log_rho,
    }


def rows_by_order(M, order):
    return matrix(ZZ, [list(M.row(i)) for i in order])


def shear_search(Z, E_ini, mm_lwe, order_ini=None, k3=0, sigma=DEFAULT_SIGMA, sigma_epsilon=DEFAULT_SIGMA_EPSILON, coeffs=(-2, -1, 1, 2), eta_sh=1e-4, max_updates=20):
    """Algorithm 3 in the tex, specialized to the perfect-hint experiment by default.

    max_updates=0 means no update cap; stop only at the threshold.
    """
    n = Z.nrows()
    r = Z.ncols()
    d = mm_lwe + n - r + 1
    c_sigma = mm_lwe * sigma ** 2 + k3 * sigma_epsilon ** 2 + 1.0

    E = matrix(ZZ, E_ini)
    E_inv = E.transpose()
    H_exact = rows_by_order(Z, order_ini) if order_ini is not None else E * Z
    H = np.array(H_exact, dtype=np.float64)
    G_inv = np.array(E_inv.transpose() * E_inv, dtype=np.float64)
    Q2 = sigma ** 2 * sum(E_inv[a, b] ** 2 for a in range(n) for b in range(r, n)) + c_sigma
    K = np.linalg.inv(H[:r, :])
    gamma = H[r:, :] @ K

    initial_log_rho = rho_log_value(np.array(H_exact, dtype=np.float64), E_inv, r, d, sigma=sigma, c_sigma=c_sigma)
    initial_rho = float(np.exp(initial_log_rho)) if initial_log_rho < 700 else float("inf")
    updates = 0
    last_accepted_gain = None
    final_candidate_gain = None
    stopped_by = "cap"
    while True:
        if max_updates > 0 and updates >= max_updates:
            break
        best = None
        diag = np.diag(G_inv)
        diag_R = diag[:r]
        diag_H = diag[r:n]
        G_HR = G_inv[r:n, :r]
        G_HH = G_inv[r:n, r:n]

        for c in coeffs:
            c = int(c)

            # Determinant-length candidates: i in R, j in H.
            a_mult = np.abs(1.0 + c * gamma)
            q_new = Q2 + sigma ** 2 * (c * c * diag_R[None, :] - 2.0 * c * G_HR)
            gain = np.where((a_mult > 0.0) & (q_new > 0.0), (a_mult ** (1.0 / d)) / np.sqrt(q_new / Q2), -np.inf)
            flat = int(np.argmax(gain))
            j_off, i = np.unravel_index(flat, gain.shape)
            if best is None or gain[j_off, i] > best[-1]:
                best = (int(i), r + int(j_off), c, float(q_new[j_off, i]), float(gain[j_off, i]))

            # Length-cleaning candidates: i,j in H, i != j.
            q_new = Q2 + sigma ** 2 * (c * c * diag_H[None, :] - 2.0 * c * G_HH)
            gain = np.where(q_new > 0.0, 1.0 / np.sqrt(q_new / Q2), -np.inf)
            np.fill_diagonal(gain, -np.inf)
            flat = int(np.argmax(gain))
            j_off, i_off = np.unravel_index(flat, gain.shape)
            if best is None or gain[j_off, i_off] > best[-1]:
                best = (r + int(i_off), r + int(j_off), c, float(q_new[j_off, i_off]), float(gain[j_off, i_off]))

        if best is None or best[-1] <= 1.0 + eta_sh:
            final_candidate_gain = None if best is None else float(best[-1])
            stopped_by = "threshold"
            break

        i, j, c, Q2, gain_value = best
        last_accepted_gain = float(gain_value)
        E[i, :] = E[i, :] + c * E[j, :]
        H[i, :] = H[i, :] + c * H[j, :]
        H_exact[i, :] = H_exact[i, :] + c * H_exact[j, :]
        E_inv[:, j] = E_inv[:, j] - c * E_inv[:, i]

        tau = G_inv[j, j] - 2.0 * c * G_inv[j, i] + c * c * G_inv[i, i]
        for ell in range(n):
            if ell == j:
                continue
            G_inv[ell, j] = G_inv[ell, j] - c * G_inv[ell, i]
            G_inv[j, ell] = G_inv[ell, j]
        G_inv[j, j] = tau

        if i < r:
            gamma_j = gamma[j - r, :].copy()
            theta = 1.0 + c * gamma_j[i]
            K = K - c * np.outer(K[:, i], gamma_j) / theta
            gamma = gamma - c * np.outer(gamma[:, i], gamma_j) / theta
        else:
            gamma[i - r, :] = gamma[i - r, :] + c * gamma[j - r, :]
        updates += 1

    log_rho = rho_log_value(np.array(H_exact, dtype=np.float64), E_inv, r, d, sigma=sigma, c_sigma=c_sigma)
    rho = float(np.exp(log_rho)) if log_rho < 700 else float("inf")
    shear_info = {
        "shear_updates": updates,
        "shear_cap_reached": int(stopped_by == "cap" and max_updates > 0),
        "shear_stopped_by": stopped_by,
        "shear_initial_rho": initial_rho,
        "shear_initial_log_rho": initial_log_rho,
        "shear_final_rho": rho,
        "shear_final_log_rho": log_rho,
        "shear_log_rho_delta": log_rho - initial_log_rho,
        "shear_last_accepted_gain": last_accepted_gain,
        "shear_final_candidate_gain": final_candidate_gain,
    }
    return E, E_inv, rho, log_rho, shear_info


def unimodular_preprocess_perfect_hints(Z, mm_lwe, mode="none", eta_mv=1e-6, maxvol_exchanges=50, shear_updates=20, eta_sh=1e-4, shear_coeffs=(-2, -1, 1, 2), sigma=DEFAULT_SIGMA, transformation_seed=0, random_operations=512):
    n = Z.nrows()
    if mode == "none":
        E = identity_matrix(ZZ, n)
        return E, E, {"mode": "none", "maxvol_exchanges": 0, "shear_updates": 0, "rho": None, "log_rho": None}
    if mode == "random-unimodular":
        return random_unimodular_preprocessor(
            Z,
            mm_lwe,
            seed=transformation_seed,
            operations=random_operations,
            coeffs=shear_coeffs,
            sigma=sigma,
        )

    _, E_qr, order = qrcp_initialization(Z)
    qrcp_rho, qrcp_log_rho = preprocessing_rho(Z, E_qr, mm_lwe, sigma=sigma)
    if mode == "qrcp":
        E = E_qr
        E_inv = E.inverse()
        info = {
            "mode": mode,
            "maxvol_exchanges": 0,
            "shear_updates": 0,
            "qrcp_rho": qrcp_rho,
            "qrcp_log_rho": qrcp_log_rho,
            "maxvol_rho": None,
            "maxvol_log_rho": None,
            "maxvol_log_rho_delta": None,
            "rho": qrcp_rho,
            "log_rho": qrcp_log_rho,
        }
        return E, E_inv, info

    _, E_mv, order, exchanges = maxvol_local_exchange(Z, order, eta_mv=eta_mv, max_exchanges=maxvol_exchanges)
    maxvol_rho, maxvol_log_rho = preprocessing_rho(Z, E_mv, mm_lwe, sigma=sigma)
    stage_info = {
        "qrcp_rho": qrcp_rho,
        "qrcp_log_rho": qrcp_log_rho,
        "maxvol_rho": maxvol_rho,
        "maxvol_log_rho": maxvol_log_rho,
        "maxvol_log_rho_delta": maxvol_log_rho - qrcp_log_rho,
    }
    if mode == "qrcp-maxvol":
        E = E_mv
        E_inv = E.inverse()
        info = {
            "mode": mode,
            "maxvol_exchanges": exchanges,
            "shear_updates": 0,
            "rho": maxvol_rho,
            "log_rho": maxvol_log_rho,
        }
        info.update(stage_info)
        return E, E_inv, info

    if mode != "qrcp-maxvol-shear":
        raise ValueError("unknown preprocessing mode: %s" % mode)

    E, E_inv, rho, log_rho, shear_info = shear_search(
        Z,
        E_mv,
        mm_lwe=mm_lwe,
        order_ini=order,
        sigma=sigma,
        coeffs=tuple(shear_coeffs),
        eta_sh=eta_sh,
        max_updates=shear_updates,
    )
    info = {"mode": mode, "maxvol_exchanges": exchanges, "rho": rho, "log_rho": log_rho}
    info.update(stage_info)
    info.update(shear_info)
    return E, E_inv, info


def run_experiment(k, mm_lwe, max_blocksize=40, seed=0, preprocess="none", maxvol_exchanges=50, shear_updates=20, eta_mv=1e-6, eta_sh=1e-4, shear_coeffs=(-2, -1, 1, 2), preprocess_only=False, transformation_seed=None, random_operations=512, require_exact_target=True):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    FPLLL.set_precision(120)

    A, s, e, q = kyberGen(512)
    b = (s.dot(A) + e) % q
    n = len(s)
    m = len(e)
    if mm_lwe >= m:
        raise ValueError("mm_lwe must be smaller than the available LWE samples")

    V, L = generateHints(s, q, k, centered=True)
    V = matrix(V).transpose()
    L = matrix(ZZ, vector(L))
    A = matrix(ZZ, A)
    e = matrix(vector(e))
    s = matrix(vector(s))
    b = matrix(vector(b))

    started = time.time()
    cpu_started = time.process_time()
    pre_started = time.time()
    E, E_inv, pre_info = unimodular_preprocess_perfect_hints(
        V,
        mm_lwe,
        mode=preprocess,
        eta_mv=eta_mv,
        maxvol_exchanges=maxvol_exchanges,
        shear_updates=shear_updates,
        eta_sh=eta_sh,
        shear_coeffs=shear_coeffs,
        transformation_seed=(int(seed) ^^ 0x52A4D0C7) if transformation_seed is None else transformation_seed,
        random_operations=random_operations,
    )
    pre_info["preprocess_seconds"] = time.time() - pre_started
    pre_info["sigma_squared"] = DEFAULT_SIGMA ** 2
    pre_info["stopping_rule"] = "exact_target" if require_exact_target else "norm"
    if preprocess != "none":
        print("preprocess:", pre_info, flush=True)
    if preprocess_only:
        return result_row(k, mm_lwe, None, started, "preprocess_only", pre_info, cpu_started=cpu_started)

    A = matrix(Zmod(q), E * A)
    V = E * V
    u = matrix(ZZ, s * E_inv)
    s_tail = (u.transpose()[k:]).transpose()
    sis_target = vector(ZZ, list(s_tail[0]) + [-1])

    VV = block_matrix(ZZ, [[V, zero_matrix(n, 1)], [L, ones_matrix(1, 1)]], subdivide=False)
    VV_HNF, UVV = VV.echelon_form(transformation=True)
    assert VV_HNF[k][-1] == 1

    SIS_0 = block_matrix(
        ZZ,
        [
            [block_matrix([[zero_matrix(k, n - k)], [identity_matrix(n - k)]]), zero_matrix(n, 1)],
            [zero_matrix(1, n - k), ones_matrix(1, 1)],
        ],
        subdivide=False,
    )
    SIS_1 = (UVV * SIS_0)[k:]
    SIS_B = flatter_reduce(matrix(SIS_1))

    sis_exact = contains_exact_target(SIS_B, sis_target)
    if sis_exact or (not require_exact_target and SIS_B[0].norm() ** 2 <= s_tail.norm() ** 2 + 1.5):
        return result_row(k, mm_lwe, 0, started, "LLL", pre_info, cpu_started=cpu_started, exact_target_found=sis_exact)

    U_SIS_LLL = SIS_1.solve_left(SIS_B)
    UU = matrix(ZZ, U_SIS_LLL)

    mm0 = 0
    mm = 0
    AB_part = matrix(
        ZZ,
        matrix(ZZ, U_SIS_LLL)
        * (
            UVV
            * block_matrix(
                Zmod(q),
                [[(A.transpose()[:mm]).transpose()], [(b.transpose()[:mm]).transpose()]],
                subdivide=False,
            )
        )[k:],
    )
    AB_part = centered_mod_matrix(AB_part, q)
    SIS_LWE_basis = block_matrix([[q * identity_matrix(mm), zero_matrix(mm, n - k + 1)], [AB_part, SIS_B]], subdivide=False)

    B = IntegerMatrix.from_matrix(SIS_LWE_basis)
    MB = GSO.Mat(B, float_type="mpfr")
    MB.update_gso()
    bkz2 = BKZ2(MB)
    par = BKZ_FPYLLL.Param(10, strategies=BKZ_FPYLLL.DEFAULT_STRATEGY, max_loops=8, flags=BKZ_FPYLLL.MAX_LOOPS)
    bkz2(par)

    U_BKZ = matrix(ZZ, (SIS_LWE_basis.solve_left(matrix(B))).transpose()[mm - mm0:]).transpose()
    UU = U_BKZ * UU
    mm0 = mm
    mm = mm_lwe

    AB_part = matrix(
        ZZ,
        matrix(ZZ, UU)
        * (
            UVV
            * block_matrix(
                Zmod(q),
                [[(A.transpose()[:mm]).transpose()], [(b.transpose()[:mm]).transpose()]],
                subdivide=False,
            )
        )[k:],
    )
    AB_part = centered_mod_matrix(AB_part, q)
    SIS_LWE_basis = block_matrix(
        [[zero_matrix(mm - mm0, mm0), q * identity_matrix(mm - mm0), zero_matrix(mm - mm0, n - k + 1)], [AB_part, UU * SIS_1]],
        subdivide=False,
    )
    B = flatter_reduce(SIS_LWE_basis)
    B = IntegerMatrix.from_matrix(B)
    MB = GSO.Mat(B, float_type="mpfr")
    MB.update_gso()
    bkz2 = BKZ2(MB)

    bound = target_norm_sq(e, s_tail, mm)
    full_target = vector(ZZ, [-int(x) for x in list(e[0])[:mm]] + list(s_tail[0]) + [-1])
    if require_exact_target and contains_exact_target(B, full_target):
        return result_row(k, mm_lwe, 0, started, "LLL", pre_info, cpu_started=cpu_started, exact_target_found=True)
    for beta in range(5, max_blocksize + 1):
        print(f"k={k} m={mm_lwe} BKZ-{beta}", flush=True)
        par = BKZ_FPYLLL.Param(beta, strategies=BKZ_FPYLLL.DEFAULT_STRATEGY, max_loops=8, flags=BKZ_FPYLLL.MAX_LOOPS)
        bkz2(par)
        exact_found = contains_exact_target(MB.B, full_target)
        if exact_found or (not require_exact_target and MB.B[0].norm() ** 2 <= bound):
            return result_row(k, mm_lwe, beta, started, "BKZ", pre_info, cpu_started=cpu_started, exact_target_found=exact_found)

    return result_row(k, mm_lwe, None, started, "not_found", pre_info, cpu_started=cpu_started, exact_target_found=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", nargs="+", default=["200:10", "200:100", "200:200"])
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--max-blocksize", type=int, default=40)
    parser.add_argument("--out", default="fig8_representative.csv")
    parser.add_argument("--preprocess", choices=["none", "qrcp", "qrcp-maxvol", "qrcp-maxvol-shear", "random-unimodular"], default="none")
    parser.add_argument("--maxvol-exchanges", type=int, default=20, help="0 means no exchange cap; stop only at the MaxVol threshold")
    parser.add_argument("--shear-updates", type=int, default=10, help="0 means no update cap; stop only at the shear threshold")
    parser.add_argument("--eta-mv", type=float, default=1e-6)
    parser.add_argument("--eta-sh", type=float, default=1e-4)
    parser.add_argument("--shear-coeffs", nargs="+", type=int, default=[-2, -1, 1, 2])
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--transformation-seed", type=int)
    parser.add_argument("--random-operations", type=int, default=512)
    parser.add_argument("--require-exact-target", action="store_true", default=True,
                        help="Require exact target recovery (default; retained for compatibility)")
    args = parser.parse_args()

    rows = []
    for idx, point in enumerate(args.points):
        k, m = [int(x) for x in point.split(":")]
        row = run_experiment(
            k,
            m,
            max_blocksize=args.max_blocksize,
            seed=args.seed + idx,
            preprocess=args.preprocess,
            maxvol_exchanges=args.maxvol_exchanges,
            shear_updates=args.shear_updates,
            eta_mv=args.eta_mv,
            eta_sh=args.eta_sh,
            shear_coeffs=tuple(args.shear_coeffs),
            preprocess_only=args.preprocess_only,
            transformation_seed=args.transformation_seed,
            random_operations=args.random_operations,
            require_exact_target=args.require_exact_target,
        )
        print(row, flush=True)
        rows.append(row)

    fieldnames = [
        "k",
        "m",
        "beta",
        "seconds",
        "preprocess_seconds",
        "attack_seconds",
        "phase",
        "cpu_seconds",
        "exact_target_found",
        "mode",
        "maxvol_exchanges",
        "qrcp_rho",
        "qrcp_log_rho",
        "maxvol_rho",
        "maxvol_log_rho",
        "maxvol_log_rho_delta",
        "shear_updates",
        "shear_cap_reached",
        "shear_stopped_by",
        "shear_initial_rho",
        "shear_initial_log_rho",
        "shear_final_rho",
        "shear_final_log_rho",
        "shear_log_rho_delta",
        "shear_last_accepted_gain",
        "shear_final_candidate_gain",
        "rho",
        "log_rho",
        "random_operations",
        "random_coeffs",
        "transformation_seed",
    ]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
