import argparse
import json
import math
import time

import numpy as np
from scipy.linalg import qr


DEFAULT_SHEAR_COEFFS = (-2, -1, 1, 2)
# Standard deviations of CBD(eta=3) and uniform {-1, 0, 1}, respectively.
DEFAULT_SIGMA = math.sqrt(3.0 / 2.0)
DEFAULT_SIGMA_EPSILON = math.sqrt(2.0 / 3.0)


def permutation_matrix_from_order(order):
    n = len(order)
    E = zero_matrix(ZZ, n, n)
    for new_pos, old_pos in enumerate(order):
        E[new_pos, old_pos] = 1
    return E


def rows_by_order(M, order):
    return matrix(ZZ, [list(M.row(i)) for i in order])


def zero_rows(cols):
    return matrix(ZZ, 0, cols)


def qrcp_initialization(Z):
    """QRCP initialization from Algorithm 1: apply QRCP to Z^T."""
    n = Z.nrows()
    r = Z.ncols()
    if r == 0:
        return [], identity_matrix(ZZ, n), list(range(n))
    X = np.array(Z.transpose(), dtype=np.float64)
    _, _, piv = qr(X, pivoting=True, mode="economic")
    selected = list(map(int, piv[:r]))
    rest = [i for i in range(n) if i not in set(selected)]
    order = selected + rest
    return selected, permutation_matrix_from_order(order), order


def maxvol_local_exchange(Z, order, eta_mv=1e-6, max_exchanges=20):
    """MaxVol local row-exchange from Algorithm 2."""
    n = Z.nrows()
    r = Z.ncols()
    if r == 0:
        return [], identity_matrix(ZZ, n), list(range(n)), 0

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
        if abs(c_j[i_star]) <= 1.0 + eta_mv:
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
    if r == 0:
        log_det_abs = 0.0
    else:
        sign, log_det_abs = np.linalg.slogdet(H[:r, :])
        if sign == 0:
            return float("-inf")
    n = E_inv.nrows()
    E_inv_np = np.array(E_inv, dtype=np.float64)
    tail_norm_sq = np.linalg.norm(E_inv_np[:, r:n]) ** 2
    return float(log_det_abs / d - 0.5 * np.log(sigma ** 2 * tail_norm_sq + c_sigma))


def shear_search(Z, E_ini, mm_lwe, order_ini=None, k3=0, sigma=DEFAULT_SIGMA, sigma_epsilon=DEFAULT_SIGMA_EPSILON, coeffs=DEFAULT_SHEAR_COEFFS, eta_sh=1e-4, max_updates=10):
    """Length-penalized shear search from Algorithm 3."""
    n = Z.nrows()
    r = Z.ncols()
    if r == 0:
        E = identity_matrix(ZZ, n)
        return E, E, 0, None, None

    d = mm_lwe + n - (r - k3) + 1
    c_sigma = mm_lwe * sigma ** 2 + k3 * sigma_epsilon ** 2 + 1.0

    E = matrix(ZZ, E_ini)
    E_inv = E.transpose()
    H_exact = rows_by_order(Z, order_ini) if order_ini is not None else E * Z
    H = np.array(H_exact, dtype=np.float64)
    G_inv = np.array(E_inv.transpose() * E_inv, dtype=np.float64)
    Q2 = sigma ** 2 * sum(E_inv[a, b] ** 2 for a in range(n) for b in range(r, n)) + c_sigma
    K = np.linalg.inv(H[:r, :])
    gamma = H[r:, :] @ K

    updates = 0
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
            a_mult = np.abs(1.0 + c * gamma)
            q_new = Q2 + sigma ** 2 * (c * c * diag_R[None, :] - 2.0 * c * G_HR)
            gain = np.where((a_mult > 0.0) & (q_new > 0.0), (a_mult ** (1.0 / d)) / np.sqrt(q_new / Q2), -np.inf)
            flat = int(np.argmax(gain))
            j_off, i = np.unravel_index(flat, gain.shape)
            if best is None or gain[j_off, i] > best[-1]:
                best = (int(i), r + int(j_off), c, float(q_new[j_off, i]), float(gain[j_off, i]))

            q_new = Q2 + sigma ** 2 * (c * c * diag_H[None, :] - 2.0 * c * G_HH)
            gain = np.where(q_new > 0.0, 1.0 / np.sqrt(q_new / Q2), -np.inf)
            np.fill_diagonal(gain, -np.inf)
            flat = int(np.argmax(gain))
            j_off, i_off = np.unravel_index(flat, gain.shape)
            if best is None or gain[j_off, i_off] > best[-1]:
                best = (r + int(i_off), r + int(j_off), c, float(q_new[j_off, i_off]), float(gain[j_off, i_off]))

        if best is None or best[-1] <= 1.0 + eta_sh:
            break

        i, j, c, Q2, _ = best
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
    rho = float(np.exp(log_rho)) if log_rho is not None and log_rho < 700 else float("inf")
    return E, E_inv, updates, rho, log_rho


def choose_unimodular_preprocessor(Z, mm_lwe, k3=0, mode="qrcp-maxvol-shear", eta_mv=1e-6, maxvol_exchanges=20, shear_updates=10, eta_sh=1e-4, shear_coeffs=DEFAULT_SHEAR_COEFFS, sigma=DEFAULT_SIGMA, sigma_epsilon=DEFAULT_SIGMA_EPSILON):
    n = Z.nrows()
    if Z.ncols() == 0 or mode == "none":
        E = identity_matrix(ZZ, n)
        return E, E, {"mode": "none", "maxvol_exchanges": 0, "shear_updates": 0, "rho": None, "log_rho": None}

    _, E_qr, order = qrcp_initialization(Z)
    if mode == "qrcp":
        return E_qr, E_qr.transpose(), {"mode": mode, "maxvol_exchanges": 0, "shear_updates": 0, "rho": None, "log_rho": None}

    _, E_mv, order, exchanges = maxvol_local_exchange(Z, order, eta_mv=eta_mv, max_exchanges=maxvol_exchanges)
    if mode == "qrcp-maxvol":
        return E_mv, E_mv.transpose(), {"mode": mode, "maxvol_exchanges": exchanges, "shear_updates": 0, "rho": None, "log_rho": None}

    if mode != "qrcp-maxvol-shear":
        raise ValueError("unknown preprocessing mode: %s" % mode)

    E, E_inv, updates, rho, log_rho = shear_search(
        Z,
        E_mv,
        mm_lwe=mm_lwe,
        order_ini=order,
        k3=k3,
        sigma=sigma,
        sigma_epsilon=sigma_epsilon,
        coeffs=tuple(shear_coeffs),
        eta_sh=eta_sh,
        max_updates=shear_updates,
    )
    return E, E_inv, {"mode": mode, "maxvol_exchanges": exchanges, "shear_updates": updates, "rho": rho, "log_rho": log_rho}


def horizontal_join(left, right):
    if left.nrows() != right.nrows():
        raise ValueError("row dimensions do not match")
    if left.ncols() == 0:
        return matrix(ZZ, right)
    if right.ncols() == 0:
        return matrix(ZZ, left)
    return block_matrix(ZZ, [[left, right]], subdivide=False)


def vertical_join(top, bottom):
    if top.ncols() != bottom.ncols():
        raise ValueError("column dimensions do not match")
    if top.nrows() == 0:
        return matrix(ZZ, bottom)
    if bottom.nrows() == 0:
        return matrix(ZZ, top)
    return block_matrix(ZZ, [[top], [bottom]], subdivide=False)


def first_rows(M, count):
    return M[:count, :] if count else zero_rows(M.ncols())


def tail_rows(M, start):
    return M[start:, :] if start < M.nrows() else zero_rows(M.ncols())


def row_vector_matrix(values, cols):
    if cols == 0:
        return matrix(ZZ, 1, 0)
    return matrix(ZZ, 1, cols, list(values))


def exact_row_reduction(H_ex):
    """Return G,D with G*H_ex = [D; 0], using Sage's integer echelon transform."""
    H_hnf, G = H_ex.echelon_form(transformation=True)
    s = H_ex.ncols()
    D = H_hnf[:s, :]
    zero_part = H_hnf[s:, :]
    if zero_part.nrows() and not zero_part.is_zero():
        raise ValueError("exact-hint matrix does not have full column rank")
    return G, D


def construct_mixed_reduced_basis(A, b, q, M, V, W, Y, ell_v, ell_w, ell_y, preprocess_mode="qrcp-maxvol-shear", maxvol_exchanges=20, shear_updates=10, shear_coeffs=DEFAULT_SHEAR_COEFFS, eta_mv=1e-6, eta_sh=1e-4, sigma=DEFAULT_SIGMA, sigma_epsilon=DEFAULT_SIGMA_EPSILON):
    """Algorithm 4: mixed-hint reduced basis after unimodular preprocessing.

    Dimensions follow the tex:
      A in Z^{n x m}, b in Z^{1 x m}
      M in Z^{k1 x k1}, V in Z^{n x k1}
      W in Z^{n x k2}, Y in Z^{n x k3}
    """
    A = matrix(ZZ, A)
    b = row_vector_matrix(b, A.ncols())
    M = matrix(ZZ, M)
    V = matrix(ZZ, V)
    W = matrix(ZZ, W)
    Y = matrix(ZZ, Y)

    n = A.nrows()
    m = A.ncols()
    k1 = M.nrows()
    k2 = W.ncols()
    k3 = Y.ncols()
    r = k2 + k3
    h = n - r
    s = k1 + k2
    g = n - k2

    if M.ncols() != k1 or V.dimensions() != (n, k1) or Y.nrows() != n:
        raise ValueError("inconsistent mixed-hint dimensions")
    if r > n:
        raise ValueError("k2 + k3 must not exceed n")

    Z = horizontal_join(W, Y)
    E, E_inv, info = choose_unimodular_preprocessor(
        Z,
        mm_lwe=m,
        k3=k3,
        mode=preprocess_mode,
        eta_mv=eta_mv,
        maxvol_exchanges=maxvol_exchanges,
        shear_updates=shear_updates,
        eta_sh=eta_sh,
        shear_coeffs=shear_coeffs,
        sigma=sigma,
        sigma_epsilon=sigma_epsilon,
    )

    EA = E * A
    EV = E * V
    EW = E * W
    EY = E * Y

    A_E = vertical_join(zero_matrix(ZZ, k1, m), vertical_join(first_rows(EA, r), tail_rows(EA, r)))
    H_ex = vertical_join(
        horizontal_join(M, zero_matrix(ZZ, k1, k2)),
        vertical_join(horizontal_join(first_rows(EV, r), first_rows(EW, r)), horizontal_join(tail_rows(EV, r), tail_rows(EW, r))),
    )
    C_E = vertical_join(
        horizontal_join(zero_matrix(ZZ, k1, k3), zero_matrix(ZZ, k1, h)),
        vertical_join(horizontal_join(first_rows(EY, r), zero_matrix(ZZ, r, h)), horizontal_join(tail_rows(EY, r), identity_matrix(ZZ, h))),
    )

    ell_ex = row_vector_matrix(list(ell_v) + list(ell_w), s)
    ell_tail = row_vector_matrix(list(ell_y) + [0] * h, g)

    G, D = exact_row_reduction(H_ex)
    GA = G * A_E
    GC = G * C_E
    GA_S = first_rows(GA, s)
    GA_G = tail_rows(GA, s)
    GC_S = first_rows(GC, s)
    GC_G = tail_rows(GC, s)

    D_inv = D.inverse()
    b_E = b - ell_ex * D_inv * GA_S
    c_E = ell_tail - ell_ex * D_inv * GC_S

    B_E = block_matrix(
        ZZ,
        [
            [q * identity_matrix(ZZ, m), zero_matrix(ZZ, m, g), zero_matrix(ZZ, m, 1)],
            [GA_G, GC_G, zero_matrix(ZZ, g, 1)],
            [b_E, c_E, ones_matrix(ZZ, 1, 1)],
        ],
        subdivide=False,
    )

    metadata = {
        **info,
        "sigma_squared": float(sigma ** 2),
        "sigma_epsilon_squared": float(sigma_epsilon ** 2),
        "n": n,
        "m": m,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "r": r,
        "h": h,
        "s": s,
        "g": g,
        "basis_rows": B_E.nrows(),
        "basis_cols": B_E.ncols(),
        "det_E": int(E.det()),
        "det_D_abs": int(abs(D.det())) if D.nrows() else 1,
    }
    return B_E, {"E": E, "E_inv": E_inv, "G": G, "D": D, "metadata": metadata}


def smoke_test():
    A = matrix(ZZ, [[2, 1, 0], [1, 3, 2], [0, 1, 1], [4, 2, 1], [1, 0, 2]])
    b = [1, 2, 3]
    q = 17
    M = matrix(ZZ, [[3]])
    V = matrix(ZZ, [[1], [0], [2], [1], [1]])
    W = matrix(ZZ, [[1], [2], [0], [1], [3]])
    Y = matrix(ZZ, [[0], [1], [1], [2], [1]])
    B, aux = construct_mixed_reduced_basis(
        A,
        b,
        q,
        M,
        V,
        W,
        Y,
        ell_v=[2],
        ell_w=[1],
        ell_y=[0],
        maxvol_exchanges=2,
        shear_updates=2,
    )
    return B, aux


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        started = time.time()
        B, aux = smoke_test()
        metadata = {k: (int(v) if isinstance(v, Integer) else v) for k, v in aux["metadata"].items()}
        print(json.dumps(metadata, sort_keys=True))
        print("basis_dimensions=%s" % (B.dimensions(),))
        print("seconds=%.3f" % (time.time() - started))


if __name__ == "__main__":
    main()
