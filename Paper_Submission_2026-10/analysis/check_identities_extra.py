"""Numerical checks of statements (i) for the QFT and its inverse (dense), (ii), (iii) and (v) of Sec. II (the HPC repository's check_identities.py covers
(i) and (iv)). Dense state vectors, n = 3..7, random angles; writes identities_extra.json next to this file.

(ii)  U(theta) H^n |0> = U(theta + pi/2 on the first R_Y layer) |0>, for RealAmplitudes and for EfficientSU2
      (first gate per qubit R_Y, then R_Z), both with the forward ladder CNOT(1,2) first, L = 2.
(iii) H^n H_TFIM(h) H^n = H_Kitaev(Delta=1, mu=h).
(v)   U(theta)|->^n = Z_{n-1} Z_n U(sigma * theta)|+>^n for RealAmplitudes with L = 2, sigma flipping all first-layer
      angles, the last angle of the second layer and the last two angles of the final layer.
"""
import json, os
import numpy as np

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0]).astype(complex)
Hd = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def kron(ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def single(op, k, n):
    return kron([op if j == k else I2 for j in range(n)])


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], complex)


def rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


def cnot(c, t, n):
    P0 = np.diag([1, 0]).astype(complex); P1 = np.diag([0, 1]).astype(complex)
    return kron([P0 if j == c else I2 for j in range(n)]) + kron([P1 if j == c else (X if j == t else I2) for j in range(n)])


def ladder(n):
    U = np.eye(2 ** n, dtype=complex)
    for k in range(n - 1):
        U = cnot(k, k + 1, n) @ U
    return U


def layer(gate, angles):
    return kron([gate(a) for a in angles])


def real_amplitudes(theta, n, L=2):
    th = theta.reshape(L + 1, n); C = ladder(n); U = layer(ry, th[0])
    for l in range(1, L + 1):
        U = layer(ry, th[l]) @ C @ U
    return U


def efficient_su2(theta, n, L=2):
    th = theta.reshape(L + 1, 2, n); C = ladder(n)
    U = layer(rz, th[0, 1]) @ layer(ry, th[0, 0])
    for l in range(1, L + 1):
        U = layer(rz, th[l, 1]) @ layer(ry, th[l, 0]) @ C @ U
    return U


def ham(model, n, p, delta=1.0):
    H = np.zeros((2 ** n, 2 ** n), complex)
    for i in range(n - 1):
        if model == "TFIM":
            H -= single(Z, i, n) @ single(Z, i + 1, n)
        else:
            H -= 0.5 * (1 + delta) * single(X, i, n) @ single(X, i + 1, n) + 0.5 * (1 - delta) * single(Y, i, n) @ single(Y, i + 1, n)
    for i in range(n):
        H -= p * (single(X, i, n) if model == "TFIM" else single(Z, i, n))
    return H


def main():
    rng = np.random.default_rng(7); res = {}
    for n in range(3, 8):
        zero = np.zeros(2 ** n, complex); zero[0] = 1; Hn = kron([Hd] * n)
        plus = Hn @ zero; minus = kron([Z] * n) @ plus
        # (ii)
        th = rng.uniform(-np.pi, np.pi, 3 * n); sh = th.copy(); sh[:n] += np.pi / 2
        e_ra = np.abs(real_amplitudes(th, n) @ Hn @ zero - real_amplitudes(sh, n) @ zero).max()
        th2 = rng.uniform(-np.pi, np.pi, 6 * n); sh2 = th2.copy(); sh2[:n] += np.pi / 2       # first R_Y layer
        e_su = np.abs(efficient_su2(th2, n) @ Hn @ zero - efficient_su2(sh2, n) @ zero).max()
        # (iii)
        h = rng.uniform(0.2, 3); e_dual = np.abs(Hn @ ham("TFIM", n, h) @ Hn - ham("K", n, h, 1.0)).max()
        # (v)
        sig = np.ones(3 * n); sig[:n] = -1; sig[2 * n - 1] = -1; sig[3 * n - 2:] = -1
        lhs = real_amplitudes(th, n) @ minus
        rhs = single(Z, n - 2, n) @ single(Z, n - 1, n) @ real_amplitudes(sig * th, n) @ plus
        e_minus = np.abs(lhs - rhs).max()
        # (i) for the dense QFT and its inverse: both map |0..0> to |+..+>
        N = 2 ** n; F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
        e_qft = max(np.abs(F @ zero - plus).max(), np.abs(F.conj().T @ zero - plus).max())
        # ladder fixes |0..0> and |+..+>
        C = ladder(n); e_fix = max(np.abs(C @ zero - zero).max(), np.abs(C @ plus - plus).max())
        res[n] = dict(i_qft_and_inverse=float(e_qft), ii_realamplitudes=float(e_ra), ii_efficientsu2=float(e_su), iii_duality=float(e_dual),
                      v_minus_identity=float(e_minus), ladder_fixes_references=float(e_fix))
        print(n, {k: f"{v:.1e}" for k, v in res[n].items()})
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "identities_extra.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
