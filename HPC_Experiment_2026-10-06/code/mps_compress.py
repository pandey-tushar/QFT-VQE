"""MPS simulation of RealAmplitudes with L layers, with optional compression.

Compression is applied after every CNOT-ladder layer (the only place bond dimensions grow;
each ladder is a bond-2 MPO, so the exact bond dimension is 2^L).

Techniques
  exact    no truncation (bond dimension 2^L)
  svd      optimal truncation of every bond to at most `chi` singular values (sequential
           sweep; equivalent to canonical-form SVD truncation)
  cutoff   adaptive: discard the smallest singular values whose total weight (relative to
           the norm) is below `eps`; bond dimension varies per bond, capped at `chi`
  fit      (accuracy benchmark only, no gradients) svd result refined by `sweeps` sweeps of
           variational fitting that maximise the overlap with the uncompressed layer state

Gradients (techniques exact/svd/cutoff): reverse-mode autodiff with the truncation
projectors held fixed ("frozen projectors"). Without truncation this is exact; with
truncation it neglects the change of the kept subspace with the angles, an error that
vanishes with the discarded weight. validate_compress.py measures it.
"""
import numpy as np
import autograd.numpy as anp
from autograd import value_and_grad
from autograd.tracer import getval

from common import pauli_terms

_I = np.eye(2)
_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
_Yr = np.array([[0.0, -1.0], [1.0, 0.0]])   # Y = i*Yr, so Y(x)Y = -Yr(x)Yr
_HAD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def _lenv(Lm, A, B):
    """sum_{a,b,s} L[a,b] A[a,s,r] B[b,s,q] -> [r,q]"""
    return np.tensordot(np.tensordot(Lm, A, axes=(0, 0)), B, axes=([0, 1], [0, 1]))


def _renv(A, Rm, B):
    """sum_{s,r,q} A[a,s,r] R[r,q] B[b,s,q] -> [a,b]"""
    return np.tensordot(np.tensordot(A, Rm, axes=(2, 0)), B, axes=([1, 2], [1, 2]))


def _henv(E, A, W, B):
    """sum E[a,D,b] A[a,s,r] W[D,t,s,E'] B[b,t,q] -> [r,E',q]"""
    T = np.tensordot(E, A, axes=(0, 0))                    # D b s r
    T = np.tensordot(T, W, axes=([0, 2], [0, 2]))          # b r t E'
    return np.tensordot(T, B, axes=([0, 2], [0, 1]))       # r E' q


def n_params(n, L):
    return (L + 1) * n


def cascade_mpo(n):
    W = np.zeros((2, 2, 2, 2))
    for p in range(2):
        for x in range(2):
            y = p ^ x
            W[p, y, x, y] = 1.0
    return [W[0:1]] + [W] * (n - 2) + [W.sum(axis=3, keepdims=True)]


def ham_mpo(model, n, param, delta):
    two, one = [], []
    for c, f in pauli_terms(model, 2, param, delta):
        if len(f) == 2:
            p = f[0][0]
            two.append((-c, _Yr, _Yr) if p == "Y" else (c, {"X": _X, "Z": _Z}[p], {"X": _X, "Z": _Z}[p]))
        elif f[0][1] == 0:
            one.append((c, {"X": _X, "Z": _Z}[f[0][0]]))
    D = len(two) + 2
    M = np.zeros((D, 2, 2, D))
    M[0, :, :, 0] = _I
    M[D - 1, :, :, D - 1] = _I
    for a, (c, Lo, Ro) in enumerate(two, start=1):
        M[0, :, :, a] = c * Lo
        M[a, :, :, D - 1] = Ro
    for c, O in one:
        M[0, :, :, D - 1] += c * O
    return [M[0:1]] + [M] * (n - 2) + [M[:, :, :, D - 1:D]]


def _ry(t):
    c, s = anp.cos(t / 2.0), anp.sin(t / 2.0)
    return anp.stack([anp.stack([c, -s]), anp.stack([s, c])])


# ------------------------------------------------------------------ truncation
def _sqrt_factor(G, rtol=1e-14):
    w, Q = np.linalg.eigh(0.5 * (G + G.T))
    keep = w > rtol * max(w.max(), 1e-300)
    return Q[:, keep] * np.sqrt(w[keep])


def truncation_projectors(a, chi=None, eps=None):
    """Sequential optimal truncation of a (real, unnormalised) MPS given as numpy tensors.

    Returns {bond k: (P_L, P_R)} to insert on bond k (between sites k and k+1), and the
    list of relative discarded weights. Bonds that need no truncation are skipped.
    """
    n = len(a)
    GR = [None] * n                       # GR[k]: Gram of sites k+1..n-1 on bond k
    G = np.ones((1, 1))
    for k in range(n - 1, 0, -1):
        G = _renv(a[k], G, a[k])
        GR[k - 1] = G
    norm2 = float(_renv(a[0], GR[0], a[0])[0, 0])
    proj, disc = {}, []
    GL = np.ones((1, 1))
    cur = a[0]
    for k in range(n - 1):
        GLk = _lenv(GL, cur, cur)
        D = GLk.shape[0]
        X, Y = _sqrt_factor(GLk), _sqrt_factor(GR[k])
        U, S, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
        w = S ** 2 / max(norm2, 1e-300)
        keep = int((S > 1e-14 * S[0]).sum())
        if eps is not None:
            tail = np.cumsum(w[::-1])[::-1]          # tail[i] = weight of S[i:]
            keep = min(keep, max(1, int((tail > eps).sum())))   # discarded weight <= eps
        if chi is not None:
            keep = min(keep, chi)
        keep = max(keep, 1)
        if keep >= D and keep == len(S) and X.shape[1] == D and Y.shape[1] == D:
            GL = GLk
            nxt = a[k + 1]
            disc.append(0.0)
        else:
            Sk = S[:keep]
            PL = Y @ Vt[:keep].T / np.sqrt(Sk)
            PR = (U[:, :keep] / np.sqrt(Sk)).T @ X.T
            proj[k] = (PL, PR)
            disc.append(float(w[keep:].sum()))
            GL = PL.T @ GLk @ PL
            nxt = np.einsum("cb,bsr->csr", PR, a[k + 1])
        if k + 1 < n - 1:
            cur = nxt
    return proj, disc


def _variational_fit(target, init, sweeps=2):
    """Maximise <phi|target> over MPS phi with the bond dimensions of `init` (numpy)."""
    n = len(target)
    phi = [t.copy() for t in init]
    # right-canonicalise phi (QR from the right), centre at site 0
    for k in range(n - 1, 0, -1):
        l, s, r = phi[k].shape
        Q, R = np.linalg.qr(phi[k].reshape(l, s * r).T)
        phi[k] = Q.T.reshape(-1, s, r)
        phi[k - 1] = np.einsum("lsa,ba->lsb", phi[k - 1], R)
    # environments E[k]: overlap of phi (bra) and target (ket) on bond k
    R_env = [None] * n
    E = np.ones((1, 1))
    for k in range(n - 1, 0, -1):
        E = np.einsum("asr,rq,bsq->ab", target[k], E, phi[k], optimize=True)
        R_env[k - 1] = E
    R_env[n - 1] = np.ones((1, 1))
    for _ in range(sweeps):
        Lenv = np.ones((1, 1))
        L_env = [None] * n
        for k in range(n):                        # left-to-right
            L_env[k] = Lenv
            new = np.einsum("ab,asr,rq->bsq", Lenv, target[k], R_env[k], optimize=True)
            if k < n - 1:
                l, s, r = new.shape
                Q, R = np.linalg.qr(new.reshape(l * s, r))
                phi[k] = Q.reshape(l, s, -1)
                phi[k + 1] = np.einsum("ab,bsr->asr", R, phi[k + 1])
                Lenv = np.einsum("ab,asr,bsq->rq", Lenv, target[k], phi[k], optimize=True)
            else:
                phi[k] = new
        Renv = np.ones((1, 1))
        for k in range(n - 1, -1, -1):            # right-to-left
            new = np.einsum("ab,asr,rq->bsq", L_env[k], target[k], Renv, optimize=True)
            if k > 0:
                l, s, r = new.shape
                Q, R = np.linalg.qr(new.reshape(l, s * r).T)
                phi[k] = Q.T.reshape(-1, s, r)
                phi[k - 1] = np.einsum("lsa,ba->lsb", phi[k - 1], R)
                Renv = np.einsum("asr,rq,bsq->ab", target[k], Renv, phi[k], optimize=True)
                R_env[k - 1] = Renv
            else:
                phi[k] = new
    return phi


# ------------------------------------------------------------------ simulator
class CompressedAnsatz:
    def __init__(self, model, n, param, delta, L, hadamard_start, method="exact",
                 chi=None, eps=None, fit_sweeps=2):
        self.n, self.L, self.had = n, L, hadamard_start
        self.method, self.chi, self.eps, self.fit_sweeps = method, chi, eps, fit_sweeps
        self.cascade = cascade_mpo(n)
        self.ham = ham_mpo(model, n, param, delta)
        self.stats = {}
        self.value_and_grad = value_and_grad(self.energy)

    def state(self, theta):
        n = self.n
        site0 = _HAD[:, 0] if self.had else np.array([1.0, 0.0])
        A = [anp.reshape(anp.array(site0), (1, 2, 1)) for _ in range(n)]
        idx, disc, maxbond = 0, [], 1
        for layer in range(self.L + 1):
            A = [anp.einsum("ps,lsr->lpr", _ry(theta[idx + k]), A[k]) for k in range(n)]
            idx += n
            if layer == self.L:
                break
            new = []
            for k in range(n):
                T = anp.einsum("ayxb,lxr->layrb", self.cascade[k], A[k])
                s = T.shape
                new.append(anp.reshape(T, (s[0] * s[1], 2, s[3] * s[4])))
            A = new
            if self.method in ("svd", "cutoff", "fit"):
                vals = [np.asarray(getval(t)) for t in A]
                proj, d = truncation_projectors(vals, chi=self.chi,
                                                eps=self.eps if self.method == "cutoff" else None)
                for k, (PL, PR) in proj.items():
                    A[k] = anp.einsum("lsa,ac->lsc", A[k], PL)
                    A[k + 1] = anp.einsum("cb,bsr->csr", PR, A[k + 1])
                if self.method == "fit" and proj:
                    A = _variational_fit(vals, [np.asarray(getval(t)) for t in A], self.fit_sweeps)
                disc.append(float(np.sum(d)))
            maxbond = max(maxbond, max(t.shape[2] for t in A[:-1]))
        self.stats = {"discarded_weight": float(np.sum(disc)) if disc else 0.0, "max_bond": maxbond}
        return A

    # -------------------------------------------------- adjoint gradient (numpy only)
    def _compress(self, A, chi):
        # exact: lossless rank reduction only (drops numerically zero singular values),
        # which keeps the backward state H|psi> from doubling its bond at every layer
        if self.method == "exact":
            chi = None
        proj, d = truncation_projectors(A, chi=chi, eps=self.eps if self.method == "cutoff" else None)
        A = list(A)
        for k, (PL, PR) in proj.items():
            A[k] = np.einsum("lsa,ac->lsc", A[k], PL)
            A[k + 1] = np.einsum("cb,bsr->csr", PR, A[k + 1])
        self._disc += float(np.sum(d))
        return A

    def _apply_mpo(self, Ws, A, transpose=False):
        out = []
        for W, a in zip(Ws, A):
            if transpose:
                W = W.transpose(0, 2, 1, 3)
            T = np.einsum("ayxb,lxr->layrb", W, a)
            s = T.shape
            out.append(T.reshape(s[0] * s[1], s[2], s[3] * s[4]))
        return out

    @staticmethod
    def _ry_np(t):
        c, s = np.cos(t / 2.0), np.sin(t / 2.0)
        return np.array([[c, -s], [s, c]])

    @staticmethod
    def _dry_np(t):
        c, s = np.cos(t / 2.0), np.sin(t / 2.0)
        return 0.5 * np.array([[-s, -c], [c, -s]])

    def value_and_grad_adjoint(self, theta, chi_back=None):
        """Energy of the compressed state and the adjoint estimate of the gradient of the
        circuit energy: forward states and the backward state H|psi> are each compressed
        with the same technique (bond cap chi_back, default chi)."""
        theta = np.asarray(theta, dtype=float)
        n, L = self.n, self.L
        chi_b = chi_back if chi_back is not None else self.chi
        self._disc = 0.0
        site0 = _HAD[:, 0] if self.had else np.array([1.0, 0.0])
        F = [site0.reshape(1, 2, 1).copy() for _ in range(n)]
        pre, idx = [], 0
        for layer in range(L + 1):
            pre.append(F)
            F = [np.einsum("ps,lsr->lpr", self._ry_np(theta[idx + k]), F[k]) for k in range(n)]
            idx += n
            if layer < L:
                F = self._compress(self._apply_mpo(self.cascade, F), self.chi)
        psi = F
        E_env = np.ones((1, 1, 1)); N_env = np.ones((1, 1))
        for k in range(n):
            E_env = _henv(E_env, psi[k], self.ham[k], psi[k])
            N_env = _lenv(N_env, psi[k], psi[k])
        Nn = float(N_env[0, 0]); E = float(E_env[0, 0, 0]) / Nn
        # backward state b_L = H psi, then b_l = C^T R_{l+1}^T b_{l+1}
        b = []
        for W, a in zip(self.ham, psi):
            T = np.einsum("DtsE,lsr->lDtrE", W, a)
            s = T.shape
            b.append(T.reshape(s[0] * s[1], s[2], s[3] * s[4]))
        b = self._compress(b, chi_b)
        grad = np.zeros_like(theta)
        for layer in range(L, -1, -1):
            off = layer * n
            Fp = pre[layer]
            G = [np.einsum("ps,lsr->lpr", self._ry_np(theta[off + k]), Fp[k]) for k in range(n)]
            # left/right overlap environments between b (bra) and G (ket)
            Lenv = [np.ones((1, 1))]
            for k in range(n - 1):
                Lenv.append(_lenv(Lenv[-1], G[k], b[k]))
            Renv = np.ones((1, 1))
            for k in range(n - 1, -1, -1):
                Gd = np.einsum("ps,lsr->lpr", self._dry_np(theta[off + k]), Fp[k])
                grad[off + k] = 2.0 * float(np.sum(_lenv(Lenv[k], Gd, b[k]) * Renv)) / Nn
                Renv = _renv(G[k], Renv, b[k])
            if layer > 0:
                b = [np.einsum("ps,lsr->lpr", self._ry_np(-theta[off + k]), b[k]) for k in range(n)]
                b = self._compress(self._apply_mpo(self.cascade, b, transpose=True), chi_b)
        self.stats = {"discarded_weight_total": self._disc}
        return E, grad

    def energy(self, theta):
        A = self.state(theta)
        E = anp.ones((1, 1, 1))
        N = anp.ones((1, 1))
        for k in range(self.n):
            T1 = anp.einsum("aDb,asr->Dbsr", E, A[k])
            T2 = anp.einsum("Dbsr,DtsE->brtE", T1, self.ham[k])
            E = anp.einsum("brtE,btq->rEq", T2, A[k])
            N1 = anp.einsum("ab,asr->bsr", N, A[k])
            N = anp.einsum("bsr,bsq->rq", N1, A[k])
        return E[0, 0, 0] / N[0, 0]
