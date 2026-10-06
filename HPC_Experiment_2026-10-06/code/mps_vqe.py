"""Exact MPS simulation of the RealAmplitudes (linear CNOT) ansatz, with gradients.

Why this is exact (no truncation): the linear CNOT ladder CNOT(0,1)CNOT(1,2)... maps
|x_0 ... x_{n-1}> to |y_0 ... y_{n-1}> with y_k = x_0 xor ... xor x_k (a running parity),
which is a matrix product operator of bond dimension 2. RY and Hadamard layers act on
single sites. After L entangling layers the state is an MPS of bond dimension 2^L
(= 4 for L = 2), stored exactly. All tensors are real.

The energy <psi|H|psi> is contracted with a Hamiltonian MPO, and the gradient is
obtained by reverse-mode automatic differentiation (autograd), so it is exact.
"""
import autograd.numpy as anp
import numpy as np
from autograd import value_and_grad

from common import N_LAYERS, pauli_terms

_I = np.eye(2)
_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
_YY_REAL = None  # Y (x) Y is real: Y = i*Yr with Yr = [[0,-1],[1,0]], so YY = -Yr (x) Yr
_Yr = np.array([[0.0, -1.0], [1.0, 0.0]])
_HAD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def _cascade_mpo(n):
    """Bond-2 MPO tensors W[p_in, y, x, p_out] for the linear CNOT ladder."""
    W = np.zeros((2, 2, 2, 2))
    for p in range(2):
        for x in range(2):
            y = p ^ x
            W[p, y, x, y] = 1.0
    first = W[0:1]                                   # incoming parity is 0
    last = W.sum(axis=3, keepdims=True)              # outgoing parity is discarded
    return [first] + [W] * (n - 2) + [last]


def _ham_mpo(model, n, param, delta):
    """Hamiltonian MPO (all real). Returns list of tensors M[a, s', s, b]."""
    two_site = []   # (coefficient, left operator, right operator)
    one_site = []
    for c, factors in pauli_terms(model, 2, param, delta):   # read the coefficients
        if len(factors) == 2:
            p = factors[0][0]
            if p == "Y":   # Y_i Y_j = (iYr)(iYr) = -Yr Yr
                two_site.append((-c, _Yr, _Yr))
            else:
                two_site.append((c, {"X": _X, "Z": _Z}[p], {"X": _X, "Z": _Z}[p]))
        elif factors[0][1] == 0:
            one_site.append((c, {"X": _X, "Z": _Z}[factors[0][0]]))
    k = len(two_site)
    D = k + 2
    M = np.zeros((D, 2, 2, D))
    M[0, :, :, 0] = _I
    M[D - 1, :, :, D - 1] = _I
    for a, (c, L, R) in enumerate(two_site, start=1):
        M[0, :, :, a] = c * L
        M[a, :, :, D - 1] = R
    for c, O in one_site:
        M[0, :, :, D - 1] += c * O
    return [M[0:1]] + [M] * (n - 2) + [M[:, :, :, D - 1:D]]


def _ry(theta):
    c, s = anp.cos(theta / 2.0), anp.sin(theta / 2.0)
    return anp.stack([anp.stack([c, -s]), anp.stack([s, c])])


class MPSAnsatzEnergy:
    """E(theta) for RealAmplitudes(n, N_LAYERS, linear) on |0..0> or Hadamard start."""

    def __init__(self, model, n, param, delta, hadamard_start):
        self.n = n
        self.hadamard_start = hadamard_start
        self.cascade = _cascade_mpo(n)
        self.ham = _ham_mpo(model, n, param, delta)
        self.value_and_grad = value_and_grad(self.energy)

    def state(self, theta):
        n = self.n
        site0 = _HAD[:, 0] if self.hadamard_start else np.array([1.0, 0.0])
        A = [anp.reshape(anp.array(site0), (1, 2, 1)) for _ in range(n)]
        idx = 0
        for layer in range(N_LAYERS + 1):
            A = [anp.einsum("ps,lsr->lpr", _ry(theta[idx + k]), A[k]) for k in range(n)]
            idx += n
            if layer < N_LAYERS:
                new = []
                for k in range(n):
                    W = self.cascade[k]
                    T = anp.einsum("ayxb,lxr->layrb", W, A[k])
                    s = T.shape
                    new.append(anp.reshape(T, (s[0] * s[1], 2, s[3] * s[4])))
                A = new
        return A

    def energy(self, theta):
        A = self.state(theta)
        E = anp.ones((1, 1, 1))
        for k in range(self.n):
            E = anp.einsum("aDb,asr,DtsE,btq->rEq", E, A[k], self.ham[k], A[k])
        return E[0, 0, 0]
