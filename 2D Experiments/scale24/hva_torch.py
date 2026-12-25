"""
Optional torch backend for the hot loop of hubbard_sector.energy_and_grad (same algorithm, float64/complex128).
Used on a Kaggle GPU; validated against the numpy engine at random parameters before any run (run_scale24 gate).
"""
from __future__ import annotations

import numpy as np
import torch


class TorchHVA:
    def __init__(self, ENG, device=None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        c = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.complex128, device=self.dev)
        self.W = c(ENG["W"]); self.Wt = self.W.T.contiguous()
        self.h = c(ENG["h"]); self.ht = self.h.T.contiguous()
        self.wsum = torch.as_tensor(ENG["wsum"], dtype=torch.float64, device=self.dev)
        self.D = torch.as_tensor(ENG["D"], dtype=torch.float64, device=self.dev)
        self.F = c(ENG["F"]) if "F" in ENG else None
        self.c = c

    def hop_apply(self, X):
        return self.h @ X + X @ self.ht

    def hop_exp(self, X, theta):
        Y = self.Wt @ X @ self.W
        Y = Y * torch.exp(-1j * theta * self.wsum)
        return self.W @ Y @ self.Wt

    def ham(self, X, U, sandwich):
        if not sandwich:
            return self.hop_apply(X) + U * (self.D * X)
        F = self.F; Fd = F.conj().T
        Y = F @ X @ F.T
        Y = self.hop_apply(Y) + U * (self.D * Y)
        return Fd @ Y @ Fd.T

    def energy_and_grad(self, psi0, U, p, Ld, sandwich=False):
        """psi0: torch complex128 (n x n) on the device; p: numpy float array. Returns (float, numpy)."""
        psi = psi0; states = [psi]
        for l in range(Ld):
            psi = self.hop_exp(psi, float(p[2 * l])); states.append(psi)
            psi = torch.exp(-1j * float(p[2 * l + 1]) * self.D) * psi; states.append(psi)
        Hpsi = self.ham(psi, U, sandwich)
        E = float(torch.real(torch.vdot(psi.reshape(-1), Hpsi.reshape(-1))))
        chi = Hpsi; g = np.zeros(2 * Ld)
        for gi in range(2 * Ld - 1, -1, -1):
            pk = float(p[gi]); psik = states[gi + 1]
            if gi % 2 == 0:
                g[gi] = 2 * float(torch.imag(torch.vdot(chi.reshape(-1), self.hop_apply(psik).reshape(-1))))
                chi = self.hop_exp(chi, -pk)
            else:
                g[gi] = 2 * float(torch.imag(torch.vdot(chi.reshape(-1), (self.D * psik).reshape(-1))))
                chi = torch.exp(1j * pk * self.D) * chi
        return E, g
