# -*- coding: utf-8 -*-
"""Direct visualisations: the Hamiltonians themselves, and the basis assignment."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, sys, json
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
sys.path.insert(0, "/tmp/qftmb/work"); sys.path.insert(0, "/tmp/qftmb/repo")
import pauli as P, commutation as CM, sine as S, transforms as T
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS
OUT = "/tmp/qftmb/repo/Measurement_Basis_Analysis_2026-09-22/figures"
plt.rcParams.update({"font.size": 8, "figure.dpi": 160, "savefig.bbox": "tight"})
def save(f, n): f.savefig(f"{OUT}/{n}.pdf"); f.savefig(f"{OUT}/{n}.png"); plt.close(f); print(" wrote", n)
MODELS = CM.MODELS; HP = CM.HP
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": "TFIM ($h$=3)"}
# I X Y Z  ->  0 1 2 3
PCOL = ListedColormap(["#f2f2f2", "#1f77b4", "#ff7f0e", "#2ca02c"])
PNORM = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4)
IDX = {"I": 0, "X": 1, "Y": 2, "Z": 3}
LEG = [Patch(facecolor="#f2f2f2", edgecolor="k", lw=.4, label="$I$ (not acted on)"),
       Patch(facecolor="#1f77b4", label="$X$"), Patch(facecolor="#ff7f0e", label="$Y$"),
       Patch(facecolor="#2ca02c", label="$Z$")]

def grid(strings):
    return np.array([[IDX[c] for c in s] for s in strings])

def fmat(name, n):
    if name == "none":  return np.eye(2 ** n, dtype=complex)
    if name == "sine":  return S.gaussian_matrix(S.dst_matrix(n).astype(complex), n)
    if name == "FFFT":  return S.gaussian_matrix(S.dft_matrix(n), n)
    return T.transform_matrix(name, n)

def terms_of(model, n, tname):
    terms = HAMILTONIAN_BUILDERS[model](n, **HP[model])
    if tname == "none":
        return [s for s, _ in terms], [c for _, c in terms]
    H = P.dense_from_terms(terms, n); F = fmat(tname, n)
    dec, _ = P.pauli_decompose(F.conj().T @ H @ F, tol=1e-9)
    return [s for s, _ in dec], [float(np.real(c)) for _, c in dec]

# ================= D1: the Hamiltonian, before and after ==================
n = 6
fig, axes = plt.subplots(1, 4, figsize=(11.0, 4.2),
                         gridspec_kw={"width_ratios": [1, 1, 3.2, 1]})
for ax, tname, title in zip(axes, ["none", "sine", "QFT", "FFFT"],
        ["no transform\n10 terms, 2 settings", "after sine transform\n6 terms, 1 setting",
         "after QFT\n904 terms, 63 settings", "after FFFT\n50 terms, 28 settings"]):
    ss, cc = terms_of("TightBinding", n, tname)
    o = np.argsort(-np.abs(cc))
    G = grid([ss[i] for i in o])
    ax.imshow(G, cmap=PCOL, norm=PNORM, aspect="auto", interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(n)); ax.set_xticklabels([f"q{i}" for i in range(n)], fontsize=6.5)
    ax.set_ylabel("Pauli term" if tname == "none" else "")
    if len(ss) <= 12:
        ax.set_yticks(range(len(ss))); ax.set_yticklabels([ss[i] for i in o], fontsize=6, family="monospace")
    else:
        ax.set_yticks([])
fig.legend(handles=LEG, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("The TightBinding Hamiltonian itself ($n=6$): each row is one Pauli term, "
             "each column one qubit", fontsize=9.5, fontweight="bold")
fig.tight_layout(rect=[0, 0.03, 1, 0.94])
save(fig, "D1_hamiltonian_structure")

# ================= D2: which qubit in which basis =========================
fig, axes = plt.subplots(1, 5, figsize=(11.0, 2.5))
for ax, m in zip(axes, MODELS):
    ss, _ = terms_of(m, n, "none")
    groups = P.group_terms(ss, P.qubit_wise_commute)
    bases = [P.group_basis(ss, g) for g in groups]
    G = np.array([[IDX[b] if b != "." else 0 for b in bs] for bs in bases])
    ax.imshow(G, cmap=PCOL, norm=PNORM, aspect="auto", interpolation="nearest")
    for r, bs in enumerate(bases):
        for c, b in enumerate(bs):
            ax.text(c, r, b, ha="center", va="center", fontsize=7,
                    color="white" if b in "XYZ" else "black")
    ax.set_title(f"{SHORT[m]}\n{len(ss)} terms $\\to$ {len(groups)} settings", fontsize=8)
    ax.set_xticks(range(n)); ax.set_xticklabels([f"q{i}" for i in range(n)], fontsize=6.5)
    ax.set_yticks(range(len(bases)))
    ax.set_yticklabels([f"setting {i+1}" for i in range(len(bases))], fontsize=7)
fig.suptitle("Which qubit is measured in which basis ($n=6$, no transform)",
             fontsize=9.5, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.90])
save(fig, "D2_basis_assignment")

# ================= D3: commutation matrices, all models ===================
fig, axes = plt.subplots(2, 5, figsize=(11.0, 4.8))
for col, m in enumerate(MODELS):
    ss, _ = terms_of(m, 4, "none")
    st, comm, qwc = CM.analyse(ss)
    for row, (M, lab) in enumerate([(comm, "commute"), (qwc, "same setting")]):
        ax = axes[row, col]
        ax.imshow(M, cmap=ListedColormap(["#b2182b", "#1a9850"]), vmin=0, vmax=1,
                  interpolation="nearest")
        npair = len(ss) * (len(ss) - 1) // 2
        ngood = int((M.sum() - len(ss)) // 2)
        ax.set_title((f"{SHORT[m]}\n" if row == 0 else "") + f"{lab}: {ngood}/{npair}", fontsize=7.5)
        ax.set_xticks(range(len(ss))); ax.set_yticks(range(len(ss)))
        ax.set_xticklabels(ss, rotation=90, fontsize=5, family="monospace")
        ax.set_yticklabels(ss, fontsize=5, family="monospace")
fig.suptitle("Commutation structure of every model ($n=4$, no transform).  "
             "Green = compatible, red = conflict", fontsize=9.5, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.subplots_adjust(hspace=0.75)
save(fig, "D3_commutation_all_models")

# ================= D4: Pauli letter budget per qubit ======================
fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.7), sharey=True)
for ax, tname, title in zip(axes, ["none", "sine", "FFFT", "QFT"],
                            ["no transform", "sine transform", "FFFT", "QFT"]):
    ss, cc = terms_of("TightBinding", n, tname)
    counts = np.zeros((3, n))
    for s in ss:
        for q, ch in enumerate(s):
            if ch != "I": counts[IDX[ch] - 1, q] += 1
    tot = counts.sum(axis=0); tot[tot == 0] = 1
    bot = np.zeros(n)
    for k, (lab, col) in enumerate(zip("XYZ", ["#1f77b4", "#ff7f0e", "#2ca02c"])):
        ax.bar(range(n), counts[k] / tot, bottom=bot, color=col, label=f"${lab}$")
        bot += counts[k] / tot
    ax.set_title(f"{title}\n{len(ss)} terms", fontsize=8)
    ax.set_xticks(range(n)); ax.set_xticklabels([f"q{i}" for i in range(n)], fontsize=6.5)
axes[0].set_ylabel("share of non-identity letters"); axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Which Pauli letters each qubit is asked for (TightBinding, $n=6$)",
             fontsize=9.5, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.90])
save(fig, "D4_letter_budget")
print("visualisation figures done")
