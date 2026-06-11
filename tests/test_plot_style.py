"""Plot style helpers must handle arbitrary new method names (no KeyErrors)."""
from __future__ import annotations

from qft_vqe.plotting import (
    METHOD_COLORS,
    METHOD_MARKERS,
    method_style,
    ordered_methods,
)


def test_known_method_keeps_curated_style() -> None:
    color, marker = method_style("Standard")
    assert color == METHOD_COLORS["Standard"]
    assert marker == METHOD_MARKERS["Standard"]


def test_unknown_method_gets_deterministic_style() -> None:
    c1, m1 = method_style("Some-Future-Method")
    c2, m2 = method_style("Some-Future-Method")
    assert (c1, m1) == (c2, m2)
    assert c1.startswith("#") and len(c1) == 7
    # dict-style access must also work (legacy lookup sites)
    assert METHOD_COLORS["Another-Method"] == METHOD_COLORS["Another-Method"]
    assert METHOD_MARKERS["Another-Method"] in "osv^<>DPpXhd*H8"


def test_ordered_methods_keeps_standard_first_and_appends_new() -> None:
    present = ["FFT-Sandwich", "QFT-Sandwich", "Standard", "Hadamard-Before"]
    out = ordered_methods(present)
    assert out[0] == "Standard"
    assert set(out) == set(present)
    assert len(out) == len(set(out))
