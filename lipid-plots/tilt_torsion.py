"""
Tilt–torsion analysis
=====================
Correlate the headgroup alpha-torsion angle (O12–P–O13–C11)
with the P→N vector tilt relative to the membrane normal (Z-axis).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from numpy.linalg import norm
import MDAnalysis as mda


DEFAULT_TORSION_ATOMS: list[str] = ["O12", "P", "O13", "C11"]


# ──────────────────────────────────────────────
# Main analysis function
# ──────────────────────────────────────────────

def get_torsion_and_tilt(
    u,
    lipid_resname: str = "POPC",
    torsion_atoms: list[str] | None = None,
    p_atom: str = "P",
    n_atom: str = "N",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the alpha-torsion and P-N tilt for every lipid in the current frame.

    Parameters
    ----------
    u              : MDAnalysis Universe
    lipid_resname  : residue name
    torsion_atoms  : four atom names defining the dihedral (default O12–P–O13–C11)
    p_atom         : phosphorus atom name (default 'P')
    n_atom         : nitrogen atom name  (default 'N')

    Returns
    -------
    torsions : np.ndarray  — dihedral values in degrees (−180 to 180)
    tilts    : np.ndarray  — P-N tilt angles in degrees (0 to 90)
    """
    if torsion_atoms is None:
        torsion_atoms = DEFAULT_TORSION_ATOMS

    z_axis = np.array([0.0, 0.0, 1.0])
    residues = u.select_atoms(f"resname {lipid_resname}").residues
    print(f"[torsion] Analysing {len(residues)} lipids…")

    torsions: list[float] = []
    tilts: list[float] = []

    for res in residues:
        try:
            # ── alpha torsion ──────────────────────────────
            grp = []
            for name in torsion_atoms:
                ag = res.atoms.select_atoms(f"name {name}")
                if not len(ag):
                    raise ValueError(f"Missing torsion atom: {name}")
                grp.append(ag[0])
            tor_val = float(mda.core.groups.AtomGroup(grp).dihedral.value())

            # ── P-N tilt ───────────────────────────────────
            p_ag = res.atoms.select_atoms(f"name {p_atom}")
            n_ag = res.atoms.select_atoms(f"name {n_atom}")
            if not len(p_ag) or not len(n_ag):
                raise ValueError("Missing P or N atom.")

            pn = n_ag[0].position - p_ag[0].position
            pn_len = norm(pn)
            if pn_len == 0:
                raise ValueError("Zero-length P-N vector.")

            tilt = float(
                np.degrees(np.arccos(np.clip(np.dot(pn / pn_len, z_axis), -1.0, 1.0)))
            )
            # Map into [0, 90] — upper and lower leaflets share the same range
            if tilt > 90:
                tilt = 180.0 - tilt

            torsions.append(tor_val)
            tilts.append(tilt)

        except Exception:
            continue

    print(f"[torsion] Collected {len(torsions):,} data points.")
    return np.array(torsions), np.array(tilts)


# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────

def plot_tilt_torsion(
    torsions: np.ndarray,
    tilts: np.ndarray,
    lipid_resname: str = "POPC",
    output: str = "tilt_torsion.png",
    xlim: tuple[float, float] = (-180.0, 180.0),
    ylim: tuple[float, float] = (0.0, 90.0),
    gridsize: int = 40,
) -> None:
    """
    2-D hexbin density map of alpha-torsion vs. P-N tilt.

    Parameters
    ----------
    torsions / tilts : arrays from :func:`get_torsion_and_tilt`
    lipid_resname    : used in the title
    output           : PNG save path (300 dpi)
    xlim / ylim      : axis limits
    gridsize         : hexbin resolution
    """
    if not len(torsions):
        print("[torsion] No data to plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    hb = ax.hexbin(
        torsions, tilts,
        gridsize=gridsize, cmap="magma",
        mincnt=1, norm=LogNorm(),
    )
    fig.colorbar(hb, ax=ax, label="Density (log scale)")
    ax.set_xlabel(r"Headgroup Torsion $\alpha$ (deg)", fontsize=14)
    ax.set_ylabel(r"P-N Vector Tilt w.r.t. Normal (deg)", fontsize=14)
    ax.set_title(f"Tilt–Torsion Map — {lipid_resname}", fontsize=16)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    print(f"[torsion] Plot saved → {output}")
    plt.show()
