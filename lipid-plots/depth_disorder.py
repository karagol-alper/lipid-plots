"""
Depth–disorder analysis
=======================
Correlate each lipid's Z-position relative to the membrane centre (depth)
with the average C-C bond order parameter S_CC along one acyl chain.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from numpy.linalg import norm


# Default sn-2 chain for POPC (CHARMM36 naming)
DEFAULT_TAIL_ATOMS: list[str] = [
    "C22", "C23", "C24", "C25", "C26", "C27", "C28", "C29",
    "C210", "C211", "C212", "C213", "C214", "C215", "C216",
]


# ──────────────────────────────────────────────
# Main analysis function
# ──────────────────────────────────────────────

def calculate_depth_disorder(
    u,
    lipid_resname: str = "POPC",
    headgroup_atom: str = "P",
    tail_atoms: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate Z-depth and average S_CC for every lipid in the current frame.

    Parameters
    ----------
    u              : MDAnalysis Universe (positioned at the desired frame)
    lipid_resname  : residue name of the lipid
    headgroup_atom : atom used to determine Z-depth (usually 'P')
    tail_atoms     : ordered list of carbon names along the tail.
                     Defaults to the CHARMM36 sn-2 chain of POPC.

    Returns
    -------
    depths : np.ndarray  — Z-positions relative to the bilayer centre (Å)
    orders : np.ndarray  — mean S_CC values per lipid
    """
    if tail_atoms is None:
        tail_atoms = DEFAULT_TAIL_ATOMS

    z_axis = np.array([0.0, 0.0, 1.0])

    all_heads = u.select_atoms(f"resname {lipid_resname} and name {headgroup_atom}")
    if not len(all_heads):
        print(
            f"[disorder] WARNING: no atoms found for "
            f"'resname {lipid_resname} and name {headgroup_atom}'"
        )
        return np.array([]), np.array([])

    mem_z = all_heads.center_of_mass()[2]
    residues = u.select_atoms(f"resname {lipid_resname}").residues
    print(
        f"[disorder] {len(residues)} lipids | "
        f"membrane centre Z = {mem_z:.2f} Å"
    )

    depths: list[float] = []
    orders: list[float] = []

    for res in residues:
        try:
            p_ag = res.atoms.select_atoms(f"name {headgroup_atom}")
            if not len(p_ag):
                continue
            z_rel = float(p_ag[0].position[2]) - mem_z

            tail_pos = []
            for name in tail_atoms:
                ag = res.atoms.select_atoms(f"name {name}")
                if not len(ag):
                    raise ValueError(f"Missing tail atom: {name}")
                tail_pos.append(ag[0].position)

            s_vals: list[float] = []
            for i in range(len(tail_pos) - 1):
                bv = tail_pos[i + 1] - tail_pos[i]
                bn = bv / norm(bv)
                cos_t = float(np.dot(bn, z_axis))
                s_vals.append(0.5 * (3.0 * cos_t**2 - 1.0))

            depths.append(z_rel)
            orders.append(float(np.mean(s_vals)))

        except Exception:
            continue

    return np.array(depths), np.array(orders)


# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────

def plot_depth_disorder(
    depths: np.ndarray,
    orders: np.ndarray,
    lipid_resname: str = "POPC",
    output: str = "depth_disorder.png",
    ylim: tuple[float, float] = (-0.5, 1.0),
    gridsize: int = 40,
) -> None:
    """
    2-D hexbin density plot of Z-depth vs. *S*_CC.

    Parameters
    ----------
    depths / orders : arrays from :func:`calculate_depth_disorder`
    lipid_resname   : used in the title
    output          : PNG save path (300 dpi)
    ylim            : y-axis (S_CC) limits
    gridsize        : hexbin resolution
    """
    if not len(depths):
        print("[disorder] No data to plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    hb = ax.hexbin(
        depths, orders,
        gridsize=gridsize, cmap="inferno",
        mincnt=1, norm=LogNorm(),
    )
    fig.colorbar(hb, ax=ax, label="Density (log scale)")

    ax.axvline(0,  color="white", ls="--", lw=1.0, alpha=0.6, label="Bilayer centre")
    ax.axhline(0,  color="cyan",  ls=":",  lw=1.0, alpha=0.6, label="Isotropic (S=0)")
    ax.axhline(1,  color="lime",  ls=":",  lw=1.0, alpha=0.6, label="Perfect order (S=1)")

    ax.set_xlabel(r"Depth — Z relative to centre [$\AA$]", fontsize=14)
    ax.set_ylabel(r"Tail Order Parameter $S_\mathrm{CC}$", fontsize=14)
    ax.set_title(f"Depth–Disorder Plot — {lipid_resname}", fontsize=16)
    ax.set_ylim(*ylim)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    print(f"[disorder] Plot saved → {output}")
    plt.show()
