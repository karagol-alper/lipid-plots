"""
Packing-defect analysis
=======================
Compute the local Voronoi area per lipid (Å²) and the inter-chain splay
angle (°) for one leaflet of a bilayer, then visualise the 2-D distribution.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import Voronoi
from numpy.linalg import norm

from .utils import polygon_area


# ──────────────────────────────────────────────
# Internal helper
# ──────────────────────────────────────────────

def _atom_pos(residue, atom_name: str):
    """Return position of the first matching atom, or None."""
    ag = residue.atoms.select_atoms(f"name {atom_name}")
    return ag[0].position if len(ag) else None


def calculate_splay_angle(
    residue,
    c1_start: str,
    c1_end: str,
    c2_start: str,
    c2_end: str,
) -> float | None:
    """
    Angle between the two acyl-chain direction vectors for one lipid residue.

    Parameters
    ----------
    residue    : MDAnalysis Residue
    c1_start / c1_end : atom names defining the sn-1 chain vector
    c2_start / c2_end : atom names defining the sn-2 chain vector

    Returns
    -------
    Angle in degrees, or None if any atom is missing.
    """
    p1s = _atom_pos(residue, c1_start)
    p1e = _atom_pos(residue, c1_end)
    p2s = _atom_pos(residue, c2_start)
    p2e = _atom_pos(residue, c2_end)

    if any(v is None for v in (p1s, p1e, p2s, p2e)):
        return None

    v1, v2 = p1e - p1s, p2e - p2s
    n1, n2 = norm(v1), norm(v2)
    if n1 == 0 or n2 == 0:
        return None

    dot = np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


# ──────────────────────────────────────────────
# Main analysis function
# ──────────────────────────────────────────────

def analyze_packing_defects(
    u,
    lipid_resname: str = "POPC",
    voronoi_atom: str = "P",
    chain1_start: str = "C22",
    chain1_end: str = "C29",
    chain2_start: str = "C32",
    chain2_end: str = "C39",
    leaflet_z_gt: float = 0.0,
    start_frame: int = 0,
    end_frame: int | None = None,
    step: int = 1,
    area_min: float = 20.0,
    area_max: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Iterate over trajectory frames and collect (area, splay) pairs.

    Parameters
    ----------
    u              : MDAnalysis Universe
    lipid_resname  : residue name of the lipid (default 'POPC')
    voronoi_atom   : atom name used as the 2-D Voronoi centre (default 'P')
    chain1_start/end : atom names for sn-1 chain vector
    chain2_start/end : atom names for sn-2 chain vector
    leaflet_z_gt   : only atoms with z > this value are included (upper leaflet)
    start_frame    : first frame index (inclusive)
    end_frame      : last frame index (exclusive); None = all frames
    step           : frame stride (default 1 = every frame).
                     Increase only to sub-sample very long trajectories.
    area_min/max   : filter out unrealistic Voronoi areas (Å²)

    Returns
    -------
    areas  : np.ndarray  — Voronoi cell areas in Å²
    splays : np.ndarray  — inter-chain splay angles in degrees
    """
    sel = (
        f"resname {lipid_resname} and name {voronoi_atom} "
        f"and prop z > {leaflet_z_gt}"
    )
    areas_all: list[float] = []
    splays_all: list[float] = []

    n_frames = len(u.trajectory)
    print(
        f"[packing] {n_frames} total frames | "
        f"analysing frames {start_frame}:{end_frame}:{step}"
    )

    log_every = max(1, n_frames // 10)

    for ts in u.trajectory[start_frame:end_frame:step]:
        if ts.frame % log_every == 0:
            print(f"  frame {ts.frame}/{n_frames}")

        atoms = u.select_atoms(sel)
        if len(atoms) < 5:
            print(f"  [warn] frame {ts.frame}: only {len(atoms)} atoms selected — skipping.")
            continue

        vor = Voronoi(atoms.positions[:, :2])

        for i, ridx in enumerate(vor.point_region):
            region = vor.regions[ridx]
            if not region or -1 in region:
                continue  # infinite / boundary region

            area = polygon_area(vor.vertices[region])
            if not (area_min < area < area_max):
                continue

            splay = calculate_splay_angle(
                atoms[i].residue,
                chain1_start, chain1_end,
                chain2_start, chain2_end,
            )
            if splay is not None:
                areas_all.append(area)
                splays_all.append(splay)

    print(f"[packing] Collected {len(areas_all):,} data points.")
    return np.array(areas_all), np.array(splays_all)


# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────

def plot_packing_defect(
    areas: np.ndarray,
    splays: np.ndarray,
    lipid_resname: str = "POPC",
    output: str = "packing_defect.png",
    xlim: tuple[float, float] = (35.0, 90.0),
    ylim: tuple[float, float] = (0.0, 120.0),
    gridsize: int = 60,
) -> None:
    """
    2-D hexbin density plot of Voronoi area vs. splay angle.

    Parameters
    ----------
    areas / splays : arrays returned by :func:`analyze_packing_defects`
    lipid_resname  : used in the plot title
    output         : path to save the PNG (300 dpi)
    xlim / ylim    : axis limits
    gridsize       : hexbin grid resolution
    """
    if not len(areas):
        print("[packing] No data to plot — check atom selections and frame range.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    hb = ax.hexbin(
        areas, splays,
        gridsize=gridsize, cmap="plasma",
        mincnt=1, norm=LogNorm(),
    )
    fig.colorbar(hb, ax=ax, label="Count density (log scale)")
    ax.set_xlabel(r"Local Area per Lipid ($\AA^2$)", fontsize=14)
    ax.set_ylabel(r"Chain Splay Angle (deg)", fontsize=14)
    ax.set_title(f"Packing Defect Geometry — {lipid_resname}", fontsize=16)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    print(f"[packing] Plot saved → {output}")
    plt.show()
