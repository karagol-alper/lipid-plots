"""Shared utilities: universe loading and geometry helpers."""
import sys
import numpy as np
import MDAnalysis as mda


def load_universe(topology: str, trajectory: str | None = None) -> mda.Universe:
    """
    Load an MDAnalysis Universe from topology + optional trajectory.

    Parameters
    ----------
    topology : str
        Path to a topology file (.tpr, .gro, .pdb, .psf, .mol2, …).
    trajectory : str or None
        Path to a trajectory file (.trr, .xtc, .dcd, .nc, …).
        If None, a single-frame Universe is built from the topology alone.

    Returns
    -------
    mda.Universe
    """
    try:
        if trajectory:
            u = mda.Universe(topology, trajectory)
            print(f"[lipid-plots] Loaded:  {topology}")
            print(f"              + traj:  {trajectory}")
        else:
            u = mda.Universe(topology)
            print(f"[lipid-plots] Loaded (single frame): {topology}")
        print(
            f"              Atoms: {len(u.atoms):,}  |  "
            f"Frames: {u.trajectory.n_frames}"
        )
        return u
    except Exception as exc:
        print(f"[lipid-plots] ERROR loading files:\n  {exc}", file=sys.stderr)
        sys.exit(1)


def polygon_area(points: np.ndarray) -> float:
    """
    Area of a 2-D polygon using the Shoelace formula.

    Parameters
    ----------
    points : (N, 2) array
        Polygon vertices in order.

    Returns
    -------
    float
        Polygon area (same units² as input).
    """
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)))
