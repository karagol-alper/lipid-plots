"""
Command-line interface for lipid-plots
=======================================
Entry points defined in pyproject.toml:

    lipid-packing   → packing_cli
    lipid-disorder  → disorder_cli
    lipid-torsion   → torsion_cli
    lipid-plots     → main  (umbrella group)

Common options shared by every command
---------------------------------------
  -t / --topology    REQUIRED  topology file  (.tpr .gro .pdb .psf …)
  -x / --trajectory  OPTIONAL  trajectory file (.trr .xtc .dcd …)
  --resname          lipid residue name   (default: POPC)
  -o / --output      output PNG filename  (auto-named if omitted)
  --start / --end / --step   frame range

Usage examples
--------------
  # Stand-alone commands:
  lipid-packing  -t system.gro -x traj.xtc --step 5
  lipid-disorder -t system.gro --resname DPPC -o disorder.png
  lipid-torsion  -t system.tpr -x fixed.trr --step 10

  # Via umbrella command:
  lipid-plots packing  -t system.gro -x traj.xtc --step 5
  lipid-plots disorder -t system.gro
  lipid-plots torsion  -t system.gro --torsion-atoms O12,P,O13,C11
  lipid-plots --help
"""
from __future__ import annotations

import sys
import numpy as np
import click

from .utils import load_universe


# ════════════════════════════════════════════
# Shared options decorator
# ════════════════════════════════════════════

def _common_options(fn):
    """Attach topology / trajectory / resname / output / frame-range options."""
    decorators = [
        click.option(
            "--topology", "-t",
            required=True,
            type=click.Path(exists=True, readable=True, dir_okay=False),
            help="Topology file (.tpr, .gro, .pdb, .psf, …).",
        ),
        click.option(
            "--trajectory", "-x",
            default=None,
            type=click.Path(exists=True, readable=True, dir_okay=False),
            show_default=True,
            help=(
                "Trajectory file (.trr, .xtc, .dcd, …).  "
                "Omit to analyse only the single frame in the topology."
            ),
        ),
        click.option(
            "--resname",
            default="POPC",
            show_default=True,
            help="Lipid residue name.",
        ),
        click.option(
            "--output", "-o",
            default=None,
            help="Output PNG filename.  Auto-named based on analysis type if omitted.",
        ),
        click.option(
            "--start",
            default=0,
            show_default=True,
            type=int,
            help="First frame index (inclusive).",
        ),
        click.option(
            "--end",
            default=None,
            type=int,
            help="Last frame index (exclusive).  Defaults to the last frame.",
        ),
        click.option(
            "--step",
            default=1,
            show_default=True,
            type=int,
            help="Frame stride (e.g. 5 = every 5th frame).",
        ),
    ]
    for dec in reversed(decorators):
        fn = dec(fn)
    return fn


# ════════════════════════════════════════════
# lipid-packing
# ════════════════════════════════════════════

@click.command("packing")
@_common_options
@click.option(
    "--voronoi-atom", default="P", show_default=True,
    help="Atom name used as the 2-D Voronoi centre (usually phosphorus).",
)
@click.option("--chain1-start", default="C22", show_default=True,
              help="First atom of sn-1 chain vector.")
@click.option("--chain1-end",   default="C29", show_default=True,
              help="Last  atom of sn-1 chain vector.")
@click.option("--chain2-start", default="C32", show_default=True,
              help="First atom of sn-2 chain vector.")
@click.option("--chain2-end",   default="C39", show_default=True,
              help="Last  atom of sn-2 chain vector.")
@click.option(
    "--leaflet-z", default=0.0, show_default=True, type=float,
    help=(
        "Z threshold: only atoms with z > this value are included "
        "(selects the upper leaflet when membrane is centred at z=0)."
    ),
)
@click.option("--area-min", default=20.0,  show_default=True, type=float,
              help="Minimum acceptable Voronoi area (Å²).")
@click.option("--area-max", default=150.0, show_default=True, type=float,
              help="Maximum acceptable Voronoi area (Å²).")
def packing_cli(
    topology, trajectory, resname, output, start, end, step,
    voronoi_atom, chain1_start, chain1_end, chain2_start, chain2_end,
    leaflet_z, area_min, area_max,
):
    """Voronoi area per lipid vs. inter-chain splay angle (packing defects)."""
    from .packing import analyze_packing_defects, plot_packing_defect

    u = load_universe(topology, trajectory)
    areas, splays = analyze_packing_defects(
        u,
        lipid_resname=resname,
        voronoi_atom=voronoi_atom,
        chain1_start=chain1_start, chain1_end=chain1_end,
        chain2_start=chain2_start, chain2_end=chain2_end,
        leaflet_z_gt=leaflet_z,
        start_frame=start, end_frame=end, step=step,
        area_min=area_min, area_max=area_max,
    )
    out = output or f"packing_defect_{resname}.png"
    plot_packing_defect(areas, splays, lipid_resname=resname, output=out)


# ════════════════════════════════════════════
# lipid-disorder
# ════════════════════════════════════════════

@click.command("disorder")
@_common_options
@click.option(
    "--headgroup-atom", default="P", show_default=True,
    help="Atom name used to measure Z-depth (usually 'P').",
)
@click.option(
    "--tail-atoms", default=None,
    help=(
        "Comma-separated, ordered tail carbon atom names "
        "(e.g. C22,C23,C24,...,C216).  "
        "Defaults to the CHARMM36 sn-2 chain of POPC."
    ),
)
def disorder_cli(
    topology, trajectory, resname, output, start, end, step,
    headgroup_atom, tail_atoms,
):
    """Z-depth relative to bilayer centre vs. tail order parameter S_CC."""
    from .depth_disorder import (
        calculate_depth_disorder, plot_depth_disorder, DEFAULT_TAIL_ATOMS
    )

    u = load_universe(topology, trajectory)
    atoms = tail_atoms.split(",") if tail_atoms else DEFAULT_TAIL_ATOMS

    all_depths: list = []
    all_orders: list = []

    for _ts in u.trajectory[start:end:step]:
        d, o = calculate_depth_disorder(u, resname, headgroup_atom, atoms)
        all_depths.extend(d.tolist())
        all_orders.extend(o.tolist())

    out = output or f"depth_disorder_{resname}.png"
    plot_depth_disorder(
        np.array(all_depths), np.array(all_orders),
        lipid_resname=resname, output=out,
    )


# ════════════════════════════════════════════
# lipid-torsion
# ════════════════════════════════════════════

@click.command("torsion")
@_common_options
@click.option(
    "--torsion-atoms", default="O12,P,O13,C11", show_default=True,
    help="Four atom names defining the dihedral, comma-separated.",
)
@click.option("--p-atom", default="P", show_default=True,
              help="Phosphorus atom name.")
@click.option("--n-atom", default="N", show_default=True,
              help="Nitrogen atom name.")
def torsion_cli(
    topology, trajectory, resname, output, start, end, step,
    torsion_atoms, p_atom, n_atom,
):
    """Headgroup alpha-torsion vs. P-N vector tilt (tilt–torsion map)."""
    from .tilt_torsion import get_torsion_and_tilt, plot_tilt_torsion

    u = load_universe(topology, trajectory)
    tor_atom_list = [a.strip() for a in torsion_atoms.split(",")]

    all_tor:  list = []
    all_tilt: list = []

    for _ts in u.trajectory[start:end:step]:
        t, ti = get_torsion_and_tilt(u, resname, tor_atom_list, p_atom, n_atom)
        all_tor.extend(t.tolist())
        all_tilt.extend(ti.tolist())

    out = output or f"tilt_torsion_{resname}.png"
    plot_tilt_torsion(
        np.array(all_tor), np.array(all_tilt),
        lipid_resname=resname, output=out,
    )


# ════════════════════════════════════════════
# lipid-plots  (umbrella group)
# ════════════════════════════════════════════

@click.group()
@click.version_option(package_name="lipid-plots")
def main():
    """
    lipid-plots — membrane MD analysis suite.

    \b
    Sub-commands:
      packing   Voronoi area vs. splay angle
      disorder  Z-depth vs. tail order parameter S_CC
      torsion   Headgroup torsion vs. P-N tilt

    Run `lipid-plots COMMAND --help` for full option list.
    """


main.add_command(packing_cli,  name="packing")
main.add_command(disorder_cli, name="disorder")
main.add_command(torsion_cli,  name="torsion")
