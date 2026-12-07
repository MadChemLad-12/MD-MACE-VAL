#!/usr/bin/env python3
"""
xyz_to_lammps_data.py - turn an (ext)xyz into an atom_style atomic LAMMPS data file for MACE.

  python xyz_to_lammps_data.py LiTFSI_11320_Li_corrected.xyz --box 50 --out system_mace.data
  python xyz_to_lammps_data.py in.extxyz                      # uses the Lattice in the file

Type order is fixed by --order (default Li C N O F S) so that Li is type 1 and
`pair_coeff * * Li C N O F S` in pair_mace.in lines up.  Elements not in --order are an error.
Prints the box, density and per-type counts: CHECK THE DENSITY before you run.
"""
import argparse
import numpy as np
from ase.io import read, write

ap = argparse.ArgumentParser()
ap.add_argument("xyz")
ap.add_argument("--box", type=float, help="cubic box edge in A if the file has no Lattice")
ap.add_argument("--order", nargs="+", default=["Li", "C", "N", "O", "F", "S"])
ap.add_argument("--out", default="system_mace.data")
a = ap.parse_args()

at = read(a.xyz)
if a.box:
    at.set_cell([a.box] * 3)
if np.allclose(at.cell.lengths(), 0):
    raise SystemExit("no cell in the file: pass --box")
at.pbc = True
at.wrap()
syms = sorted(set(at.get_chemical_symbols()))
missing = [s for s in syms if s not in a.order]
if missing:
    raise SystemExit(f"elements {missing} not in --order {a.order}")
rho = at.get_masses().sum() / 6.02214076e23 / (at.get_volume() * 1e-24)
print(f"{len(at)} atoms, cell {at.cell.lengths().round(3)} A, density {rho:.3f} g/cm3")
for i, s in enumerate(a.order, 1):
    print(f"  type {i}: {s:2s} x {sum(1 for x in at.get_chemical_symbols() if x == s)}")
write(a.out, at, format="lammps-data", atom_style="atomic", specorder=a.order, masses=True)
print("wrote", a.out)
