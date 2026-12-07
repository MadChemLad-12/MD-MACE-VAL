#!/usr/bin/env python3
"""Build a tiny toy 'ionic liquid' LAMMPS data file to smoke-test the workflow.

Li+ (type 1), a 3-atom cation C-C-H (types 2,3,5), and a 1-site anion (type 4).
NOT a real force field - it only exists so you can check that in.li_il_diffusion
and the analysis scripts run end-to-end in about a minute on a laptop.
"""
import numpy as np
rng = np.random.default_rng(1)
nLi, ncat, nan = 60, 60, 120
n_sites, a = 7, 5.0                      # 7^3 = 343 grid sites, 5 A apart
L = n_sites * a
sites = np.array([[i, j, k] for i in range(n_sites) for j in range(n_sites) for k in range(n_sites)], float) * a + a / 2
rng.shuffle(sites)
atoms, bonds, angles = [], [], []        # atoms: (id, mol, type, q, x, y, z)
aid = mol = 0
s = 0
for _ in range(nLi):
    aid += 1; mol += 1; atoms.append((aid, mol, 1, 1.0, *sites[s])); s += 1
for _ in range(ncat):
    mol += 1; p = sites[s]; s += 1
    c1 = aid + 1; c2 = aid + 2; h = aid + 3
    atoms += [(c1, mol, 2, 0.5, *p), (c2, mol, 3, 0.4, *(p + [1.5, 0, 0])), (h, mol, 5, 0.1, *(p + [2.0, 1.0, 0]))]
    aid += 3
    bonds += [(1, c1, c2), (2, c2, h)]; angles += [(1, c1, c2, h)]
for _ in range(nan):
    aid += 1; mol += 1; atoms.append((aid, mol, 4, -1.0, *sites[s])); s += 1
with open("system.data", "w") as f:
    f.write(f"toy IL\n\n{len(atoms)} atoms\n{len(bonds)} bonds\n{len(angles)} angles\n0 dihedrals\n0 impropers\n\n")
    f.write("5 atom types\n2 bond types\n1 angle types\n0 dihedral types\n0 improper types\n\n")
    f.write(f"0 {L} xlo xhi\n0 {L} ylo yhi\n0 {L} zlo zhi\n\n")
    f.write("Masses\n\n1 6.94\n2 12.011\n3 12.011\n4 100.0\n5 1.008\n\n")
    f.write("Pair Coeffs\n\n1 0.10 2.0\n2 0.10 3.4\n3 0.10 3.4\n4 0.10 5.0\n5 0.02 2.5\n\n")
    f.write("Bond Coeffs\n\n1 300.0 1.5\n2 340.0 1.09\n\nAngle Coeffs\n\n1 50.0 109.5\n\n")
    f.write("Atoms # full\n\n")
    for i, m, t, q, x, y, z in atoms:
        f.write(f"{i} {m} {t} {q} {x:.4f} {y:.4f} {z:.4f} 0 0 0\n")
    f.write("\nBonds\n\n")
    for k, (t, i, j) in enumerate(bonds, 1): f.write(f"{k} {t} {i} {j}\n")
    f.write("\nAngles\n\n")
    for k, (t, i, j, l) in enumerate(angles, 1): f.write(f"{k} {t} {i} {j} {l}\n")
print(f"wrote system.data: {len(atoms)} atoms, box {L} A, Li type 1, anion type 4")
