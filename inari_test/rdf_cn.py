#!/usr/bin/env python3
"""
rdf_cn.py - read li_rdf.dat (LAMMPS fix ave/time ... mode vector, running average)
and report the first-shell structure of Li+.

  python rdf_cn.py li_rdf.dat

Reports first-peak position, first minimum (shell boundary) and the coordination
number N(r_min) = integral of the LAMMPS-supplied running coordination column.
Uses the LAST block in the file (the running average over the whole production run).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lines = [l for l in open(sys.argv[1]) if not l.startswith("#") and l.strip()]
blocks, i = [], 0
while i < len(lines):
    step, nrows = lines[i].split()[:2]
    nrows = int(nrows)
    blocks.append((int(step), np.array([l.split() for l in lines[i + 1:i + 1 + nrows]], float)))
    i += 1 + nrows
if not blocks:
    sys.exit("no complete g(r) block yet - run longer or lower rdf_nfreq")
step, d = blocks[-1]
r, g, cn = d[:, 1], d[:, 2], d[:, 3]
ip = np.argmax(g)
# first minimum after the first peak: first local minimum with g below 0.5*g_peak neighbourhood
imin = ip + 1
while imin < len(g) - 1 and not (g[imin] <= g[imin - 1] and g[imin] <= g[imin + 1]):
    imin += 1
print(f"block at step {step} ({len(blocks)} blocks in file)")
print(f"first peak : r = {r[ip]:.2f} A, g = {g[ip]:.2f}")
print(f"first min  : r = {r[imin]:.2f} A, g = {g[imin]:.2f}")
print(f"coordination number N(r_min) = {cn[imin]:.2f}")
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(r, g, label="g(r)")
ax2 = ax.twinx()
ax2.plot(r, cn, "r", label="N(r)")
ax.axvline(r[imin], color="k", ls=":")
ax.set(xlabel="r (A)", ylabel="g(r)")
ax2.set_ylabel("N(r)")
fig.tight_layout()
fig.savefig("li_rdf.png", dpi=150)
print("wrote li_rdf.png")
