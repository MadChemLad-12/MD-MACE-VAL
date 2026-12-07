#!/usr/bin/env python3
"""
analysis_msd.py - self-diffusion coefficient from an UNWRAPPED LAMMPS dump.

Method: Einstein relation  MSD(t) = 6 D t + c  (3-D), with the MSD computed by
the FFT, all-time-origins algorithm (much better statistics than a single
origin, and O(N log N) so it is fast even for 10^4 frames).

Input dump must contain  id  xu yu zu  (and  type  /  mol  if you filter or use --com).
Orthogonal boxes only.

Examples
  python analysis_msd.py li_unwrapped.lammpstrj --timestep-fs 2.0
  python analysis_msd.py li_unwrapped.lammpstrj --timestep-fs 2.0 --discard-ps 500 \
         --fit-ps 1000 4000 --temperature 363 --viscosity 40
  python analysis_msd.py all_unwrapped.lammpstrj --timestep-fs 2.0 --type 4         # anions, atom-based
  python analysis_msd.py all_unwrapped.lammpstrj --timestep-fs 2.0 --com mol \
         --masses 1:6.94,2:12.011,3:12.011,4:100.0,5:1.008 --mol-types 2,3,5      # cation COM
  python analysis_msd.py li_unwrapped.lammpstrj --timestep-fs 2.0 --ase-check
"""
import argparse
import numpy as np

KB = 1.380649e-23          # J/K
A2PS_TO_M2S = 1e-8         # 1 A^2/ps = 1e-20 m^2 / 1e-12 s
XI_YH = 2.837297           # cubic-box Yeh-Hummer constant


# ----------------------------------------------------------------------------- IO
def read_dump(path, want_cols=("id", "type", "mol", "xu", "yu", "zu"), stride=1):
    steps, frames, box, cols0 = [], [], None, None
    with open(path) as f:
        k = -1
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            k += 1
            step = int(f.readline())
            f.readline()
            n = int(f.readline())
            f.readline()
            b = np.array([f.readline().split()[:2] for _ in range(3)], float)
            hdr = f.readline().split()[2:]
            rows = [f.readline().split() for _ in range(n)]
            if any(len(r) != len(hdr) for r in rows):
                break                     # truncated last frame (run still in progress): ignore it
            if k % stride:
                continue
            arr = np.array(rows, float)
            if cols0 is None:
                cols0 = hdr
                missing = [c for c in ("id", "xu", "yu", "zu") if c not in hdr]
                if missing:
                    raise SystemExit(f"dump lacks columns {missing}; dump xu yu zu (unwrapped)!")
                box = b[:, 1] - b[:, 0]
            order = np.argsort(arr[:, hdr.index("id")])
            frames.append(arr[order])
            steps.append(step)
    data = np.array(frames)                       # (nframes, natoms, ncols)
    cols = {c: i for i, c in enumerate(cols0)}
    return np.array(steps), data, cols, box


# ----------------------------------------------------------------------------- MSD
def _autocorr(x):
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    res = np.fft.irfft(f * np.conjugate(f))[:n]
    return res / (n - np.arange(n))


def msd_fft(r):
    """r: (nframes, 3) one particle. Returns MSD(lag) for all lags, all origins."""
    n = len(r)
    d = np.append((r ** 2).sum(axis=1), 0.0)
    s2 = sum(_autocorr(r[:, i]) for i in range(3))
    q = 2 * d.sum()
    s1 = np.empty(n)
    for m in range(n):
        q -= d[m - 1] + d[n - m]
        s1[m] = q / (n - m)
    return s1 - 2 * s2


def msd_all(pos):
    """pos: (nframes, nparticles, 3) -> per-particle MSD (nparticles, nframes)."""
    return np.array([msd_fft(pos[:, i, :]) for i in range(pos.shape[1])])


def fit_D(t, msd, t0, t1):
    m = (t >= t0) & (t <= t1)
    if m.sum() < 3:
        raise SystemExit("fit window contains <3 points; widen --fit-ps")
    slope, icpt = np.polyfit(t[m], msd[m], 1)
    return slope / 6.0, icpt                      # A^2/ps


def beta_of_t(t, msd):
    """local exponent d ln MSD / d ln t ; 1 = diffusive, <1 = caged/sub-diffusive."""
    b = np.full_like(t, np.nan)
    ok = (t > 0) & (msd > 0)
    b[ok] = np.gradient(np.log(msd[ok]), np.log(t[ok]))
    return b


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--timestep-fs", type=float, required=True, help="MD timestep used in LAMMPS (fs)")
    ap.add_argument("--type", type=int, help="select atoms of this type (all-atom dumps)")
    ap.add_argument("--com", choices=["mol"], help="use centre of mass of each molecule (needs --masses)")
    ap.add_argument("--masses", help="e.g. 1:6.94,2:12.011 (type:mass) for --com")
    ap.add_argument("--mol-types", help="comma list of atom types whose molecules to include in --com (e.g. cation types)")
    ap.add_argument("--discard-ps", type=float, default=0.0, help="drop this much from the start")
    ap.add_argument("--stride", type=int, default=1, help="read every n-th frame")
    ap.add_argument("--max-lag-frac", type=float, default=0.5, help="largest lag as fraction of trajectory (default 0.5)")
    ap.add_argument("--fit-ps", type=float, nargs=2, metavar=("T0", "T1"),
                    help="fit window in ps (default: 10%%-30%% of max lag). LOOK AT THE PLOT AND beta(t)!")
    ap.add_argument("--nblocks", type=int, default=4, help="blocks for the independent-block error estimate")
    ap.add_argument("--temperature", type=float, help="K, for Yeh-Hummer finite-size correction")
    ap.add_argument("--viscosity", type=float, help="mPa*s (cP), for Yeh-Hummer correction")
    ap.add_argument("--ase-check", action="store_true", help="also run ase.md.analysis.DiffusionCoefficient")
    ap.add_argument("--out", default="msd", help="output prefix")
    a = ap.parse_args()

    steps, data, cols, box = read_dump(a.dump, stride=a.stride)
    dt_frame_ps = (steps[1] - steps[0]) * a.timestep_fs * 1e-3
    if not np.allclose(np.diff(steps), steps[1] - steps[0]):
        raise SystemExit("frames are not evenly spaced in time; MSD-FFT needs uniform spacing")
    ix = [cols["xu"], cols["yu"], cols["zu"]]

    sel = np.ones(data.shape[1], bool)
    if a.type is not None:
        sel &= data[0, :, cols["type"]] == a.type
    if a.com:
        if not a.masses:
            raise SystemExit("--com needs --masses")
        mm = {int(k): float(v) for k, v in (p.split(":") for p in a.masses.split(","))}
        types = data[0, :, cols["type"]].astype(int)
        mol = data[0, :, cols["mol"]].astype(int)
        if a.mol_types:
            keep = {int(x) for x in a.mol_types.split(",")}
            mols = sorted({m for m, t in zip(mol, types) if t in keep})
        else:
            mols = sorted(set(mol))
        mass = np.array([mm[t] for t in types])
        pos = np.empty((len(data), len(mols), 3))
        for j, m in enumerate(mols):
            idx = np.where(mol == m)[0]
            w = mass[idx][None, :, None]
            pos[:, j, :] = (data[:, idx, :][:, :, ix] * w).sum(axis=1) / w.sum()
        label = f"COM of {len(mols)} molecules"
    else:
        pos = data[:, sel, :][:, :, ix]
        label = f"{pos.shape[1]} atoms" + (f" (type {a.type})" if a.type is not None else "")

    t_all = (steps - steps[0]) * a.timestep_fs * 1e-3
    keep = t_all >= a.discard_ps
    pos, t_all = pos[keep], t_all[keep]
    nfr = len(pos)
    nlag = int(nfr * a.max_lag_frac)
    dt = t_all[1] - t_all[0]
    t = np.arange(nlag) * dt
    print(f"read {len(steps)} frames, using {nfr} after discard; {label}")
    print(f"frame spacing {dt:.4f} ps, production span {t_all[-1]:.1f} ps, lags up to {t[-1]:.1f} ps")

    per_ion = msd_all(pos)[:, :nlag]
    msd = per_ion.mean(axis=0)
    sem_ion = per_ion.std(axis=0, ddof=1) / np.sqrt(per_ion.shape[0]) if per_ion.shape[0] > 1 else np.zeros(nlag)
    beta = beta_of_t(t, msd)

    t0, t1 = a.fit_ps if a.fit_ps else (0.1 * t[-1], 0.3 * t[-1])
    D, icpt = fit_D(t, msd, t0, t1)
    win = (t >= t0) & (t <= t1)
    bmean = np.nanmean(beta[win])
    rms = np.sqrt(msd[win][-1])

    # --- error 1: independent blocks
    Db = []
    # a block must be long enough to hold the fit window at lags <= half its length
    nb = min(a.nblocks, int((t_all[-1] - t_all[0]) // (2 * t1)))
    if nb < a.nblocks:
        print(f"note: fit window needs blocks >= {2 * t1:.0f} ps, so using {max(nb, 1)} block(s) instead of {a.nblocks}")
    L = nfr // max(nb, 1)
    for b in range(nb if nb >= 2 else 0):
        seg = pos[b * L:(b + 1) * L]
        nl = len(seg) // 2
        m = msd_all(seg)[:, :nl].mean(axis=0)
        Db.append(fit_D(np.arange(nl) * dt, m, t0, t1)[0])
    # --- error 2: bootstrap over ions (cheap, but ions in one box are not fully independent)
    rng = np.random.default_rng(0)
    Dbs = []
    for _ in range(200):
        pick = rng.integers(0, per_ion.shape[0], per_ion.shape[0])
        Dbs.append(fit_D(t, per_ion[pick].mean(axis=0), t0, t1)[0])

    print("\n================ RESULT ================")
    print(f"fit window           : {t0:.1f} - {t1:.1f} ps   (mean beta in window = {bmean:.2f}; want ~1.0)")
    print(f"RMS displacement     : {rms:.1f} A at end of window  (want >> 10 A, i.e. past the first solvation shell)")
    print(f"D (full trajectory)  : {D:.4e} A^2/ps = {D * A2PS_TO_M2S:.3e} m^2/s")
    if len(Db) >= 2:
        Db = np.array(Db)
        print(f"D ({len(Db)} blocks)        : {Db.mean() * A2PS_TO_M2S:.3e} +/- {Db.std(ddof=1) / np.sqrt(len(Db)) * A2PS_TO_M2S:.2e} m^2/s (s.e.m.)")
    else:
        print("D (blocks)           : trajectory too short for >=2 blocks with this window - run longer")
    print(f"D (ion bootstrap)    : +/- {np.std(Dbs) * A2PS_TO_M2S:.2e} m^2/s  (optimistic: ions are correlated)")
    if bmean < 0.9:
        print("WARNING: beta < 0.9 - still sub-diffusive (caging). D from this window is NOT reliable; run longer / hotter.")
    if rms < 10:
        print("WARNING: ions have not moved far enough; the 'diffusion coefficient' is mostly rattling in a cage.")
    if a.temperature and a.viscosity:
        Lbox = float(np.cbrt(np.prod(box)))
        dcorr = XI_YH * KB * a.temperature / (6 * np.pi * a.viscosity * 1e-3 * Lbox * 1e-10)
        print(f"Yeh-Hummer correction: +{dcorr:.2e} m^2/s  ->  D_inf ~ {D * A2PS_TO_M2S + dcorr:.3e} m^2/s  (L = {Lbox:.1f} A)")
    else:
        print("(add --temperature K --viscosity mPa*s for the Yeh-Hummer finite-size correction)")

    # --- optional ASE cross-check (single-origin, per-segment; expect different numbers)
    if a.ase_check:
        from ase import Atoms
        from ase.md.analysis import DiffusionCoefficient
        from ase.units import fs
        traj = [Atoms(["Li"] * pos.shape[1], positions=p, cell=box, pbc=True) for p in pos]
        dca = DiffusionCoefficient(traj, dt * 1000.0 * fs, atom_indices=None)
        dca.calculate(number_of_segments=a.nblocks)
        sl, sd = dca.get_diffusion_coefficients()
        conv = fs * 1e-5       # A^2/ASEtime -> A^2/fs (x fs) -> m^2/s (x 1e-5)
        print(f"\nASE DiffusionCoefficient ({a.nblocks} segments, fit over each WHOLE segment, origin at segment start):")
        print(f"  D = {sl[0] * conv:.3e} +/- {sd[0] * conv:.2e} m^2/s   (labelled element: Li; this label is arbitrary)")
        print("  ASE fits from t=0, so ballistic/caging time is included; it usually disagrees with the windowed fit above.")

    # --- save + plot
    np.savetxt(f"{a.out}_curve.csv", np.c_[t, msd, sem_ion, beta], delimiter=",",
               header="t_ps,msd_A2,msd_sem_over_ions_A2,beta", comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].plot(t, msd, lw=1.5, label="MSD (all origins)")
        ax[0].fill_between(t, msd - sem_ion, msd + sem_ion, alpha=0.25, label="s.e.m. over ions")
        ax[0].plot(t[win], 6 * D * t[win] + icpt, "r--", lw=2, label=f"fit: D={D * A2PS_TO_M2S:.2e} m$^2$/s")
        ax[0].axvspan(t0, t1, color="r", alpha=0.07)
        ax[0].set(xlabel="lag time (ps)", ylabel="MSD ($\\AA^2$)", title="linear")
        ax[0].legend(fontsize=8)
        ax[1].loglog(t[1:], msd[1:])
        ref = msd[win][0] * (t[1:] / t[win][0])
        ax[1].loglog(t[1:], ref, "k:", label="slope 1")
        ax[1].set(xlabel="lag time (ps)", ylabel="MSD ($\\AA^2$)", title="log-log")
        ax[1].legend(fontsize=8)
        ax[2].semilogx(t[1:], beta[1:])
        ax[2].axhline(1, color="k", ls=":")
        ax[2].axvspan(t0, t1, color="r", alpha=0.07)
        ax[2].set(xlabel="lag time (ps)", ylabel="$\\beta(t)=d\\ln MSD/d\\ln t$", ylim=(0, 2), title="diffusive when ~1")
        fig.tight_layout()
        fig.savefig(f"{a.out}_plot.png", dpi=150)
        print(f"\nwrote {a.out}_curve.csv and {a.out}_plot.png")
    except ImportError:
        print("matplotlib not available; skipped plot")


if __name__ == "__main__":
    main()
