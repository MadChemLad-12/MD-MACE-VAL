#!/usr/bin/env python3
"""
check_equilibration.py - read a LAMMPS log and tell you whether each stage has settled.

For every `run` (thermo block) it prints mean +/- std of T, PE, density, and the
linear DRIFT of density and PE over the block. Plots everything vs. cumulative time.

  python check_equilibration.py log.lammps
  python check_equilibration.py log.lammps --out equil     # -> equil.png

What to look for
  * NPT block:  density flat (drift ~ 0 per ns) over its 2nd half
  * Production: PE and density flat; T = target +/- ~ (2/(3N))^0.5 * T statistical noise
"""
import argparse
import numpy as np

TIME_TO_PS = 1e-3   # real units (fs); set to 1.0 automatically for `units metal`


def parse_log(path):
    blocks, cur, hdr = [], None, None
    global TIME_TO_PS
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("units"):
                TIME_TO_PS = 1.0 if line.split()[1] == "metal" else 1e-3   # metal: ps ; real: fs
            s = line.split()
            if s and s[0] == "Step" and len(s) > 3 and "Temp" in s:
                hdr, cur = s, []
                continue
            if cur is not None:
                if line.startswith("Loop time"):
                    if len(cur) > 1:
                        blocks.append((hdr, np.array(cur, float)))
                    cur = None
                    continue
                try:
                    row = [float(x) for x in s]
                except ValueError:
                    continue            # WARNING lines etc.
                if len(row) == len(hdr):
                    cur.append(row)
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--out", default="equil")
    ap.add_argument("--csv", action="store_true", help="also write each thermo block to <out>_runN.csv (for Excel/pandas/origin)")
    a = ap.parse_args()
    blocks = parse_log(a.log)
    if not blocks:
        raise SystemExit("no thermo blocks found")
    print(f"{'run':>3} {'rows':>6} {'span(ps)':>9} {'T mean':>8} {'T sd':>6} {'rho mean':>9} {'rho sd':>8} "
          f"{'drho/ns':>9} {'dPE/ns':>17}")
    tcum, series = 0.0, []
    for k, (hdr, d) in enumerate(blocks):
        c = {h: i for i, h in enumerate(hdr)}
        t = d[:, c["Time"]] * TIME_TO_PS if "Time" in c else d[:, c["Step"]] * TIME_TO_PS
        T, pe = d[:, c["Temp"]], d[:, c["PotEng"]]
        rho = d[:, c["Density"]] if "Density" in c else np.full(len(d), np.nan)
        span = t[-1] - t[0]
        drho = np.polyfit(t, rho, 1)[0] * 1e3 if span > 0 and not np.isnan(rho).any() else np.nan
        dpe = np.polyfit(t, pe, 1)[0] * 1e3 if span > 0 else np.nan
        print(f"{k:>3} {len(d):>6} {span:>9.1f} {T.mean():>8.1f} {T.std():>6.1f} {np.nanmean(rho):>9.4f} "
              f"{np.nanstd(rho):>8.4f} {drho:>9.4f} {dpe:>17.1f}")
        if a.csv:
            np.savetxt(f"{a.out}_run{k}.csv", d, delimiter=",", header=",".join(hdr), comments="")
        series.append((t - t[0] + tcum, T, pe, rho))
        tcum += span
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for t, T, pe, rho in series:
            ax[0].plot(t, T, lw=0.8)
            ax[1].plot(t, pe, lw=0.8)
            ax[2].plot(t, rho, lw=0.8)
        ax[0].set_ylabel("T (K)")
        ax[1].set_ylabel("PE (kcal/mol)")
        ax[2].set_ylabel("density (g/cm$^3$)")
        ax[2].set_xlabel("cumulative time (ps), runs coloured separately")
        fig.tight_layout()
        fig.savefig(f"{a.out}.png", dpi=140)
        print(f"wrote {a.out}.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()