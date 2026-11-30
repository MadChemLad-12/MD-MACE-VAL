import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ase.io import read
from ase.geometry.rdf import get_rdf


def compute_rdf_series(
    traj_path: Path,
    rmax: float = 6.0,
    nbins: int = 120,
    elements: tuple[str, str] | None = None,
    last_n_frames: int = 50,
):
    """Compute average RDF over the trajectory and over the final N frames."""
    frames = read(str(traj_path), index=":")
    if len(frames) == 0:
        raise ValueError(f"No frames found in trajectory: {traj_path}")

    rdf_kwargs = {"rmax": rmax, "nbins": nbins}
    if elements is not None:
        rdf_kwargs["elements"] = list(elements)

    all_rdfs = []
    r_grid = None
    for atoms in frames:
        g_r, r = get_rdf(atoms, **rdf_kwargs)
        all_rdfs.append(g_r)
        r_grid = r

    all_rdfs = np.asarray(all_rdfs, dtype=float)
    mean_all = np.mean(all_rdfs, axis=0)

    n_tail = min(last_n_frames, len(all_rdfs))
    mean_tail = np.mean(all_rdfs[-n_tail:], axis=0)
    return r_grid, mean_all, mean_tail


def plot_md_diagnostics(
    csv_path: Path,
    traj_path: Path | None = None,
    out_png: Path = Path("md_diagnostics.png"),
    rmax: float = 6.0,
    nbins: int = 120,
    elements: tuple[str, str] | None = None,
    last_n_frames: int = 50,
    show: bool = False,
):
    """Plot temperature, potential energy, kinetic energy (separately), and RDF."""
    df = pd.read_csv(csv_path)
    t_col = "time_ps" if "time_ps" in df.columns else "step"
    x_label = "Time (ps)" if t_col == "time_ps" else "Step"

    has_rdf = traj_path is not None and Path(traj_path).exists()
    ncols = 4 if has_rdf else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.8 * ncols, 3.8), constrained_layout=True)

    # 1. Temperature over time
    ax_temp = axes[0]
    if "temp_k" in df.columns:
        ax_temp.plot(df[t_col], df["temp_k"], lw=1.2)
        ax_temp.axhline(df["temp_k"].mean(), ls="--", lw=1.0, label=f"Mean: {df['temp_k'].mean():.1f} K")
        ax_temp.legend(frameon=False)
    ax_temp.set_title("Temperature")
    ax_temp.set_xlabel(x_label)
    ax_temp.set_ylabel("Temperature (K)")

    # 2. Potential Energy over time
    ax_epot = axes[1]
    if "epot_ev" in df.columns:
        ax_epot.plot(df[t_col], df["epot_ev"], lw=1.2, color="tab:orange", label="Potential E")
        ax_epot.legend(frameon=False)
    ax_epot.set_title("Potential Energy")
    ax_epot.set_xlabel(x_label)
    ax_epot.set_ylabel("Potential E (eV)")

    # 3. Kinetic Energy over time
    ax_ekin = axes[2]
    if "ekin_ev" in df.columns:
        ax_ekin.plot(df[t_col], df["ekin_ev"], lw=1.2, color="tab:green", label="Kinetic E")
        ax_ekin.legend(frameon=False)
    ax_ekin.set_title("Kinetic Energy")
    ax_ekin.set_xlabel(x_label)
    ax_ekin.set_ylabel("Kinetic E (eV)")

    # 4. Radial Distribution Function (RDF)
    if has_rdf:
        ax_rdf = axes[3]
        r_grid, mean_all, mean_tail = compute_rdf_series(
            traj_path=Path(traj_path),
            rmax=rmax,
            nbins=nbins,
            elements=elements,
            last_n_frames=last_n_frames,
        )
        pair_label = f"{elements[0]}-{elements[1]}" if elements else "All pairs"
        ax_rdf.plot(r_grid, mean_all, lw=1.3, label=f"All frames ({pair_label})")
        ax_rdf.plot(r_grid, mean_tail, lw=1.2, ls="--", label=f"Last {last_n_frames} frames")
        ax_rdf.set_title(f"RDF ({pair_label})")
        ax_rdf.set_xlabel("Distance r (Å)")
        ax_rdf.set_ylabel("g(r)")
        ax_rdf.legend(frameon=False)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if show:
        plt.show()
    plt.close(fig)
    return out_png


def main():
    parser = argparse.ArgumentParser(description="Plot MD temperature, separate energies, and RDF.")
    parser.add_argument("--csv", required=True, type=Path, help="Path to nve_log.csv or nvt_log.csv")
    parser.add_argument("--traj", type=Path, default=None, help="Path to saved trajectory (.traj / .xyz)")
    parser.add_argument("--out", type=Path, default=Path("md_stability_out/md_diagnostics.png"))
    parser.add_argument("--rmax", type=float, default=6.0)
    parser.add_argument("--nbins", type=int, default=120)
    parser.add_argument("--elements", nargs=2, default=None, metavar=("EL1", "EL2"))
    parser.add_argument("--last-n-frames", type=int, default=50)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    elems = tuple(args.elements) if args.elements else None
    saved = plot_md_diagnostics(
        csv_path=args.csv,
        traj_path=args.traj,
        out_png=args.out,
        rmax=args.rmax,
        nbins=args.nbins,
        elements=elems,
        last_n_frames=args.last_n_frames,
        show=args.show,
    )
    print(f"Saved diagnostics plot to: {saved}")


if __name__ == "__main__":
    main()