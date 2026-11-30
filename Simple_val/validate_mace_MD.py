import argparse
import csv
from pathlib import Path
import numpy as np

from ase import units
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet
from ase.md.langevin import Langevin
from mace.calculators import MACECalculator
from plot_md_diagnostics import plot_md_diagnostics

# Supress warnings
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=FutureWarning, module="e3nn")
warnings.filterwarnings("ignore", category=UserWarning, message=".*weights_only.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*")
# done


def min_pair_distance(atoms):
    """Return the minimum interatomic distance (in Angstroms) across PBC."""
    n_atoms = len(atoms)
    if n_atoms < 2:
        return np.inf
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def run_nve_check(
    atoms,
    calc,
    temperature_k: float,
    timestep_fs: float,
    steps: int,
    log_interval: int,
    min_dist_cutoff: float,
    traj_out: Path | None,
    csv_out: Path,
):
    work_atoms = atoms.copy()
    work_atoms.calc = calc

    rng = np.random.default_rng(42)
    thermalize_momenta(work_atoms, temperature_K=temperature_k, rng=rng)
    Stationary(work_atoms)

    dyn = VelocityVerlet(work_atoms, timestep=timestep_fs * units.fs)

    rows = []
    exploded = False
    min_d_observed = np.inf

    traj = None
    if traj_out is not None:
        traj_out.parent.mkdir(parents=True, exist_ok=True)
        traj = Trajectory(traj_out, "w", work_atoms)

    def record_step():
        nonlocal exploded, min_d_observed
        epot = float(work_atoms.get_potential_energy())
        ekin = float(work_atoms.get_kinetic_energy())
        etot = epot + ekin
        temp = float(work_atoms.get_temperature())
        d_min = min_pair_distance(work_atoms)
        min_d_observed = min(min_d_observed, d_min)

        rows.append(
            {
                "step": dyn.nsteps,
                "time_ps": dyn.nsteps * timestep_fs / 1000.0,
                "epot_ev": epot,
                "ekin_ev": ekin,
                "etot_ev": etot,
                "temp_k": temp,
                "min_dist_a": d_min,
            }
        )

        if not np.isfinite(etot) or d_min < min_dist_cutoff:
            exploded = True

    try:
        record_step()
        if traj is not None:
            traj.write(work_atoms)

        for _ in range(steps):
            dyn.run(1)
            if dyn.nsteps % log_interval == 0 or dyn.nsteps == steps:
                record_step()
                if traj is not None:
                    traj.write(work_atoms)
                if exploded:
                    break
    finally:
        if traj is not None:
            traj.close()

    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    etot_arr = np.array([r["etot_ev"] for r in rows])
    temp_arr = np.array([r["temp_k"] for r in rows])
    n_at = max(1, len(work_atoms))

    time_ps = np.array([r["time_ps"] for r in rows])
    if len(time_ps) > 1 and np.ptp(time_ps) > 0:
        slope_ev_per_atom_ps = float(np.polyfit(time_ps, etot_arr / n_at, 1)[0])
    else:
        slope_ev_per_atom_ps = 0.0

    drift_per_atom_ev = float((np.max(etot_arr) - np.min(etot_arr)) / n_at)

    return {
        "completed_steps": dyn.nsteps,
        "exploded": exploded,
        "min_dist_a": min_d_observed,
        "etot_span_per_atom_ev": drift_per_atom_ev,
        "etot_slope_per_atom_ps_ev": slope_ev_per_atom_ps,
        "mean_temp_k": float(np.mean(temp_arr)),
        "max_temp_k": float(np.max(temp_arr)),
    }


def run_nvt_check(
    atoms,
    calc,
    temp_k: float,
    timestep_fs: float,
    friction_per_fs: float,
    steps: int,
    log_interval: int,
    min_dist_cutoff: float,
    csv_out: Path,
):
    work_atoms = atoms.copy()
    work_atoms.calc = calc

    rng = np.random.default_rng(123)
    thermalize_momenta(work_atoms, temperature_K=temp_k, rng=rng)
    Stationary(work_atoms)

    dyn = Langevin(
        work_atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=float(temp_k),  # Capital K
        friction=friction_per_fs / units.fs,
        rng=rng,
    )

    rows = []
    exploded = False
    min_d_observed = np.inf

    def record_step():
        nonlocal exploded, min_d_observed
        epot = float(work_atoms.get_potential_energy())
        temp = float(work_atoms.get_temperature())
        d_min = min_pair_distance(work_atoms)
        min_d_observed = min(min_d_observed, d_min)

        rows.append(
            {
                "step": dyn.nsteps,
                "time_ps": dyn.nsteps * timestep_fs / 1000.0,
                "epot_ev": epot,
                "temp_k": temp,
                "min_dist_a": d_min,
            }
        )
        if not np.isfinite(epot) or d_min < min_dist_cutoff:
            exploded = True

    record_step()
    for _ in range(steps):
        dyn.run(1)
        if dyn.nsteps % log_interval == 0 or dyn.nsteps == steps:
            record_step()
            if exploded:
                break

    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    temps = np.array([r["temp_k"] for r in rows])
    return {
        "completed_steps": dyn.nsteps,
        "exploded": exploded,
        "min_dist_a": min_d_observed,
        "mean_temp_k": float(np.mean(temps)),
        "std_temp_k": float(np.std(temps)),
    }


def main():
    parser = argparse.ArgumentParser(description="Validate MACE model MD stability in ASE.")
    parser.add_argument("--model", required=True, type=Path, help="Path to MACE .model / .pt file")
    parser.add_argument("--structure", required=True, type=Path, help="Input structure (xyz, cif, traj, etc.)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--temperature", default=300.0, type=float, help="Target temperature in Kelvin")
    parser.add_argument("--timestep", default=0.5, type=float, help="Timestep in fs (use 0.5 fs or less for H/protons)")
    parser.add_argument("--nve-steps", default=2000, type=int)
    parser.add_argument("--nvt-steps", default=5000, type=int)
    parser.add_argument("--log-interval", default=20, type=int)
    parser.add_argument("--min-dist", default=0.65, type=float, help="Unphysical close-contact flag in Angstroms")
    parser.add_argument("--max-drift-per-atom", default=1e-3, type=float, help="Max allowed NVE total energy span/atom (eV)")
    parser.add_argument("--skip-nvt", action="store_true")
    parser.add_argument(
        "--save-nve-traj",
        type=Path,
        default=None,
        help="Optional NVE trajectory output path (defaults to <outdir>/nve.traj when --diagnosis is enabled)",
    )
    parser.add_argument(
        "--diagnosis",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable post-simulation diagnostics plot (--diagnosis / --no-diagnosis)",
    )
    parser.add_argument(
        "--elements",
        nargs=2,
        default=["O", "H"],
        metavar=("EL1", "EL2"),
        help="Atom pair elements for RDF diagnostics",
    )
    parser.add_argument("--rmax", type=float, default=6.0, help="Max radius (Angstroms) for RDF diagnostics")
    parser.add_argument("--outdir", type=Path, default=Path("md_stability_out"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    nve_csv = args.outdir / "nve_log.csv"
    nvt_csv = args.outdir / "nvt_log.csv"

    nve_traj = args.save_nve_traj
    if nve_traj is None and args.diagnosis:
        nve_traj = args.outdir / "nve.traj"

    atoms = read(args.structure)
    print("PBC will be set to (True, True, False). Useful for slabs.")
    atoms.set_pbc((True, True, False))
    calc = MACECalculator(model_paths=str(args.model), device=args.device, default_dtype=args.dtype)

    nve_res = run_nve_check(
        atoms=atoms,
        calc=calc,
        temperature_k=args.temperature,
        timestep_fs=args.timestep,
        steps=args.nve_steps,
        log_interval=args.log_interval,
        min_dist_cutoff=args.min_dist,
        traj_out=nve_traj,
        csv_out=nve_csv,
    )

    nve_ok = (
        not nve_res["exploded"]
        and nve_res["completed_steps"] == args.nve_steps
        and nve_res["etot_span_per_atom_ev"] <= args.max_drift_per_atom
    )

    print("=== NVE Stability Summary ===")
    print(f"Steps completed : {nve_res['completed_steps']}/{args.nve_steps}")
    print(f"Min distance (A): {nve_res['min_dist_a']:.3f} (threshold: {args.min_dist:.3f})")
    print(f"Etot span/atom  : {nve_res['etot_span_per_atom_ev']:.3e} eV (limit: {args.max_drift_per_atom:.3e})")
    print(f"Etot slope/at/ps: {nve_res['etot_slope_per_atom_ps_ev']:.3e} eV/(atom*ps)")
    print(f"Temperature (K) : mean={nve_res['mean_temp_k']:.1f}, max={nve_res['max_temp_k']:.1f}")
    print(f"NVE Status      : {'PASS' if nve_ok else 'FAIL'}")

    if not args.skip_nvt:
        nvt_res = run_nvt_check(
            atoms=atoms,
            calc=calc,
            temp_k=args.temperature,
            timestep_fs=args.timestep,
            friction_per_fs=0.01,
            steps=args.nvt_steps,
            log_interval=args.log_interval,
            min_dist_cutoff=args.min_dist,
            csv_out=nvt_csv,
        )
        nvt_ok = not nvt_res["exploded"] and nvt_res["completed_steps"] == args.nvt_steps
        print("\n=== NVT Stability Summary ===")
        print(f"Steps completed : {nvt_res['completed_steps']}/{args.nvt_steps}")
        print(f"Min distance (A): {nvt_res['min_dist_a']:.3f}")
        print(f"Temperature (K) : mean={nvt_res['mean_temp_k']:.1f}, std={nvt_res['std_temp_k']:.1f}")
        print(f"NVT Status      : {'PASS' if nvt_ok else 'FAIL'}")

    if args.diagnosis:
        print("Running MD diagnostics...")
        out_png = plot_md_diagnostics(
            csv_path=nve_csv,
            traj_path=nve_traj,
            out_png=args.outdir / "diagnostics.png",
            elements=tuple(args.elements),
            rmax=args.rmax,
        )
        print(f"Saved diagnostics plot to: {out_png}")


if __name__ == "__main__":
    main()