# Running the Li⁺ diffusion workflow with a MACE potential

Companion to `GUIDE.md`. Files: `in.li_il_mace`, `pair_mace.in`, `xyz_to_lammps_data.py`.
Everything about MSD, fitting, unwrapped coordinates and error bars in `GUIDE.md` still applies unchanged.

## 1. What changes

The input is split so the potential lives in exactly one place.

| Section of the classical input | With MACE |
|---|---|
| `units real` | `units metal`. Time is now **ps**, pressure **bar**, energy **eV**. `in.li_il_mace` converts `timestep_fs` into ps for you. |
| `atom_style full` | `atom_style atomic`. Your `lmp_mace` build has no MOLECULE package, so `full`, bonds and angles don't exist there anyway. |
| Force-field block (`lj/cut/coul/long`, bond/angle/dihedral styles, `special_bonds`) | **Gone.** Replaced by `include pair_mace.in`, which holds `pair_style mliap unified <model> 0` and `pair_coeff * * Li C N O F S`. |
| `kspace_style pppm` | **Gone.** MACE learned the electrostatics-in-short-range; there is no long-range term. |
| `fix shake`, 2 fs timestep | **Gone.** TFSI has no hydrogens; start at 1 fs and test energy conservation (section 5). |
| Anneal stage | Dropped (too expensive with an MLIP). Soft start and a short minimise remain. |
| NPT stage | **Optional, off by default**, because of stress (section 2). |
| `mol` / `q` columns in the all-atom dump | Removed (no molecule IDs in `atomic`). Centre-of-mass analysis needs molecule IDs built from connectivity; ask me for that script if you want it. |
| `compute rdf` | Same, but now needs `comm_modify cutoff` so the ghost region covers `rdf_cut` + skin (a bug I hit and fixed while testing). |

Stages, dumps, on-the-fly MSD, and RDF are identical, so `analysis_msd.py`, `rdf_cn.py` and `check_equilibration.py` work unchanged. `check_equilibration.py` now reads `units` from the log, so ps vs fs is handled.

**Element order is the one thing that must line up.** `pair_coeff * * Li C N O F S` assigns element names to atom types 1…6 in order. `xyz_to_lammps_data.py` writes types in that same order (Li = 1, C = 2, N = 3, O = 4, F = 5, S = 6), so `li_type 1` and `coord_type 4` (O) are correct. If your working MACE inputs use a different convention for `pair_coeff`, follow that.

Build the data file:

```bash
python xyz_to_lammps_data.py LiTFSI_11320_Li_corrected.xyz --box 50 --out system_mace.data
```

It prints the cell, density, and per-type counts. **Look at that density.** Your folder also contains `md_55A_10ns.part0010.gro`, so confirm the box edge really is the one you think it is; a wrong cell is an easy way to simulate the wrong density.

## 2. What if the model was not trained on stress?

Stress only enters the dynamics in one place: **the barostat** (`fix npt`), and in the `press` column of thermo output. NVT never uses the virial. So an untrained stress costs you the ability to find the density *with the model*, nothing else.

Why it matters: LAMMPS will still print a pressure, computed from the model's forces and positions (the virial is available through the ML-IAP interface). But if stress wasn't in the training loss, nothing pinned that number to the reference method. It may be fine or badly off. You can't tell from the run. An NPT run would then settle at a density set by an unvalidated quantity, and D is sensitive to density.

What to do:

1. **Default to NVT at a density you trust.** Take it from experiment (for a given T) or from your classical NPT run (the GROMACS trajectory is a natural source). Either set the cell directly in the data file, or use `-var target_rho <g/cm3>` to rescale after the soft start. Keep rescales to a few percent per jump; if you need more, do it in steps.
2. **Report the density with every D.** Quote D at that fixed density, and say where the density came from.
3. **Optionally check the stress itself.** If you have DFT reference stresses on a few frames (or can compute some), compare them with the model's pressure on the same frames. That tests accuracy. A cheaper check, NVT at several volumes and comparing the printed pressure against −dE/dV from finite differences of the potential energy, only tests that the virial is *self-consistent* with the energy, not that it is right.
4. **If you do run NPT** (`-var use_npt 1`), treat the density as a diagnostic rather than a result, compare it against experiment or classical, and run production at the averaged volume as the script does.

## 3. Running it

Your `lmp -h` shows two facts that decide this section:

- `MPI v1.0: LAMMPS MPI STUBS`: this binary has **no real MPI**. It is one process.
- `KOKKOS package API: CUDA Serial`, `with OpenMP not enabled`: GPU support is there; OpenMP threading is not.

### Single GPU (works now)

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.li_il_mace
```

This is the Kokkos form I know from the MACE ML-IAP documentation (`-sf kk` swaps `mliap` for `mliap/kk` and the fixes for their `/kk` versions). If your working run script uses different flags, copy those. No `mpirun`: with the stub build, `mpirun -np N` would just start N independent copies.

### Two GPUs, option A: two independent runs (works now, usually the better use)

```bash
CUDA_VISIBLE_DEVICES=0 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.li_il_mace -var T 363 -var seed 1 -log log.363 &
CUDA_VISIBLE_DEVICES=1 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.li_il_mace -var T 400 -var seed 2 -log log.400 &
```

Run different temperatures (for Arrhenius) or different seeds (for error bars). Give each its own working directory, since output filenames are fixed. For about 11k atoms, two independent runs usually give more science per GPU-hour than splitting one run across both.

### Two GPUs, option B: one run across both (needs a rebuild)

You need a LAMMPS built with real MPI. Your workstation has the `openmpi/5.0.10/gcc13` module and your `~/build_lammps_mace.sh`; the change is to build with MPI enabled (`-D BUILD_MPI=yes`) instead of the stubs, keeping Kokkos CUDA and ML-IAP. Then:

```bash
mpirun -np 2 lmp -k on g 2 -sf kk -pk kokkos newton on neigh half gpu/aware off -in in.li_il_mace
```

Use `gpu/aware on` only if your Open MPI is CUDA-aware. Expect sub-linear scaling at about 5.7k atoms per GPU, because MACE needs ghost atoms out to its receptive field. Check the MACE ML-IAP documentation for current multi-GPU notes.

### 32 CPUs

With the current stub binary there are no 32 ranks. At most you can try giving PyTorch threads (`export OMP_NUM_THREADS=32`; I haven't tested whether this helps in your embedded-Python setup). With an MPI build, `mpirun -np 32 lmp -in in.li_il_mace` without Kokkos, with `OMP_NUM_THREADS=1`, is the CPU route. Either way, MACE on CPU at 11k atoms is realistically for **debugging**, not for nanosecond production.

## 4. Be realistic about cost

Measure first: run 200 steps and read `Loop time` and the steps/s line.

ns/day = 86 400 / (seconds per step) × timestep_fs / 10⁶

Purely as an illustration (not a measurement): at 0.2 s/step with a 1 fs timestep that is about 0.43 ns/day, so 10 ns would take about 23 days. The diffusion table in `GUIDE.md` says Li⁺ at D ≈ 10⁻¹¹ m²/s needs about 67 ns to reach a 20 Å RMS displacement. So, depending on your measured speed, full MACE diffusion at 11k atoms may be out of reach at 363 K. Ways out, in rough order of effort:

- **Raise T** (400–450 K) and extrapolate with Arrhenius.
- **Split the roles:** classical force field for the long diffusion run; MACE for short runs that validate structure (g(r), coordination, density check). Your `MD-val` folder looks set up for exactly that comparison.
- **Smaller MACE box, several replicas:** fewer atoms per run, more independent runs, then Yeh–Hummer for the box size.
- **Speed up the model** if your MACE version supports it in the ML-IAP export (float32, cuEquivariance); check the current MACE docs.

## 5. Pre-flight checklist

1. `python xyz_to_lammps_data.py …`: density and cell are what you expect; Li is type 1.
2. The Li count printed by the input (`Li atoms in group Li: …`) matches your composition.
3. A 100-step NVT test: no lost atoms, temperature near target.
4. **NVE energy-conservation test** (`-var prod_nve 1 -var n_nvt 0`) at 1 fs, and again at 2 fs if you want the larger step: total energy should not drift noticeably. With an MLIP this is your real timestep test.
5. `check_equilibration.py log.lammps` after equilibration: T and PE flat.
6. Only then launch the long production run, and keep `restart_a.rst` / `restart_b.rst` (written every 50 000 steps) so a killed job isn't a lost job.

## 6. What I did and did not test

I ran `in.li_il_mace` end to end in a LAMMPS build on a 512-atom synthetic system, using a Lennard-Jones pair style in place of MACE. That checked every stage, the `jump`/label skips, the target-density rescale, the NPT path, NVT and NVE production, dumps, RDF and `check_equilibration.py`. I could **not** test `pair_style mliap unified`, the Kokkos flags, or anything on a GPU; those lines follow the documented pattern and your working setup should be the reference for them.
