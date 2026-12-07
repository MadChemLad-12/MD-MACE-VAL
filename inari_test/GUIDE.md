# Li⁺ diffusion in an ionic liquid with LAMMPS — a working guide

Files in this folder

| File | Purpose |
|---|---|
| `in.li_il_diffusion` | The LAMMPS input: minimise → equilibrate → NPT density → NVT production |
| `analysis_msd.py` | MSD (all time origins, FFT) → D, error bars, β(t) diagnostic, finite-size correction, optional ASE cross-check |
| `check_equilibration.py` | Reads the LAMMPS log, prints mean/σ/drift of T, PE, density per stage, plots them |
| `rdf_cn.py` | Li–anion g(r) and coordination number from the on-the-fly RDF |
| `make_test_system.py` | Builds a 360-atom toy "ionic liquid" so you can smoke-test the whole chain in about a minute |

---

## 1. Why LAMMPS, and one assumption I had to make

ASE is a Python library with a pure-Python MD loop. Every step calls a calculator, and for 11 320 atoms the cost is dominated by whatever calculator you attach plus Python overhead. LAMMPS is a compiled, domain-decomposed MPI code with PPPM electrostatics, neighbour lists, SHAKE, and so on, so the same system runs orders of magnitude faster.

**The assumption:** your 11 320-atom ionic liquid is described by a **classical force field** (OPLS-AA / CL&P / GAFF-style: LJ + point charges + bonded terms). That is by far the usual route for ns–µs ionic-liquid diffusion. The input is written for that case, in `real` units with `atom_style full`.

If instead you want to drive the dynamics with a **MACE** potential, the structure of the script (stages, dumps, MSD) stays identical, but the force-field block changes:

- units become `metal` (Å, ps, eV, bar), so all the time and pressure numbers change;
- you need a LAMMPS build with a MACE pair style (ML-IAP/ML-MACE route) and normally a GPU;
- no SHAKE, 0.5–1 fs timestep, no `kspace_style`;
- check the current MACE-in-LAMMPS documentation for the exact `pair_style` syntax, since it has been changing.

Be realistic about reach: diffusion in an ionic liquid needs tens of ns, and an MLIP at 11k atoms will struggle to get there. Tell me which route you're on and I'll adapt the input.

---

## 2. The workflow at a glance

```
system.data ──► in.li_il_diffusion ──► li_unwrapped.lammpstrj ──► analysis_msd.py ──► D
(structure + FF)      │                       (Li only, unwrapped)        │
                      ├─► log.lammps ──► check_equilibration.py           └─► msd_plot.png (look at it!)
                      ├─► li_rdf.dat ──► rdf_cn.py
                      └─► msd_Li_onthefly.dat   (quick look while it runs)
```

Run it:

```bash
mpirun -np 32 lmp -in in.li_il_diffusion \
    -var data_file system.data -var li_type 1 -var coord_type 4 -var T 363
```

Anything declared with `variable … index` in the script can be overridden with `-var name value` on the command line, so you never need to edit the file for routine changes.

**Smoke test first (about a minute, laptop):**

```bash
python make_test_system.py
lmp -in in.li_il_diffusion -var n_anneal 0 -var n_nvt 2000 -var n_npt 4000 \
    -var n_prod 20000 -var dump_li 50 -var dump_all 0 -var thermo_every 1000 \
    -var rdf_nrep 20 -var rdf_nfreq 10000
python check_equilibration.py log.lammps
python analysis_msd.py li_unwrapped.lammpstrj --timestep-fs 2.0
```

The toy trajectory is far too short to be diffusive, and the analysis script will say so with warnings. That is the point: it exercises the plumbing.

---

## 3. Preparing `system.data`

LAMMPS needs more than coordinates. The data file must hold:

1. **Atom types and masses** (Li⁺ gets its own type; know its ID).
2. **Partial charges** summing to exactly zero. Check this; PPPM gets unhappy otherwise.
3. **Topology**: bonds, angles, dihedrals, impropers per molecule, and a molecule ID per atom (`atom_style full`).
4. **Coefficients**: either in `Pair Coeffs`/`Bond Coeffs`/… sections of the data file, or as `pair_coeff`/`bond_coeff` lines in the force-field block of the input.

Writing from ASE (`ase.io.write("system.data", atoms, format="lammps-data", atom_style="full")`) gives you coordinates, cell, masses and types, but **not** the force field, charges or bonds unless you supply them. Typical ways to get a complete file: moltemplate, fftool/Packmol (CL&P), LigParGen, or your own typing script. If the system came from a builder like molify or Packmol, make sure the force-field typing step has happened.

Things worth checking before any run:

- Box is orthogonal: `xlo xhi`, `ylo yhi`, `zlo zhi`, no tilt line. `analysis_msd.py` assumes this.
- No overlapping atoms. The minimisation and soft-start stages tolerate some, not a badly packed box.
- Li⁺ is one atom type that is not shared with anything else.

**Force-field block in the input (edit this):** the styles I put there are OPLS/CL&P-like: `lj/cut/coul/long 12.0`, geometric mixing, `dihedral_style opls`, `special_bonds lj/coul 0.0 0.0 0.5`, `kspace_style pppm 1e-5`. Match them to your force field's documentation. Wrong `special_bonds` or mixing rules are the most common silent error in IL simulations.

---

## 4. What each stage of the input does, and why

**Variables.** Everything you'd want to change is declared up top with `index`, so it can be overridden from the command line.

**Stage 0 — minimise.** Removes the worst contacts. Capped at 2000 iterations; a packed structure will not become a perfect minimum, and doesn't need to.

**Stage 1 — soft start.** `velocity create` gives Maxwell–Boltzmann velocities at T. `fix nve/limit 0.1` caps the displacement per step to 0.1 Å, so residual overlaps cannot blow the system up, and a Berendsen thermostat brings it to T. SHAKE is switched on after this stage, because `nve/limit` and SHAKE must not be combined (LAMMPS warns if you try).

**SHAKE.** `fix shake … m 1.008` freezes every bond involving an atom of mass ≈ 1.008 (hydrogens). That removes the fastest vibrations and lets you use **2 fs instead of 1 fs**. If your force field has no explicit H atoms (united-atom), set `-var use_shake 0 -var timestep_fs 1.0`.

**Stage 2 — anneal (optional).** Heat to `T_hot`, cool back. Ionic liquids relax slowly, so a freshly packed box can be stuck in a poor arrangement at 363 K. Skip it with `-var n_anneal 0`.

**Stage 3 — NVT**, 200 ps by default. Settles the temperature.

**Stage 4 — NPT.** `fix npt … iso` lets the box breathe to the target pressure. Density in an IL takes about a nanosecond to converge. The script splits this into two halves and **averages the volume over the second half** (`fix ave/time … ave running`).

**Stage 5 — rescale + NVT.** `change_box … scale … remap` sets the box to the averaged volume, so production runs at the equilibrium density instead of at whatever random fluctuation the last NPT frame happened to be. Another 200 ps NVT re-settles it. Why not do production in NPT? A barostat couples the box to the dynamics. NVT at the right density is cleaner for transport.

**Stage 6 — production.**

- `reset_timestep 0`, so the production time axis starts at zero.
- `compute msd` on group `Li` records MSD relative to production start (using unwrapped coordinates built from the image flags). It's written to `msd_Li_onthefly.dat` as a quick progress monitor. It uses a **single time origin**, so it is noisy; the real analysis uses the trajectory.
- `dump … xu yu zu` writes **unwrapped** Li coordinates every `dump_li` steps (0.5 ps by default). Li only, so it stays small.
- A second, sparser all-atom dump (`dump_all`, every 10 ps by default; set 0 to turn off) lets you compute cation/anion centre-of-mass diffusion afterwards. At 11 320 atoms it's about 0.7 MB per frame, so budget disk accordingly.
- Thermostat: NVT with a weak Nosé–Hoover (`tdamp_prod` = 1000 timesteps). A thermostat perturbs dynamics slightly; a weak one perturbs it very little. `-var prod_nve 1` switches to pure NVE after the NVT equilibration, which is the cleanest option if your energy conserves well.
- `compute rdf` + `fix ave/time … ave running` accumulates the Li–`coord_type` g(r) and coordination number over the whole run.
- `fix momentum` (set once at the start) removes centre-of-mass drift. Uncorrected drift of the whole box adds a fake ballistic term to every MSD.

---

## 5. The physics you need to understand

### 5.1 Unwrapped coordinates
Periodic boundaries wrap atoms back into the box. An atom that crosses the face looks like it jumped 50 Å. The MSD must use **unwrapped** positions (`xu yu zu` in the dump, or `x + ix·L`). Using wrapped `x y z` gives an MSD that saturates at about L²/4 and a meaningless D. This is the number one error.

### 5.2 Einstein relation
In 3-D, at long times, **MSD(t) = 6 D t + c**. So D = slope / 6. Unit conversion: **1 Å²/ps = 10⁻⁸ m²/s**.

### 5.3 The three regimes
| Regime | MSD ∝ | What's happening |
|---|---|---|
| Ballistic | t² | Li moves freely for a fraction of a ps |
| Sub-diffusive (caged) | t^β, β < 1 | Li rattles in its anion shell; the shell has to rearrange before Li can leave. Extended in ILs |
| Diffusive | t¹ | Random-walk behaviour — **the only region where D means anything** |

`analysis_msd.py` plots **β(t) = d ln MSD / d ln t**. Fit only where β ≈ 1. If β stays below ~0.9 across your whole trajectory, you have not sampled diffusion; you have sampled caging, and any D you extract is a lower-bound artefact.

### 5.4 How long must you run?
A practical criterion: the RMS displacement in the fit window should be well beyond the first solvation shell, ≥ 10–20 Å. Time needed to reach MSD = 400 Å² (20 Å RMS), where 6Dt = 400:

| D (m²/s) | D (Å²/ps) | Time to MSD = 400 Å² |
|---|---|---|
| 1 × 10⁻¹⁰ | 1 × 10⁻² | about 7 ns |
| 1 × 10⁻¹¹ | 1 × 10⁻³ | about 67 ns |
| 1 × 10⁻¹² | 1 × 10⁻⁴ | about 670 ns |

Li⁺ in ILs is commonly in the 10⁻¹¹–10⁻¹² range near room temperature (check your literature for your system), which is why the script defaults to 363 K, not 300 K. A common strategy: run 350/400/450 K and extrapolate with Arrhenius or VFT. The default `n_prod` (10 ns) is a first-look run, not a final answer.

### 5.5 Why "all time origins" matters
A single-origin MSD uses each ion's displacement from t = 0 only. The all-origins version averages over every pair of frames separated by the same lag. That's far better statistics at the cost of correlated samples, and the FFT algorithm makes it cheap. Statistics are still worst at long lags (few independent pairs), so the script only uses lags up to half the trajectory and fits in the first third of that.

### 5.6 Error bars
- **Block average:** split the trajectory into independent blocks, compute D in each, report the standard error. This is the honest estimate.
- **Ion bootstrap:** resample ions. Cheap, but ions in the same box are correlated, so it is optimistic.
- Both are reported. Trust the block value.

### 5.7 Finite-size effect
With periodic boundaries, an ion drags its periodic images through the fluid; D depends on box size. Yeh–Hummer: **D∞ = D_PBC + 2.837 k_B T / (6π η L)**. It needs the shear viscosity η, which you do not get from this simulation. Use an experimental value or compute it separately (Green–Kubo or NEMD). For L = 50 Å and η = 40 mPa·s, the correction is about +3.8 × 10⁻¹² m²/s. That is significant when D itself is about 10⁻¹¹. Pass `--temperature` and `--viscosity` to print it. Treat it as an estimate.

### 5.8 Cations and anions
Diffusion of a molecular ion is better measured from the **centre of mass** of each molecule than from individual atoms. Use the all-atom dump:

```bash
python analysis_msd.py all_unwrapped.lammpstrj --timestep-fs 2.0 --com mol \
   --masses 1:6.94,2:12.011,3:12.011,4:100.0,5:1.008 --mol-types 2,3,5
```

(`--mol-types` lists the atom types belonging to the molecules you want, here the cation; adapt the masses to your own type table.)

---

## 6. Running the analysis

```bash
python check_equilibration.py log.lammps          # did each stage settle?
python analysis_msd.py li_unwrapped.lammpstrj --timestep-fs 2.0 --discard-ps 200
python rdf_cn.py li_rdf.dat
```

In `analysis_msd.py`:

- `--timestep-fs` must equal the timestep you ran with.
- `--discard-ps` drops the first part of production if you suspect residual relaxation.
- `--fit-ps T0 T1` picks the fit window by hand. **Look at `msd_plot.png`** and choose a window where β ≈ 1 and the curve is straight. The default (10–30 % of max lag) is only a starting point.
- Warnings are printed when β < 0.9 or the RMS displacement is under 10 Å. Believe them.

Outputs: `msd_curve.csv` (t, MSD, s.e.m. over ions, β) and `msd_plot.png` (linear, log–log with a slope-1 guide, and β(t)).

### The ASE cross-check (`--ase-check`)
ASE's `DiffusionCoefficient` (I read its source, ASE 3.30) works like this:

- It treats the trajectory as `number_of_segments` independent chunks and uses a **single origin per chunk** (the chunk's first frame).
- It fits the MSD of **every** chunk from t = 0 to its end, so the caged and ballistic part is included in the fit.
- It returns D per axis in **Å²/ASE-time-unit**; multiply by `ase.units.fs` to get Å²/fs, then by 10⁻⁵ for m²/s (the script does this).
- It needs **unwrapped** positions, and it is a Python loop over frames × atoms, so it is slow on big trajectories. That's fine for a Li-only dump.

Expect it to agree roughly with the windowed fit when the whole segment is already diffusive, and to disagree (typically underestimate) when caging dominates. The disagreement itself tells you something.

**Validation note.** I tested `analysis_msd.py` on a synthetic random walk with a known D of 2.0 × 10⁻¹¹ m²/s. It recovered 2.07–2.08 × 10⁻¹¹ with window-appropriate error bars, and the ASE check gave 2.03 × 10⁻¹¹. I also ran the full LAMMPS input end to end on the toy system (LAMMPS 22 Jul 2025 build): all stages, SHAKE, dumps, on-the-fly MSD and RDF. I have **not** run it with your real force field, so timings and the density behaviour of your system are untested.

---

## 7. Performance and practical tips

- **Benchmark first.** Run 1000 steps on your real system with 1, 2, 4 nodes' worth of ranks and read the `Loop time` / ns-per-day line. Use that to size `n_prod` and the job's wall time.
- PPPM usually dominates the cost for ILs. `kspace_style pppm 1e-5` is conservative; 1e-4 is common for production and noticeably faster. The cutoff 10–12 Å trade-off is similar.
- `restart_a.rst` / `restart_b.rst` are written alternately every 250 000 steps, so a killed job can be restarted from the later one with a `read_restart` input. (You will need a short restart input that re-defines the fixes and dumps; ask and I'll write one.)
- Set `thermo_every` generously (500+). Writing is cheap, but huge logs are annoying.
- If you use OpenMP/Kokkos/GPU builds, the package syntax differs; the physics does not.

---

## 8. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Lost atoms` early | Overlaps survived minimisation; run a longer minimise, or lower the `nve/limit` cap. Check units. |
| `Bond atoms missing` | Bonds stretched past the neighbour range; bad topology or too-hot start |
| `SHAKE determinant < 0` / `SHAKE atoms … missing` | Same family: bad starting geometry, or timestep too big |
| PPPM `out-of-range atoms` | System already exploding |
| Density far from experiment | Force-field issue, wrong mixing or `special_bonds`, or NPT too short |
| MSD saturates at a plateau | Wrapped coordinates in the dump, or the system is glassy (caged) |
| β never reaches 1 | Too cold or too short. Raise T or run longer |
| D wanders with fit window | Not diffusive yet, or poor statistics: check the block errors |
| Energy drifts in NVE | Timestep too large, or the SHAKE tolerance is too loose |

---

## 9. Where to go next

1. **Temperature series** (e.g. 350, 400, 450 K): fit ln D vs 1/T (Arrhenius) or VFT to extrapolate to 300 K.
2. **Replicas**: independent runs from different velocity seeds (`-var seed`). Replicas are the best error bars.
3. **Cross-check with the velocity autocorrelation function**: `compute vacf`, then D = (1/3)∫⟨v(0)·v(t)⟩dt. It converges differently from the MSD, so agreement is reassuring.
4. **Li⁺ coordination and residence time** from `rdf_cn.py`, then lifetime analysis of Li–O contacts. This is how you separate "vehicular" from "structural" (hopping) transport.
5. **Ionic conductivity** (Nernst–Einstein, then the deviation from it, i.e. the Haven ratio, which needs collective displacements). A separate analysis, and a good follow-up once the self-diffusion is solid.
6. **Larger box**: if you have the budget, repeat at a different L to see the finite-size trend directly instead of relying on Yeh–Hummer.
