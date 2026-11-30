#!/usr/bin/env bash
# MACE ASE MD Stability & Diagnostics
set -euo pipefail

MODEL="/home/h.jack/MACE_train/LAMMPS_MACE_degradation/mace_V11_active_learning.model"
STRUCT="/home/h.jack/MACE_train/LAMMPS_MACE_degradation/sp_dft/frame_00000_s8.xyz"
OUTDIR="md_stability_out"
PAIRS=("Pt S" "Pt O" "Pt Pt" "Pt C" "C O")
TEMP=373
TIMESTEP_FS=1.0        # Timestep in femtoseconds (fs)
NVE_STEPS=50000        # Number of NVE steps
NVT_STEPS=100000      # Number of NVT steps 

echo "Starting new run for much longer on the same size structures at a realistic temp."
# 1. Run MD once (skipping the single default plot inside validate_mace_md.py)
# Calculate total steps (integer math works natively in Bash)
TOTAL_STEPS=$((NVE_STEPS + NVT_STEPS))

# Calculate timescales using awk for floating-point precision
TOTAL_FS=$(awk "BEGIN {printf \"%.2f\", $TOTAL_STEPS * $TIMESTEP_FS}")
TOTAL_PS=$(awk "BEGIN {printf \"%.4f\", ($TOTAL_STEPS * $TIMESTEP_FS) / 1000}")
TOTAL_NS=$(awk "BEGIN {printf \"%.6f\", ($TOTAL_STEPS * $TIMESTEP_FS) / 1000000}")

echo "Total Steps: $TOTAL_STEPS"
echo "Time Scale:  $TOTAL_FS fs | $TOTAL_PS ps | $TOTAL_NS ns"
python validate_mace_MD.py \
  --model "$MODEL" \
  --structure "$STRUCT" \
  --device cuda \
  --dtype float32 \
  --temperature $TEMP \
  --timestep $TIMESTEP_FS \
  --nve-steps $NVE_STEPS \
  --nvt-steps $NVT_STEPS \
  --log-interval 100 \
  --save-nve-traj "${OUTDIR}/nve.traj" \
  --outdir "$OUTDIR"

# 2. Plot diagnostics for each bond pair from the saved CSV and trajectory
for pair in "${PAIRS[@]}"; do
  read -r el1 el2 <<< "$pair"
  tag="${el1}_${el2}"

  python plot_md_diagnostics.py \
    --csv "${OUTDIR}/nve_log.csv" \
    --traj "${OUTDIR}/nve.traj" \
    --out "${OUTDIR}/diagnostics_nve_${tag}.png" \
    --rmax 6.0 \
    --nbins 120 \
    --elements "$el1" "$el2" \
    --last-n-frames 50
  
  python plot_md_diagnostics.py \
    --csv "${OUTDIR}/nvt_log.csv" \
    --traj "${OUTDIR}/nvt.traj" \
    --out "${OUTDIR}/diagnostics_nvt_${tag}.png" \
    --rmax 6.0 \
    --nbins 120 \
    --elements "$el1" "$el2" \
    --last-n-frames 100
done > "${OUTDIR}/diagnostics.log" 2>&1