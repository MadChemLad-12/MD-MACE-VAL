#!/usr/bin/env bash
# run_weekend.sh - benchmark, then launch a time-boxed MACE test on the two GPUs.
#
#   ./run_weekend.sh [HOURS] [T_K]          e.g.  ./run_weekend.sh 48 400
#
#   GPU 0 : main production run, length chosen from the measured speed to fit HOURS
#   GPU 1 : (a) short NVE energy-drift test, then (b) a second run at T+50 K
#
# Needs in this folder: in.li_il_mace pair_mace.in system_mace.data <model>.pt
# Override the launch command or model for testing:  LMP_CMD="lmp" MODEL=... ./run_weekend.sh
set -euo pipefail
HOURS=${1:-48}
T=${2:-400}
T2=$(python3 -c "print($T+50)")
DATA=${DATA:-LiTFSI_11320_LAMMPS_weight.data}
MODEL=${MODEL:-r8_restudying_margefoundationandmargemodel.model-mliap_lammps.pt}
LMP_CMD=${LMP_CMD:-lmp -k on g 1 -sf kk -pk kokkos newton on neigh half}
TS=${TS:-1.0}                         # timestep in fs
EXTRA="-var timestep_fs $TS ${EXTRA:-}"                      # extra "-var ..." flags passed to every run
HERE=$(pwd)
EQ_STEPS=22000                        # n_soft(2000) + n_nvt(20000) in in.li_il_mace

mkdir -p bench main nve_test second
for d in bench main nve_test second; do
  for f in in.li_il_mace pair_mace.in "$DATA" "$MODEL" ${EXTRA_FILES:-}; do ln -sf "$HERE/$f" "$d/$f"; done
done

# ---------------- 1. benchmark (GPU 0): 300 MD-like steps ------------------------
echo "== benchmark =="
( cd bench && CUDA_VISIBLE_DEVICES=0 $LMP_CMD -in in.li_il_mace -log log.bench -screen none \
    -var data_file "$DATA" -var model "$MODEL" -var n_min 0 -var n_soft 300 -var n_nvt 0 \
    -var n_prod 0 -var dump_li 100000 $EXTRA > bench.out 2>&1 )
SPS=$(awk '/^Loop time/{print $4/$9; exit}' bench/log.bench)
echo "measured ~${SPS} s/step (includes warm-up, so slightly pessimistic)"

NPROD=$(python3 - <<PY
sps=$SPS; hours=$HOURS
n=int(hours*3600/sps)-$EQ_STEPS
print(max(n,1000)//500*500)
PY
)
NVE_STEPS=20000
NPROD2=$(python3 - <<PY
sps=$SPS; hours=$HOURS
n=int(hours*3600/sps)-$EQ_STEPS-($EQ_STEPS+$NVE_STEPS)
print(max(n,1000)//500*500)
PY
)
python3 - <<PY
sps=$SPS
for name,n in (("main",$NPROD),("second",$NPROD2)):
    print(f"{name}: production {n} steps = {n*$TS/1e6:.3f} ns at $TS fs, ~{n*sps/3600:.1f} h of production")
PY

# ---------------- 2. launch ------------------------------------------------------
echo "== launching =="
( cd main && CUDA_VISIBLE_DEVICES=0 nohup $LMP_CMD -in in.li_il_mace -log log.main -screen none \
    -var data_file "$DATA" -var model "$MODEL" -var T "$T" -var n_prod "$NPROD" -var seed 1 $EXTRA \
    > main.out 2>&1 & echo $! > main.pid )

( cd nve_test && CUDA_VISIBLE_DEVICES=1 $LMP_CMD -in in.li_il_mace -log log.nve -screen none \
    -var data_file "$DATA" -var model "$MODEL" -var T "$T" -var prod_nve 1 -var n_prod $NVE_STEPS \
    -var dump_li 100000 -var seed 3 $EXTRA > nve.out 2>&1
  cd ../second && CUDA_VISIBLE_DEVICES=1 $LMP_CMD -in in.li_il_mace -log log.second -screen none \
    -var data_file "$DATA" -var model "$MODEL" -var T "$T2" -var n_prod "$NPROD2" -var seed 2 $EXTRA \
    > second.out 2>&1 ) > /dev/null 2>&1 &
disown -a
echo "started. watch with:  tail -f main/log.main   |   nvidia-smi   |   tail main/msd_Li_onthefly.dat"
echo "If you want to stop 'run pkill -f run_weekend.sh'   launcher first, otherwise GPU 1 starts its next job"
echo "then 'pkill -x lmp'   then the LAMMPS processes"