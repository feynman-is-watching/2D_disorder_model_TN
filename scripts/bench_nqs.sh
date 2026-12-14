#!/bin/bash
# Main run of the pilot "neural-network TDVP on our 4x4 problem" (karax, conda environment nqs, one GPU).
#   queue A: runs without sampling (full summation), one at a time, small networks first
#   queue B: runs with Monte Carlo samples, one at a time, small networks first; last the un-rotated basis (no verdict)
# The two queues share the GPU.  Settings were chosen on the tuning conditions only (report/D_nqs_plan.md, section 12).
# Finished runs are skipped.
#   DRY=1 scripts/bench_nqs.sh            list the jobs
#   (setsid nohup scripts/bench_nqs.sh > /dev/null 2>&1 &)
cd ~/projects/TN_entanglement || exit 1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=~/.conda/envs/nqs/bin/python
OUT=${OUT:-data/nqs_pilot}
TAG=${TAG:-main}
J=${J:-1}
TMAX=${TMAX:-4}
LOG=$OUT/logs/$TAG
MARK=${MARK:-scratch/bench_nqs.done}
# settings (frozen): without sampling / with sampling
FS_ARGS=${FS_ARGS:-"--integrator rk23 --rtol 1e-3 --atol 1e-5 --svd-rtol 1e-8"}
MC_ARGS=${MC_ARGS:-"--integrator rk4 --dt 2e-3 --svd-rtol 1e-5 --n-samples 16384"}
# wall-clock budgets in seconds, by network size (index = alpha)
FS_BUDGET=(0 ${FS_B1:-1500} ${FS_B2:-3600} 0 ${FS_B4:-9000})
MC_BUDGET=(0 ${MC_B1:-1500} ${MC_B2:-2700})
FS_ALPHAS=${FS_ALPHAS:-"1 2 4"}
MC_ALPHAS=${MC_ALPHAS:-"1 2"}
CONDS=${CONDS:-"C1 C2 C3"}
SEEDS=${SEEDS:-"0 1 2"}

cond_args() {
  case $1 in
    C1) echo "--bell Phi+" ;;
    C2) echo "--bell Phi+ --hz 4.62" ;;
    C3) echo "--bell Phi+ --eta 8 --r 3 --h-file data/exact_pulse/L4_hx0.5_J1_Phi+/eta8_r0003.npz" ;;
  esac
}
cond_dir() {   # cond alpha method seed suffix tag
  case $1 in
    C1) echo "L4_hx0.5_J${J}_Phi+_rbm$2_$3$5_$6/eta0_r0000_s$4" ;;
    C2) echo "L4_hx0.5_J${J}_Phi+_hz4.62_rbm$2_$3$5_$6/eta0_r0000_s$4" ;;
    C3) echo "L4_hx0.5_J${J}_Phi+_rbm$2_$3$5_$6/eta8_r0003_s$4" ;;
  esac
}
one() {   # cond alpha method seed budget [extra run_nqs options; "--frame plain" marks the un-rotated basis]
  local c=$1 al=$2 m=$3 s=$4 b=$5; shift 5
  local suf="" name="${c}_a${al}_${m}_s${s}" tg=${XTAG:-$TAG}
  case "$*" in *"--frame plain"*) suf="_plain"; name="${name}_plain" ;; esac
  [ "$tg" = "$TAG" ] || name="${name}_$tg"
  local f=$OUT/$(cond_dir $c $al $m $s "$suf" $tg).npz
  if [ -n "$DRY" ]; then echo "job $c alpha=$al $m seed=$s budget=${b}s $*"; return; fi
  if [ -f "$f" ]; then echo "$(date -u +%FT%TZ) skip  $name (exists)" >> $LOG/run.log; return; fi
  echo "$(date -u +%FT%TZ) start $name" >> $LOG/run.log
  timeout $(( b + 1800 )) $PY scripts/run_nqs.py --L 4 --J $J --ansatz rbm --alpha $al --method $m --seed $s --tmax $TMAX --max-seconds $b --out $OUT --tag $tg $(cond_args $c) \
      $([ $m = fullsum ] && echo $FS_ARGS || echo $MC_ARGS) "$@" > $LOG/$name.log 2>&1
  echo "$(date -u +%FT%TZ) end   $name rc=$? $(grep -a '^done' $LOG/$name.log | cut -c1-120)" >> $LOG/run.log
}
queue_A() {
  for al in $FS_ALPHAS; do
    for c in $CONDS; do one $c $al fullsum 0 ${FS_BUDGET[$al]}; done
    # integration check without a verdict: the smallest network of C2 once more with a ten times tighter tolerance
    if [ $al = 1 ] && [ -z "$NO_EXTRA" ]; then XTAG=${TAG}rt4 one C2 1 fullsum 0 ${FS_BUDGET[1]} --rtol 1e-4 --atol 1e-6; fi
  done
}
queue_B() {
  for al in $MC_ALPHAS; do for c in $CONDS; do for s in $SEEDS; do one $c $al mc $s ${MC_BUDGET[$al]}; done; done; done
  [ -n "$NO_EXTRA" ] || one C1 2 mc 0 ${MC_BUDGET[2]} --frame plain
}
if [ -n "$DRY" ]; then queue_A; queue_B; exit 0; fi
mkdir -p $LOG
rm -f $MARK
echo "$(date -u +%FT%TZ) driver start tag=$TAG J=$J tmax=$TMAX FS_ARGS=[$FS_ARGS] MC_ARGS=[$MC_ARGS] budgets fs=[${FS_BUDGET[*]}] mc=[${MC_BUDGET[*]}]" >> $LOG/run.log
md5sum scripts/run_nqs.py scripts/bench_nqs.sh > $LOG/code_md5.txt
( while true; do echo "$(date -u +%FT%TZ) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | $(ps -eo rss,pcpu,args | grep '[r]un_nqs' | awk '{printf "%.1fGiB/%s%% ", $1/1048576, $2}')"; sleep 300; done >> $LOG/rss.log ) &
MON=$!
queue_A & PA=$!
queue_B & PB=$!
wait $PA $PB
kill $MON 2>/dev/null
echo "$(date -u +%FT%TZ) driver end; files: $(ls $OUT/*_$TAG/*.npz 2>/dev/null | wc -l)" >> $LOG/run.log
touch $MARK
