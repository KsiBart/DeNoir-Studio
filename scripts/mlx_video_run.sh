#!/bin/zsh
# [SCRIPT=<file in scripts/>] [LOG_NAME=<log>] [D=<dir>] mlx_video_run.sh <name> <peak_gb> <args...>: one guarded GPU
# run of the MLX video experiment (docs/MLX_VIDEO.md): runs scripts/$SCRIPT <name> <args...> (default
# mlx_video_bench.py; mlx_video_text_bench.py, mlx_video_decode_check.py) from this checkout with the GPU lock, owner
# idle, mem-ok, a watchdog that kills the run when the owner's app starts a job or the run shows no progress for
# 2 min, then waits for memory to come back. Log: $D/${LOG_NAME:-name}.log.
S=/private/tmp/claude-501/s/519315766206/scratchpad
D=${D:-$S/mlxv}
WT=${0:A:h:h}  # the checkout this script is in
SCRIPT=${SCRIPT:-mlx_video_bench.py}
PY=$WT/.venv/bin/python
name=$1; peak=$2; shift 2
LOG="/Volumes/AI/DeNoir Studio/logs/app-$(date +%F).log"
avail() { $PY -c "import psutil;print(int(psutil.virtual_memory().available/2**30))"; }
until mkdir $S/gpu.lock 2>/dev/null; do echo "lock held by $(cat $S/gpu.lock/owner 2>/dev/null), waiting"; sleep 20; done
echo "${SCRIPT%.py} ${WT:t} $name $$" > $S/gpu.lock/owner
trap 'rm -rf $S/gpu.lock' EXIT
while :; do
  last=$(grep "memory-log: running" "$LOG" 2>/dev/null | tail -1 | cut -c1-19)
  [[ -z $last ]] && break
  age=$(( $(date +%s) - $(date -j -f "%Y-%m-%d %H:%M:%S" "$last" +%s) ))
  (( age > 60 )) && break
  echo "owner busy (${age}s ago), waiting"; sleep 60
done
~/Documents/atelier-design/tools/dev/mem-ok.sh $peak || { echo "mem-ok failed"; exit 3; }
base=$(avail)
out=$D/${LOG_NAME:-$name}.log
cd $WT
ATELIER_HOME=$D/home $PY -u scripts/$SCRIPT $name "$@" > $out 2>&1 &
pid=$!
echo "started $name pid $pid (baseline ${base} GB available)"
since=$(date +%s); size=0
while kill -0 $pid 2>/dev/null; do
  sleep 2
  if tail -c 4000 "$LOG" 2>/dev/null | grep -q "memory-log: running" && [[ $(tail -c 4000 "$LOG" | grep "memory-log: running" | tail -1 | cut -c1-19) > $(date -v-10S "+%Y-%m-%d %H:%M:%S") ]]; then
    kill -9 $pid; echo "KILLED: owner started a job"; break; fi
  s=$(stat -f %z $out); if (( s != size )); then size=$s; since=$(date +%s); fi
  if (( $(date +%s) - since > 120 )); then kill -9 $pid; echo "KILLED: no progress for 2 min"; break; fi
done
wait $pid; rc=$?
echo "exit $rc"; grep -E "RESULT|Error|error" $out | tail -3; tail -3 $out
for i in {1..60}; do (( $(avail) >= base - 3 )) && break; sleep 5; done
echo "available now $(avail) GB"
