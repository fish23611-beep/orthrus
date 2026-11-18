#!/usr/bin/env bash
# u4090 ordinary SSH. Comparisons run serially on the same physical GPU.
set -eu
nta_python=${NTA_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
nta_new=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
nta_old=/tmp/orthrus-mstc-rcd-nta-20261118
if [[ ${1:-} == worker ]]; then
  nta_mode=$2
  nta_gpu=$3
  nta_out=$4
  printf '%s\n' "$$" > "$nta_out/pid"
  date -u +%FT%TZ > "$nta_out/started_at"
  set +e
  vmstat -w 2 > "$nta_out/vmstat.log" &
  nta_vm=$!
  (
    while true; do
      date -u +%FT%TZ
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits
      if [[ -f "$nta_out/python_pid" ]]; then
        nta_measured=$(cat "$nta_out/python_pid")
        for nta_proc in status io; do
          if [[ -r "/proc/$nta_measured/$nta_proc" ]]; then
            awk '/^VmRSS:|^VmSwap:|^read_bytes:|^write_bytes:|^cancelled_write_bytes:/' "/proc/$nta_measured/$nta_proc"
          fi
        done
        ps -p "$nta_measured" -o pid,pcpu,rss --no-headers
      fi
      awk '$3 == "sda" {print}' /proc/diskstats
      sleep 3
    done
  ) > "$nta_out/resources.log" 2>&1 &
  nta_mon=$!
  nta_failed=0
  for nta_ds in E3 E5; do
    for nta_variant in baseline optimized; do
      nta_repo=$nta_old
      nta_backend=python
      if [[ "$nta_variant" == optimized ]]; then
        nta_repo=$nta_new
        nta_backend=native
      fi
      nta_case="$nta_out/${nta_ds}_$nta_variant"
      if [[ "$nta_mode" == smoke ]]; then
        nta_cap=9600
        if [[ "$nta_ds" == E5 ]]; then nta_cap=33184; fi
        nta_cmd=("$nta_python" "$nta_repo/scripts/run_mstc_rcd_nta.py" smoke --dataset "THEIA_$nta_ds" --device cuda
          --output "$nta_case" --epochs 1 --max-events "$nta_cap" --max-windows 2)
      else
        nta_cmd=("$nta_python" "$nta_new/scripts/benchmark_nta_stages.py" --repo "$nta_repo"
          --dataset "THEIA_$nta_ds" --output "$nta_case.json" --profile-kernels)
        if [[ "$nta_mode" == sections ]]; then nta_cmd+=(--point middle); fi
      fi
      printf '%q '  "${nta_cmd[@]}" > "$nta_case.command"
      printf '\n' >> "$nta_case.command"
      date -u +%FT%TZ > "$nta_case.started"
      CUDA_VISIBLE_DEVICES="$nta_gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1         OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MSTC_RCD_SAMPLER_BACKEND="$nta_backend"         /usr/bin/time -p -o "$nta_case.wall" "${nta_cmd[@]}" > "$nta_case.log" 2>&1 &
      nta_child=$!
      # time is the direct child. Its Python child is found for /proc samples.
      printf '%s\n' "$nta_child" > "$nta_case.pid"
      nta_pid=''
      for nta_i in {1..10}; do
        read -r nta_pid < "/proc/$nta_child/task/$nta_child/children" 2>/dev/null
        [[ -n "$nta_pid" ]] && break
        sleep .05
      done
      printf '%s\n' "${nta_pid:-$nta_child}" > "$nta_out/python_pid"
      wait "$nta_child"
      nta_rc=$?
      date -u +%FT%TZ > "$nta_case.finished"
      printf '%s\n' "$nta_rc" > "$nta_case.exit"
      if ((nta_rc)); then nta_failed=1; fi
    done
  done
  kill "$nta_vm" "$nta_mon" 2>/dev/null
  wait "$nta_vm" "$nta_mon" 2>/dev/null
  date -u +%FT%TZ > "$nta_out/finished_at"
  printf '%s\n' "$nta_failed" > "$nta_out/exit_code.tmp"
  mv "$nta_out/exit_code.tmp" "$nta_out/exit_code"
  test "$nta_failed" -eq 0
else
  nta_mode=${1:?smoke, stages or sections}
  nta_gpu=${2:?physical GPU}
  nta_out=${3:?fresh absolute directory}
  [[ "$nta_mode" =~ ^(smoke|stages|sections)$ && "$nta_gpu" =~ ^[0-9]+$ && "$nta_out" == /* ]]
  mkdir -p "$(dirname -- "$nta_out")"
  mkdir "$nta_out"
  nohup setsid bash "$0" worker "$nta_mode" "$nta_gpu" "$nta_out" > "$nta_out/launcher.log" 2>&1 </dev/null &
  printf 'Progress %s\n' "$nta_out"
fi
