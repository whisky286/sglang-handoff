#!/usr/bin/env bash
# 半天交接：历史功能结论直接引用，只安排尚未测过的实验。
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/../../.." && pwd)
ACTION=${1:-plan}; [ "$#" -eq 0 ] || shift
OUTPUT=${1:-}; [ "$#" -eq 0 ] || shift
[ "$#" -eq 0 ] || exit 2
BASELINE=${FT_SERIAL_SOURCE:-/home/hww/projects/sglang-serial-capacity-baseline}
BASELINE_SHA=10334c884d75160b54c743b3eee304fed0ff993e
BUDGET=${FT_HANDOFF_BUDGET_SECONDS:-12600}
[[ "$BUDGET" =~ ^[1-9][0-9]*$ ]] || exit 2
# 这里只使用整卡采样解析函数；其他case函数在bench入口中调用。
# shellcheck source=npu_ft_handoff_cases.sh
source "$SCRIPT_DIR/npu_ft_handoff_cases.sh"

plan() {
  jq -n --arg serial "$BASELINE" --arg current "$REPO_DIR" --arg baseline_sha "$BASELINE_SHA" '
    def job($id;$mode;$args;$source;$rate;$trigger;$count):
      {id:$id,mode:$mode,args:$args,source:$source,load_rate:$rate,trigger_tokens:$trigger,expected_cases:$count};
    {historical:{status:"已提取，不重复安排",handoff:"6cd31043ab215409951928f5c2d639e63af8996f",
      covered:["六类场景两轮12/12","3轮HCCL保留/销毁对照","存活PID","长请求跨切换"]},
     serial_commit:$baseline_sha,jobs:[
       job("healthy-overhead";"overhead";["--rounds","2","--window","180","--min-samples","30"];$current;"0.2";256;4),
       job("shrink-vs-restart";"recovery";["--rounds","2","--window","120"];$current;"0.05";256;4),
       job("capacity";"capacity";["--rounds","1","--rates","0.1,0.2,0.4","--step","120","--min-samples","30"];$current;"0.05";256;1),
       job("serial-1";"parallel";["--rounds","1"];$serial;"0.05";256;1),
       job("parallel-1";"parallel";["--rounds","1"];$current;"0.05";256;1),
       job("parallel-2";"parallel";["--rounds","1"];$current;"0.05";256;1),
       job("serial-2";"parallel";["--rounds","1"];$serial;"0.05";256;1),
       job("load-low-early";"parallel";["--rounds","1"];$current;"0.05";64;1),
       job("load-low-late";"parallel";["--rounds","1"];$current;"0.05";512;1),
       job("load-high-early";"parallel";["--rounds","1"];$current;"0.1";64;1),
       job("load-high-late";"parallel";["--rounds","1"];$current;"0.1";512;1),
       job("eight-cycles";"reliability";["--case","repeat","--repeat-cycles","8","--rounds","1"];$current;"0.05";256;1),
       job("two-survivors";"topology";["--rounds","1"];$current;"0.05";256;1),
       job("operator-profile";"profile";["--rounds","1"];$current;"0.05";256;1)]}'
}

report() {
  local root=$1 file id mode
  [ -f "$root/plan.json" ] && [ -f "$root/jobs.jsonl" ] || return 1
  : > "$root/measurements.jsonl"
  : > "$root/device-hbm.jsonl"
  while IFS= read -r file; do
    id=$(jq -r .id <<< "$file"); mode=$(jq -r .mode <<< "$file")
    if [ -f "$root/$id/run/summary.json" ]; then
      jq -c --arg id "$id" --arg mode "$mode" '.cases[]|{job:$id,mode:$mode,result:.}' \
        "$root/$id/run/summary.json" >> "$root/measurements.jsonl"
    fi
    if [ "$mode" = recovery ] && [ -d "$root/$id/run" ]; then
      local events
      for events in "$root/$id"/run/recovery-*/events.jsonl; do
        [ -f "$events" ] || continue
        jq -s -L "$SCRIPT_DIR" 'include "npu_ft_handoff_metrics"; shrink_breakdown' "$events" > "${events%events.jsonl}breakdown.json"
      done
    fi
    if [ "$mode" = reliability ]; then
      local sample cycle
      for sample in "$root/$id"/run/reliability-*-repeat/cycle-*/recovered-npu-smi.txt; do
        [ -f "$sample" ] || continue
        cycle=${sample%/recovered-npu-smi.txt}; cycle=${cycle##*/cycle-}
        if hf_device_hbm "$sample" > "$root/hbm-sample.tmp"; then
          jq -nc --arg job "$id" --argjson cycle "$cycle" --slurpfile cards "$root/hbm-sample.tmp" \
            '{job:$job,cycle:$cycle,cards:$cards[0]}' >> "$root/device-hbm.jsonl"
        else
          jq -nc --arg job "$id" --arg source "$sample" '{job:$job,source:$source,error:"整卡HBM未解析，不以进程列替代"}' >> "$root/device-hbm.jsonl"
        fi
      done
    fi
  done < "$root/jobs.jsonl"
  jq -n -L "$SCRIPT_DIR" --slurpfile jobs "$root/jobs.jsonl" --slurpfile plan "$root/plan.json" --slurpfile m "$root/measurements.jsonl" --slurpfile hbm "$root/device-hbm.jsonl" '
    include "npu_ft_handoff_metrics";
    def arm($prefix): [$m[]|select(.job|startswith($prefix))|.result];
    def arm_stats:
      {runs:length,control_seconds:(map(.control_elapsed)|timing_stats),
       stream_max_gap_seconds:(map(.long_request.max_output_gap)|timing_stats),
       main_load_token_per_second:(map(.load_window.output_tokens_per_second)|timing_stats),
       main_load_p95_ttft:(map(.load_window.p95_ttft)|timing_stats),
       main_load_samples:map(.load_window.normal)};
    {execution_complete:(($jobs|map(.id)|sort)==($plan[0].jobs|map(.id)|sort) and all($jobs[];.status=="completed")),
     jobs:$jobs,pending:[$plan[0].jobs[]|.id as $id|select(all($jobs[];.id!=$id))|.id],
     serial_parallel:{serial:(arm("serial-")|arm_stats),parallel:(arm("parallel-")|arm_stats),
       note:"ABBA顺序、相同驱动和负载；每臂2轮，只报中位数与范围，不声称可靠P95/P99。旧串行基线没有内部阶段计时，字段保留null。"},
     healthy_overhead:[$m[]|select(.mode=="overhead")|.result],
     expansion:[$m[]|select(.mode=="parallel")|{job:.job,timings:.result.timings,
       control_elapsed:.result.control_elapsed,overlap:.result.overlap_pass,long:.result.long_request,
       prepare_load:.result.prepare_load,prepare_probe_p95:.result.prepare_probe_p95_latency}],
     shrink_and_restart:[$m[]|select(.mode=="recovery")|{job:.job,arm:.result.arm,recovery_seconds:.result.recovery_seconds,within_observation_window:.result.within_observation_window,load:.result.load}],
     capacity:[$m[]|select(.mode=="capacity")|.result],
     resources:[$m[]|select(.mode=="reliability")|{job:.job,growth:.result.resource_growth}],
     device_hbm:$hbm,
     topology:[$m[]|select(.mode=="topology")|.result],
     profiling:[$m[]|select(.mode=="profile")|.result],
     assessment:"待按交接说明审阅；执行完成不等于性能达标。未采集、低样本和失败结果不得记为通过。"}' > "$root/report.json.tmp"
  mv "$root/report.json.tmp" "$root/report.json"
  printf '结果：%s/report.json；阶段分解见各 recovery-* 的 breakdown.json\n' "$root"
}

case "$ACTION" in
  plan) plan; exit 0 ;;
  report) [ -n "$OUTPUT" ] || exit 2; report "$OUTPUT"; exit 0 ;;
  run) ;;
  *) printf '用法：bash test/manual/ep/run_npu_ft_handoff.sh plan|run [新目录]|report 结果目录\n' >&2; exit 2 ;;
esac
[ "$(uname -s)" = Linux ] || { printf 'run需要NPU机器；plan/report可在本机运行。\n' >&2; exit 2; }
for command in jq timeout git sha256sum; do command -v "$command" >/dev/null || exit 2; done
[ "$(git -C "$BASELINE" rev-parse HEAD)" = "$BASELINE_SHA" ] || { printf '串行基线必须为%s\n' "$BASELINE_SHA" >&2; exit 2; }
git -C "$BASELINE" diff --quiet HEAD || { printf '串行基线有未提交差异。\n' >&2; exit 2; }
git -C "$REPO_DIR" diff --quiet HEAD || { printf '请先提交本轮驱动，记录可复现实验版本。\n' >&2; exit 2; }
git -C "$REPO_DIR" ls-files --error-unmatch test/manual/ep/run_npu_ft_handoff.sh >/dev/null
cd "$REPO_DIR"
OUTPUT=${OUTPUT:-artifacts/npu_ft/handoff-$(date +%Y%m%d-%H%M%S)-$$}
mkdir -p "$(dirname "$OUTPUT")"; mkdir -p "$OUTPUT"
OUTPUT=$(cd "$OUTPUT" && pwd)
plan | jq '{historical:.historical,serial_commit:.serial_commit,jobs:[.jobs[]|select(.id as $i|["capacity","serial-1","parallel-1","parallel-2","serial-2","load-low-early","load-low-late","load-high-early","load-high-late","operator-profile"]|index($i))]}' > "$OUTPUT/plan.json"
: > "$OUTPUT/jobs.jsonl"
date --iso-8601=seconds > "$OUTPUT/start-time.txt"
git rev-parse HEAD > "$OUTPUT/driver-commit.txt"
git status --porcelain=v1 > "$OUTPUT/driver-status.txt"
git -C "$BASELINE" status --porcelain=v1 > "$OUTPUT/serial-status.txt"
cp "$SCRIPT_DIR/npu_ft_handoff_history.json" "$OUTPUT/history.json"
export MODEL_PATH=${MODEL_PATH:-/mnt/share/weights/DeepSeek-V2-Lite-Chat}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-lo} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1000} HCCL_OP_EXPANSION_MODE=AIV
export HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 SGLANG_HOST_IP=127.0.0.1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1
export FT_PORT=${FT_PORT:-31000} FT_TRACE_REQUESTS=0 FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096
export FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 FT_PROBE_TIMEOUT=30
export SGLANG_PROFILE_WITH_STACK=true SGLANG_PROFILE_RECORD_SHAPES=true
START=$SECONDS
CURRENT_JOB=
finish() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "$CURRENT_JOB" ]; then
    jq -nc --arg id "$CURRENT_JOB" --arg mode "$mode" --argjson rc "$rc" \
      '{id:$id,mode:$mode,status:"interrupted",exit_code:$rc}' >> "$OUTPUT/jobs.jsonl"
  fi
  date --iso-8601=seconds > "$OUTPUT/end-time.txt"
  if ! report "$OUTPUT"; then [ "$rc" -ne 0 ] || rc=1; fi
  if [ "$rc" -eq 0 ]; then
    if ! (cd "$OUTPUT"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) > "$OUTPUT/SHA256SUMS"; then rc=1; fi
  fi
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while IFS= read -r job; do
  id=$(jq -r .id <<< "$job"); mode=$(jq -r .mode <<< "$job")
  remaining=$((BUDGET - SECONDS + START))
  if [ "$remaining" -le 0 ]; then
    jq -nc --arg id "$id" --arg mode "$mode" '{id:$id,mode:$mode,status:"budget_exhausted"}' >> "$OUTPUT/jobs.jsonl"
    report "$OUTPUT"; exit 124
  fi
  mkdir "$OUTPUT/$id"
  CURRENT_JOB=$id
  source_dir=$(jq -r .source <<< "$job")
  expected=1; case "$id" in serial-*) expected=0 ;; esac
  args=(); while IFS= read -r arg; do args+=("$arg"); done < <(jq -r '.args[]' <<< "$job")
  command_line=(env "FT_SERVING_SOURCE=$source_dir" "FT_EXPECT_PARALLEL=$expected"
    "FT_LOAD_RATE=$(jq -r .load_rate <<< "$job")" "FT_DRAIN_TOKENS=$(jq -r .trigger_tokens <<< "$job")"
    bash "$SCRIPT_DIR/run_npu_ft_bench.sh" "$mode" "${args[@]}" --output "$OUTPUT/$id/run")
  printf '%q ' "${command_line[@]}" > "$OUTPUT/$id/command.txt"; printf '\n' >> "$OUTPUT/$id/command.txt"
  date --iso-8601=seconds > "$OUTPUT/$id/start-time.txt"
  rc=0
  timeout --foreground --signal=TERM --kill-after=30s "$remaining" "${command_line[@]}" \
    > "$OUTPUT/$id/console.log" 2>&1 || rc=$?
  date --iso-8601=seconds > "$OUTPUT/$id/end-time.txt"
  if [ "$rc" -eq 0 ]; then
    jq -e -L "$SCRIPT_DIR" --argjson n "$(jq -r .expected_cases <<< "$job")" \
      'include "npu_ft_handoff_metrics"; root_cases_valid($n)' "$OUTPUT/$id/run/summary.json" >/dev/null || rc=1
    if [ "$mode" = reliability ]; then
      jq -e -L "$SCRIPT_DIR" 'include "npu_ft_handoff_metrics";
        all(.cases[];(.cycles|length)==8) and cleanup_samples_valid' "$OUTPUT/$id/run/summary.json" >/dev/null || rc=1
    fi
  fi
  status=completed; [ "$rc" -eq 0 ] || status=failed
  [ "$rc" -ne 124 ] || status=budget_exhausted
  jq -nc --argjson config "$job" --arg status "$status" --argjson rc "$rc" \
    '$config+{status:$status,exit_code:$rc}' >> "$OUTPUT/jobs.jsonl"
  CURRENT_JOB=
  report "$OUTPUT"
  if [ "$rc" -ne 0 ]; then
    printf '停止在%s，未自动补跑；保留本轮服务和现场。后续任务见report.json。\n' "$id" >&2
    exit "$rc"
  fi
done < <(jq -c '.jobs[]' "$OUTPUT/plan.json")
