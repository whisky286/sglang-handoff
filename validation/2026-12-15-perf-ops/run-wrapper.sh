#!/bin/bash
set +u
source /home/hww/env.sh >/dev/null 2>&1
export PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH
export MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat
export ASCEND_RT_VISIBLE_DEVICES=10,11,12,13
export DEEP_USE_MODE=ops
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
export FT_PORT=31000
export FT_HANDOFF_BUDGET_SECONDS=9000
cd /home/hww/projects/sglang-policy-default
O=/mnt/share/l00899010/sglang-artifacts/npu_ft/perf-ops-$(date +%Y%m%d-%H%M%S)
echo "$O" > /tmp/perf_ops_dir
bash test/manual/ep/run_npu_ft_perf_subset.sh run "$O" > "$O.console.log" 2>&1
