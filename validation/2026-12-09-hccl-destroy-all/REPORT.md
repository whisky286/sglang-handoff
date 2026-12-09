# NPU FT：旧 HCCL 销毁路径完整故障回归（六场景 × 两轮）

- 日期：2026-12-09
- 被测代码：`6f46754d3`（`parallel-capacity-recovery` 分支；docs-only，业务代码同 `2c9c328d0`，tracked 差异为空）
- 开关：`SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1`（试验性销毁；本轮不改服务默认值）
- 场景：`reliability --case all --repeat-cycles 3 --rounds 2`
- 结论：**12/12 PASS**（root `success=true, passed=12, expected=12`）。所有资源快照退休 HCCL 为 0、无清理错误；12 份 server.log 中 `HcclCommDestroy` 与 `retired resource cleanup failed` 均为 0。repeat 两轮整卡 HBM 在首轮恢复后到第三轮仅增加约 136–139 MiB，GB 级持续增长未复现。

## 环境与命令

- 设备：NPU 0–3（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`），网卡 `lo`，`HCCL_BUFFSIZE=1000`
- 模型：`/mnt/share/weights/DeepSeek-V2-Lite-Chat`，端口 31000
- 其余：`HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630`

```bash
HCCL_DESTROY_DIR="artifacts/npu_ft/hccl-destroy-all-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$HCCL_DESTROY_DIR"
HCCL_DESTROY_RUN_DIR="$HCCL_DESTROY_DIR/run"
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 \
SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 2 \
  --output "$HCCL_DESTROY_RUN_DIR"
```

- 开始：2026-12-09T18:50:15+08:00
- 结束：2026-12-09T19:35:26+08:00（约 45 分钟）
- 脚本退出码：0
- 结果目录：`artifacts/npu_ft/hccl-destroy-all-20261209-185015-2672669/`（外层 console/版本/检查，结果在 `run/`）
- 完整证据：`logs/hccl_destroy_all.tgz.00.part` …（按 `logs/README.txt` 执行 `cat hccl_destroy_all.tgz.*.part > hccl_destroy_all.tgz` 还原）；归档 SHA256 `2a4c786240e99e0fa12fcc30ebd78001c1ebc4d83e8f60a6abfcf811c7481dc8`

## 12 个场景结果

| 轮次 | 场景 | 结果 | 终态 |
|---|---|---|---|
| 1 | normal | PASS | overlap_pass / switch_admission_pass / long_spans_switch 均 true |
| 1 | repeat | PASS | epoch 2/4/6，四卡 healthy |
| 1 | joiner-exit | PASS | aborted_epoch=2，四卡 healthy |
| 1 | timeout | PASS | aborted_epoch=2，四卡 healthy |
| 1 | cancel | PASS | aborted_epoch=2，四卡 healthy |
| 1 | survivor-fault | PASS | rank0/3 healthy，rank1/2 dead |
| 2 | normal | PASS | 同上 |
| 2 | repeat | PASS | epoch 2/4/6，四卡 healthy |
| 2 | joiner-exit | PASS | aborted_epoch=2，四卡 healthy |
| 2 | timeout | PASS | aborted_epoch=2，四卡 healthy |
| 2 | cancel | PASS | aborted_epoch=2，四卡 healthy |
| 2 | survivor-fault | PASS | rank0/3 healthy，rank1/2 dead |

所有场景 `success=true`；所有出现的 `schedulers` 快照 `retired_hccl_groups==0` 且 `resource_cleanup_error==null`（`hccl-destroy-check.txt` = `true`）。

## repeat：整卡 HBM 与资源

整卡 `HBM-Usage(MB)` 换算为 MiB，按卡 0/1/2/3 顺序；rank1 每轮换 PID，不参与同进程增量。

第一轮：

| 阶段 | 卡0 | 卡1 | 卡2 | 卡3 |
|---|---:|---:|---:|---:|
| cycle1 four | 29208 | 28876 | 29149 | 28876 |
| cycle1 recovered | 34202 | 33207 | 34123 | 33849 |
| cycle2 recovered | 34335 | 33207 | 34255 | 33983 |
| cycle3 recovered | 34340 | 33207 | 34260 | 33987 |

第二轮：

| 阶段 | 卡0 | 卡1 | 卡2 | 卡3 |
|---|---:|---:|---:|---:|
| cycle1 four | 29208 | 28876 | 29150 | 28878 |
| cycle1 recovered | 34202 | 33207 | 34122 | 33850 |
| cycle2 recovered | 34336 | 33207 | 34256 | 33983 |
| cycle3 recovered | 34340 | 33207 | 34261 | 33987 |

- 首轮恢复到第三轮恢复，存活卡0/2/3 增量：第一轮 +138/+137/+138 MiB，第二轮 +138/+139/+137 MiB。
- 首次恢复仍有约 5 GiB 整卡跳升（four→cycle1 recovered），之后两轮不再每次增加约 6 GiB；精确分配构成未核对。
- 末轮新 rank1 整卡 33207 MiB；存活卡 34340/34260/33987 MiB，比新 rank1 高约 0.78–1.13 GiB。进程列曾显示约 17GB vs 30GB，那是另一种统计口径，不能当作整卡不均衡。

同 PID 资源增量（`resource_growth`，两轮一致）：

| rank | pid_stable | retired_hccl_growth | thread_growth | fd_growth | rss_growth |
|---|---|---|---|---|---|
| 0 | true | 0 | 0 | 0 | +17.9～18.1 MB |
| 2 | true | 0 | 0 | 0 | -9.3～+10.0 MB |
| 3 | true | 0 | 0 | 0 | -9.5～+9.8 MB |

- 进程统计列 `process_hbm_growth_bytes` 对存活 rank 为约 -12.7 GB（负值），与整卡 +137 MiB 口径不同；本报告以整卡列为准。
- 每轮仅 rank1 换 PID；rank0/2/3 三轮身份不变。

## HCCL 销毁与清理

- repeat 两轮每轮：累计 `destroyed_hccl_groups` = 4/8/12，`retained_hccl_groups` = 0，`retired_hccl_groups` = 0，`resource_cleanup_error=null`。
- 服务日志 epoch4/epoch6：`gloo_destroyed=8/12 hccl_destroyed=8/12 buffers_released=2/3 retained_hccl=0`。
- 12 份 server.log：`HcclCommDestroy` 命中 0，`retired resource cleanup failed` 命中 0。
- 故障注入仍有预期的 507046 / Traceback，不能写成整份日志无错误。

## 请求与切换

- repeat 两轮六条跨恢复长请求：均 HTTP 200、`outcome=normal`、512 token、`finish=length`、`error=false`、`curl_exit=0`；最大输出间隔 4.74–5.17 秒。
- repeat 切换：prepare 29.6–31.6 s，switch 4.73–5.17 s，pause_coord 0.125–0.138 s，epoch 2/4/6。
- normal 两轮：prepare 30.79/30.69 s，switch 4.60/5.01 s，pause_coord 0.138/0.135 s；准备期间完成 27 个新请求、523/527 token；1536-token 长请求 HTTP 200 normal，最大间隔 4.60/5.01 s。

## 限制

- 每组/每轮为单次观测，不能外推长期稳定性。
- 首次恢复约 5 GiB 整卡跳升的分配构成未核对；整卡与进程列统计口径不同，不能互换。
- 本轮只验证销毁路径功能与 repeat 显存斜率；是否改默认开关需由本机结合完整回归再判断，本报告不据此改默认值。
- 证据为运行方回传，未在本机重新执行 NPU 或模型。
