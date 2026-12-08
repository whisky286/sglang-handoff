# NPU FT：旧 HCCL 保留／销毁对照（repeat 三轮）

- 日期：2026-12-09
- 被测代码：`0405deed9`（`parallel-capacity-recovery` 分支；在锁修复 `2c9c328d0` 之上的 docs-only 提交，代码与 `2c9c328d0` 相同）
- 对比开关：`SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=0`（保留，默认）vs `=1`（试验性销毁）
- 场景：`reliability --case repeat --repeat-cycles 3 --rounds 1`
- 结论：两组均 **1/1 PASS**。保留组存活 rank 显存随每次恢复单调上涨；销毁组不再上涨并回落，退休 HCCL 计数归零、无清理错误。销毁路径仍是试验性，服务默认值未改。

## 环境与命令

- 设备：NPU 0–3（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`），网卡 `lo`，`HCCL_BUFFSIZE=1000`
- 模型：`/mnt/share/weights/DeepSeek-V2-Lite-Chat`，端口 31000
- 其余：`HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630`
- 两组依次启动独立服务，各恢复三次；开关 0 为保留、1 为销毁。

```bash
for hccl_cleanup in 0 1; do
  PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
  MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
  HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 \
  SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
  SGLANG_NPU_FT_DESTROY_RETIRED_HCCL="$hccl_cleanup" \
  FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
  FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
  FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
  bash test/manual/ep/run_npu_ft_bench.sh reliability \
    --case repeat --repeat-cycles 3 --rounds 1 \
    --output "$RESOURCE_COMPARE_DIR/hccl-$hccl_cleanup"
done
```

- 开始：2026-12-09 03:10:28（目录时间戳）
- 结束：2026-12-09 03:21:40，脚本退出码 0
- 结果目录：`artifacts/npu_ft/hccl-compare-20261209-031028-3372419/`（`hccl-0`、`hccl-1`、`resource-growth.jsonl`、`hccl-destroy-check.txt`）
- 完整证据打包：`logs/hccl_compare.tgz.00.part` … `.06.part`（按 `logs/README.txt` 执行 `cat hccl_compare.tgz.*.part > hccl_compare.tgz` 还原；含原始 npu-smi、/proc、PID、server.log、SSE、各轮 summary、控制台记录）
- 顶层另附：`summary-hccl-0.json`、`summary-hccl-1.json`、`resource-growth.jsonl`、`hccl-destroy-check.txt`、`console.log`、`code-head.txt`、`code-status.txt`

## 结果：两组均通过

| 组 | 开关 | 结果 | 恢复轮次 | 最终成员 |
|---|---|---:|---|---|
| hccl-0 | 保留（0） | 1/1 PASS | epoch 2/4/6 | rank0–3 全 healthy |
| hccl-1 | 销毁（1） | 1/1 PASS | epoch 2/4/6 | rank0–3 全 healthy |

销毁组检查：`all(.cycles[].resources.schedulers[]; .retired_hccl_groups==0 and .resource_cleanup_error==null)` → `true`。

## 显存：保留组单调上涨，销毁组回落

存活 rank2/3 的进程显存（npu-smi `Process memory`，GB 十进制；每轮 “four” 阶段为恢复前四卡状态）：

| 阶段 | hccl-0 保留 rank2/3 | hccl-1 销毁 rank2/3 |
|---|---:|---:|
| cycle1 four | 27.32 | 27.32 |
| cycle2 four | 34.64 | 30.43 |
| cycle3 four | 41.12 | 24.15 |
| 最终 recovered | 47.59 | 17.73 |

rank0 同向：保留组 cycle1 four 27.32 → 最终 32.67 GB；销毁组 cycle1 four 27.32 → 最终 17.75 GB。rank1 每轮被缩容后重启，两组新进程均约 30.38 GB（30,388 MB），不参与上述存活增量比较。

原始 npu-smi 可核对：销毁组 cycle3 recovered 时 rank0/2/3 为 16932/16911/16911 MB，而 cycle1 four 为 26058/26056/26056 MB。

## 退休 HCCL 与清理

| 轮次 | hccl-0 保留 | hccl-1 销毁 |
|---|---|---|
| cycle1 | retired=4, retained=4, destroyed=0 | retired=0, retained=0, destroyed=4 |
| cycle2 | retired=8, retained=8, destroyed=0 | retired=0, retained=0, destroyed=8 |
| cycle3 | retired=12, retained=12, destroyed=0 | retired=0, retained=0, destroyed=12 |

- 销毁组服务日志 epoch4/epoch6：`gloo_destroyed=8/12 hccl_destroyed=8/12 buffers_released=2/3 retained_hccl=0`，`last_error=null`。
- 销毁组 server.log 中 `HcclCommDestroy` 错误计数为 0。
- 两组 Gloo 退休计数均为 0，Buffer 已释放。

## 切换与请求

| 组 | prepare_sec | switch_sec | pause_coord_sec | total_sec |
|---|---:|---:|---:|---:|
| hccl-0 c1/c2/c3 | 28.53 / 28.74 / 28.73 | 4.36 / 4.65 / 4.68 | 0.135 / 0.135 / 0.134 | 32.89 / 33.40 / 33.40 |
| hccl-1 c1/c2/c3 | 30.08 / 29.52 / 29.58 | 4.48 / 5.01 / 4.69 | 0.132 / 0.129 / 0.127 | 34.56 / 34.53 / 34.28 |

- 两组每轮长请求均 HTTP 200、`outcome=normal`、512 输出 token、`finish=length`、`error=false`、`curl_exit=0`。
- 最大输出间隔（切换暂停）：保留组 4.36–4.67 s，销毁组 4.47–5.02 s，量级一致。
- 各轮最终 `running=0`、`waiting=0`、`paused=false`。

## 限制与说明

- 本对照每组只跑了 1 轮（3 次恢复），是单次观测，不是统计结论。
- 销毁组最终显存低于初始四卡基线（17.73 vs 27.32 GB），回落幅度和“低于基线”的精确记账尚未完全解释；原始 npu-smi 已附，可独立复核。不能据此宣称所有原生资源已释放或物理显存零增长。
- 销毁组 rank0/2/3 约 17 GB、重启的 rank1 约 30 GB，存在明显不均衡；本轮功能与请求均正常，但长期稳定性未验证。
- `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL` 仍为试验性路径，服务默认值未改（默认保留）。
- 证据为运行方回传，未在本机重新执行 NPU 或模型。
