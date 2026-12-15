# 2026-12-15 交接缺项验收（8a6be906f4）

## 本目录内容

- `REPORT.md`：完整执行记录（七个问题的逐项结论、失败现场、合规说明）。
- `actual-command.txt` / `driver-commit.txt` / `driver-patch.txt`：实际命令与测试驱动改动。
- `report.json`、`jobs.jsonl`、`plan.json`、`history.json`、`measurements.jsonl`：运行台账。
- `summaries/`、`summary-*.json`、`breakdown-*.json`、`events-*.jsonl`、`failure-*.json`：各轮指标与缩容失败现场。
- `logs/`：完整运行时压缩包分卷与 `README.txt`（重组方法及 SHA256）。

## 范围与结论摘要

- 基线版本：`8a6be906f46a623d69d2273679612efdfe3596b3`（`parallel-capacity-recovery`，2026-12-15 10:32:45 +0800）。
- 串行基线：`/home/hww/projects/sglang-serial-capacity-baseline` @ `10334c884d75160b54c743b3eee304fed0ff993e`，tracked 干净。
- 只执行 `test/manual/ep/README_npu_ft_handoff.md` 列出的 14 项新实验；历史六类 12/12、三轮 HCCL 保留/销毁对照、存活 PID、长请求跨切换等结论直接引用 handoff `6cd3104`，本轮未重跑。
- 本轮实际执行 25 分钟（`2026-12-15T19:35:43+08:00` 起），完成 `healthy-overhead`；`shrink-vs-restart` 的缩容臂失败，套件按 fail-fast 停止并保留现场，其余 12 项未执行。
- **没有修改 `python/` 业务代码。** 仅对测试驱动做了可覆盖 `DEEP_USE_MODE` 的最小改动（见下）。

## 关键环境偏差：DEEP_USE_MODE=default

本机 2026-12-15 环境下，默认的 ops 路径在 EP=4 起服时失败：

```
aclnnMoeDistributeDispatchV4 failed, error code is 561002
epWorldSize should be 16 Aligned, but got 4.
  (moe_distribute_dispatch_v2_tiling.cpp:751)
```

这与 `README_npu_rank_recovery.md` 记录的“EP=4 需 `DEEP_USE_MODE=default`”一致，属于环境/算子限制，不是本轮业务代码回归。为让 EP=4 起服，在独立 worktree `/home/hww/projects/sglang-policy-default`（detached，基于 `8a6be906f`）提交了仅测试驱动提交 `1a82158fc6b3a4dd9674b6bac65f9584534803c9`：

```diff
-  env ... DEEP_USE_MODE=ops ...
+  env ... DEEP_USE_MODE=${DEEP_USE_MODE:-ops} ...
```

`python/`、`test/manual/ep/run_npu_ft_handoff.sh`、case 脚本均未改动；驱动差异已随包提交（`result-*/driver-working-tree.diff`）。因此本轮的 `ops/MC2` 结论不适用：本轮全部服务运行在 `DEEP_USE_MODE=default` 下。

环境：sg144，NPU6/7 的 4 个 die（逻辑 12–15），DeepSeek-V2-Lite-Chat，TP=DP=EP=4，`torch 2.10.0+cpu` / `torch_npu 2.10.0.post2` / `deep_ep 1.0.0+7a396def.cann.9.0.0.b237`，端口 31000，内核 5.10.0-216.0.0.115.oe2203sp4。

## 实际执行

```bash
cd /home/hww/projects/sglang-policy-default
export FT_SERIAL_SOURCE=/home/hww/projects/sglang-serial-capacity-baseline
export PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH
export MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat
export ASCEND_RT_VISIBLE_DEVICES=12,13,14,15
export DEEP_USE_MODE=default
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000
export FT_PORT=31000 FT_HANDOFF_BUDGET_SECONDS=12600
bash test/manual/ep/run_npu_ft_handoff.sh run
```

结果目录：`handoff-20261215-193543-2401555`（完整原始目录保留在 sg144：
`/mnt/share/l00899010/sglang-artifacts/npu_ft/handoff-20261215-193543-2401555`，约 149 MB）。

## 七个问题的结论

### 1. 普通推理开销（本轮实测）— completed

`healthy-overhead` 4/4 case 成功，成功率均 100%，负载 0.2 req/s × 180 s，每臂 36–37 个正常样本（不足可靠尾延迟结论）。

| 臂 | 轮次 | tokens/s | P95 TTFT | P95 TPOT | P50 E2E | P95 E2E |
|---|---|---|---|---|---|---|
| FT off | 1 | 49.18 | 0.160 s | 0.0866 s | 18.95 s | 22.23 s |
| FT off | 2 | 49.19 | 0.150 s | 0.0868 s | 18.88 s | 22.26 s |
| FT on | 1 | 47.84 | 0.240 s | 0.1214 s | 28.12 s | 31.10 s |
| FT on | 2 | 48.12 | 0.240 s | 0.1178 s | 27.43 s | 30.25 s |

两轮中位数变化（on vs off）：输出吞吐 **-2.5%**（49.19 → 47.98 tokens/s）；P95 TTFT **+55%**（0.155 → 0.240 s）；P95 TPOT **+38%**（0.0867 → 0.1196 s）；P50 E2E **+47%**（18.92 → 27.78 s）。样本数不足以给可靠 P95/P99，上述仅作本轮观测，不外推。

### 2. 故障处置收益（本轮实测，缩容臂失败）— 阻塞/未完成

`shrink-vs-restart` 的固定窗口失败数：重启臂完成 1 轮后即被判 failed，缩容臂在第 1 轮失败，套件停止。

- 重启臂 `recovery-1-restart`：故障到新 16-token 请求完成 **80.05 s**，在 120 s 观察窗内；检测 0.84 s，满足全部隔离条件 1.87 s（`breakdown.json`）。
- 缩容臂 `recovery-1-shrink`：`scale_down` 提交后 **10.84 s** 返回 HTTP 000（curl exit 52，空回复）；三个存活 rank（0/2/3）在 `_maybe_rebalance_after_rank_fault` 中报
  `AclrtSynchronizeStreamWithTimeout(copy_stream) 507046 / Stream synchronize timeout 10000ms`，
  服务随后被清理进程树结束。`service_recovery_seconds = null`，**不能记为通过或 0**。
- 失败现场：`result-20261215-193543/shrink-vs-restart/run/recovery-1-shrink/`（含 `failure.json`、`server-tail-at-failure.log`、`breakdown.json`、scale-down 请求/响应）。该 507046 现象与之前“准备期杀存活成员拖垮其余 NPU 流”的已知问题一致；在 default DeepEP 模式下本轮可复现。
- 结论：**缩容 vs 重启的恢复时间收益本轮无法给出**（缩容路径阻塞）。重启臂 80.05 s 为单轮观测。

### 3. 容量变化 — not collected

`capacity` 未执行（套件在上一项失败后停止）。无最高已验证请求率、无三卡/四卡比例数据。

### 4. 并行恢复收益 — not collected

`serial-1`、`parallel-1`、`parallel-2`、`serial-2` 均未执行。

### 5. 规模与请求长度 — not collected

`load-low-early/late`、`load-high-early/late`、`two-survivors` 均未执行。

### 6. 资源趋势 — not collected

`eight-cycles` 未执行；无八轮 HBM/线程/FD/RSS/退休计数。

### 7. 算子分析 — not collected

`operator-profile` 未执行；无 CPU/NPU trace。

## 历史引用（未重跑）

- HCCL 销毁完整六类场景两轮 12/12 通过、三轮保留/销毁对照、存活 PID、长请求跨切换：引用 `sglang-handoff` commit `6cd3104`（2026-12-09，NPU 0–3，`DEEP_USE_MODE=ops`）。
- 这些历史结论基于不同的设备号（0–3）和 ops 模式；本轮环境已改为 NPU 12–15 且 default 模式，**不能直接等同**。

## 包内文件

- `result-20261215-193543/`：本轮结果（精简包：ledger、summary/breakdown/events、console/server 日志尾部、launch-command、npu-smi；原始 `load/requests` SSE、trace 未打入，保留在 sg144 原目录）。
- `failure-20261215-190622-1578202/`：第一次尝试失败现场（NPU7 die1 残留 12.5 GB 未及时回收，内存不均衡）。
- `failure-20261215-191104-1669161/`：第二次尝试失败现场（ops 路径 EP=4 `epWorldSize should be 16 Aligned`）。
- `evidence-20261215.tgz.*`：上述三项的压缩分卷（SHA256 见 `SHA256SUMS`）。

## 未完成项

`capacity`、`serial-1`、`parallel-1`、`parallel-2`、`serial-2`、`load-low-early`、`load-low-late`、`load-high-early`、`load-high-late`、`eight-cycles`、`two-survivors`、`operator-profile` 共 12 项：**pending**，因缩容臂 507046 失败按 fail-fast 停止，未自动补跑。
