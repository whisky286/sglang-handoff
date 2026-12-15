# NPU FT 交接新实验：2026-12-15 执行记录

- 执行日期：2026-12-15
- 请求的被测点：`8a6be906f4`（`parallel-capacity-recovery`）
- 实际测试驱动：`1a82158fc6b3a4dd9674b6bac65f9584534803c9`。基于 `8a6be906f4` 的临时 worktree，只改了 `test/manual/ep/run_npu_ft_bench.sh` 两处启动环境：`DEEP_USE_MODE=ops` → `DEEP_USE_MODE=${DEEP_USE_MODE:-ops}`。业务代码 `python/` 未改动。
- 实际入口：`test/manual/ep/run_npu_ft_handoff.sh run`，`FT_HANDOFF_BUDGET_SECONDS=12600`
- 结果目录：`artifacts/npu_ft/handoff-20261215-193543-2401555/`
- 执行结论：**未完成**。`healthy-overhead` 完成 4/4 轮；`shrink-vs-restart` 仅 restart 臂完成 1 轮，shrink 臂第一次缩容失败；其余 12 项未执行。`report.json` 为 `execution_complete=false`，`pending` 列出 12 项。

## 环境与命令

- 设备：`ASCEND_RT_VISIBLE_DEVICES=12,13,14,15`（物理 12–15，即 NPU6/NPU7 的四个 die）。0–11 被 vLLM 长期占用，无法使用 0–3；运行前与运行中 `npu-watch.log` 记录这四个 die 只有本轮 4 个 sglang scheduler。20:11 起另一个 sglang 作业占用物理 10–13，发生在本轮 19:59 失败退出之后，未影响本轮。
- 模型：`/mnt/share/weights/DeepSeek-V2-Lite-Chat`；端口 31000；`HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000`
- 版本：CANN 9.0.0，torch_npu 2.10.0.post2，deep_ep 1.0.0+7a396def.cann.9.0.0.b237，npu-smi 26.1.1.1，内核 5.10.0-216
- 关键环境偏差：`DEEP_USE_MODE=default`。当前主机 `ops` 路径在同配置 EP=4 下直接拒绝服务（`aclnnMoeDistributeDispatchV4 ... 561002, epWorldSize should be 16 Aligned, but got 4`），见尝试 B；`default` 路径可正常起服务与生成。

实际命令（完整记录见 `actual-command.txt`）：

```bash
cd /home/hww/projects/sglang-policy-default
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 DEEP_USE_MODE=default \
HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
FT_PORT=31000 FT_HANDOFF_BUDGET_SECONDS=12600 \
bash test/manual/ep/run_npu_ft_handoff.sh run
```

- 开始：2026-12-15T19:35:43+08:00
- 结束：2026-12-15T19:59:29+08:00（约 24 分钟，远未到 3.5 小时预算；脚本按设计在失败处停止，不自动补跑）
- 脚本退出码：1

## 历史证据的引用（本轮未重跑）

以下直接引用 `handoff 6cd31043` / `2026-12-09-hccl-destroy-all`，仅适用于单机 NPU、DeepSeek-V2-Lite-Chat、TP=DP=EP=4、MC2/ops、关闭图和调度 overlap、显式开启旧 HCCL 销毁的版本：

| 项目 | 引用结论 |
|---|---|
| 4→3→4 功能 | 六类场景两轮，12/12 PASS |
| 准备期接单 | 两个 normal 各完成 27 个短探针，输出 523/527 token |
| 存活 Scheduler | 两组同服务三次恢复，存活 PID/启动时间不变 |
| 旧请求跨恢复 | normal 两条 1536-token、repeat 六条 512-token 长流完成 |
| 恢复分段 | normal prepare 30.793/30.689 s，switch 4.595/5.013 s，总 35.388/35.702 s；八次切换约 4.6–5.2 s |
| 输出停顿 | normal 最大输出间隔 4.60/5.01 s；repeat 4.74–5.17 s |
| 失败准备 | exit/timeout/cancel 返回 503/408/409，清理后可再次补卡 |
| 旧 HCCL 趋势 | repeat 两轮整卡 HBM 首末仅 +137–139 MiB，线程/FD 不增长 |

本轮的新结果不能替代上述历史结论，历史结论也不能替代本轮（尤其 `DEEP_USE_MODE=default` 与 12–15 设备差异）。

## 一、普通推理开销（healthy-overhead）

同一版本四卡，FT 关/开各两轮，奇偶轮交换顺序，每次 180 s、0.2 请求/s、256 输入/256 输出。四轮均 `success_rate=1`，样本 36–37，`enough_samples=true`，客户端最大发包延迟 0.04–0.05 s。

| 轮次 | FT | 正常/发送 | tokens/s | P50 TTFT | P95 TTFT | P50 TPOT | P95 TPOT | P50 E2E | P95 E2E |
|---|---|---|---|---|---|---|---|---|---|
| 1-off | 关 | 37/37 | 49.184 | 0.110 | 0.160 | 0.0738 | 0.0866 | 18.950 | 22.230 |
| 2-off | 关 | 36/36 | 49.193 | 0.110 | 0.150 | 0.0736 | 0.0868 | 18.880 | 22.260 |
| 1-on | 开 | 36/36 | 47.838 | 0.160 | 0.240 | 0.1096 | 0.1214 | 28.120 | 31.100 |
| 2-on | 开 | 36/36 | 48.121 | 0.180 | 0.240 | 0.1067 | 0.1178 | 27.430 | 30.250 |

两轮中位数：

| 指标 | FT 关 | FT 开 | 变化 |
|---|---|---|---|
| 主负载 tokens/s | 49.189 | 47.979 | −2.46% |
| P50 TTFT | 0.110 s | 0.170 s | +54.5% |
| P50 TPOT | 0.0737 s | 0.1082 s | +46.7% |
| P50 E2E | 18.915 s | 27.775 s | +8.86 s（+46.8%） |
| P95 E2E | 22.245 s | 30.675 s | +37.9% |

观察：开启 FT 后主负载吞吐略降（约 2.5%），而单请求延迟明显变长。两轮方向一致，但每组仅 36–37 个样本，不能据此给出可靠的 P95/P99 开销结论；也没有隔离出是哪一段 FT 逻辑导致延迟增加。表中 `on` 组每轮都使用独立重启的服务，顺序为 ABBA（off/on、on/off），已尽量抵消启动顺序影响，但仍不能排除服务重启间的状态差异。

## 二、故障处置收益（shrink-vs-restart）

配置：相同触发（对 rank 1 Scheduler 发 SIGKILL）与 0.05 请求/s 固定负载，每臂观察 120 s，两轮。实际只跑了第 1 轮。

### restart 臂（完成）

- 故障信号：`fault_at=241179.99`（`/proc/uptime`，下同）
- 检测：`detection_seconds=0.71`；故障隔离条件满足：`incident_ready_seconds=2.01`
- 停旧服务：15.82 s；新实例启动到 ready：59.50 s
- 到新 16-token 请求完成：**80.05 s**（`within_observation_window=true`）
- 固定窗口负载：发送 6，正常 3，`transport_error` 3，成功率 50%，主负载 3.975 tokens/s；P50 TTFT 0.18 s，P50 E2E 26.30 s；最大发包延迟 0.03 s；仅 3 个正常样本

该臂恢复的是**四卡整实例**，不是缩容后的三卡。

### shrink 臂（失败，未得到恢复耗时）

- 故障注入：rank 1 被 SIGKILL，`observed_output_tokens=6`
- 1 秒内状态：rank 1 `dead`，rank 0/2/3 随后全部 `unhealthy`
- `scale_down` 控制请求：`scale-down_started=241408.68`，`scale-down_returned=241419.52`，HTTP `000`，`curl_exit=52`（Empty reply from server）。约 10.8 s 未拿到控制响应。
- 服务端：rank 3（Device 3，物理 chip 7 die 1）在 EPLB `expert_distribution._on_forward_pass_end` 的 `torch.zeros(...)` 处先报 `507015` aicore 异常（`The DDR address of the MTE instruction is out of range`）；随后 rank 0/2/3 均在 `model_runner._maybe_rebalance_after_rank_fault` 的 `AclrtSynchronizeStreamWithTimeout(copy_stream)` 上以 `507046`（`Stream synchronize timeout`，10 s）失败。
- 控制面最终：`scale_down epoch=1 acked=[] failed={0,2,3}`，服务日志 `NPU FT scale-down recovery failed`，驱动记 `STOP: scale-down response unknown; operation will NOT be resent`。
- 因此本轮没有 shrink 的端到端恢复时间、阶段分解或失败请求数。

结论：在当前环境（`DEEP_USE_MODE=default`、EP=4、elastic EPLB）下，**第一次缩容即在存活成员 rebalance 阶段失败**。这可能是本轮环境/DeepEP 路径差异触发的真实缺陷，也可能是单次硬件/内核异常；只有一次尝试，不能判定可复现性。restart 臂的 80 s 只能说明整实例重启路径可用，不能用于证明缩容收益。

## 三～七：未采集

脚本按指南在失败处停止，以下项目状态均为 `not_collected`（`report.json.pending`）：

| 项目 | 状态 |
|---|---|
| `capacity`（四/三/补回四卡速率网格） | not_collected |
| `serial-1` / `parallel-1` / `parallel-2` / `serial-2` | not_collected |
| `load-low-early` / `load-low-late` / `load-high-early` / `load-high-late` | not_collected |
| `eight-cycles`（八轮资源趋势） | not_collected |
| `two-survivors`（4→3→2→4） | not_collected |
| `operator-profile`（CPU/NPU trace） | not_collected |

因此：容量保留率、并行恢复收益、规模/请求长度影响、八轮 HBM 趋势、算子热点均无本轮数据，不得用历史 12/12 或 restart 臂结果代替。

## 失败现场与尝试记录

同一天的较早尝试（均在 `DEEP_USE_MODE` 修正前，未产生有效实验数据）：

| 尝试 | 目录 | 失败原因 |
|---|---|---|
| A 19:06 | `handoff-20261215-190622-1578202` | 起服务失败：`The memory capacity is unbalanced`，`pre_model_load_memory=48.14` vs `local_gpu_memory=60.93`（疑似上一轮进程未完全回收） |
| B 19:11 | `handoff-20261215-191104-1669161` | `aclnnMoeDistributeDispatchV4` 561002，`epWorldSize should be 16 Aligned, but got 4`（`ops` 路径拒绝 EP=4） |
| C 19:35:51 | `handoff-20261215-193551-2404070` | 重复启动，端口 31000 已被尝试 D 占用，立即停止 |
| D 19:35:43 | `handoff-20261215-193543-2401555` | 本轮正式运行；`shrink-vs-restart` 失败，见第二节 |

所有目录均保留原样，未清理、未改写；失败时保留的服务进程已随 runner 退出，端口与设备已释放。

## 证据文件

- 顶层：`report.json`、`jobs.jsonl`、`plan.json`、`history.json`、`device-hbm.jsonl`、`measurements.jsonl`、`start-time.txt`、`end-time.txt`
- 逐轮：`healthy-overhead/run/overhead-{1,2}-{off,on}/summary.json` 与原始 `requests.json`、`stream.sse`、`result.json`
- 恢复：`shrink-vs-restart/run/recovery-1-restart/{summary,breakdown,events}.json*`；失败臂 `recovery-1-shrink/{events,status-at-failure,scale-down.http,scale-down.stderr,server/server.log}`
- 运行环境：各 job 的 `manifest.json`、`runtime-env.txt`、`system.txt`、`requirements.txt`、`npu-smi.txt`
- 完整归档：`logs/handoff-newtests-20261215.tgz.*.part`，按 `logs/README.txt` 执行 `cat handoff-newtests-20261215.tgz.*.part > handoff-newtests-20261215.tgz` 后解包

## 合规说明

- 未修改业务代码；主仓库 `parallel-capacity-recovery` 仍为 `8a6be906f4`，tracked 差异为空。
- 唯一的测试驱动改动在独立 worktree 的提交 `1a82158fc`，仅让 `DEEP_USE_MODE` 可由环境覆盖，用于规避当前主机 `ops` 路径的 EP=4 限制。
- 历史结论只引用、未重跑旧验收；未完成项均标记为 `not_collected`/`failed`，没有填 0 或填成功。
- 本轮未在 NPU 上访问外部大模型。

> 补充：已在另一组互不重叠的 die（10–13）独立复测 shrink，同一阶段同以 copy_stream 流超时失败；见 [APPENDIX-retry-reproducibility.md](APPENDIX-retry-reproducibility.md)。
