# 2026-12-15 性能子集验收（DEEP_USE_MODE=ops + FT-on）

## 背景
此前交接验收因 `DEEP_USE_MODE=ops` + FT-off 报 `epWorldSize should be 16 Aligned` 而整体切到 `default`。复核确认：弹性场景 deep_ep 已把 `hierarchy` 切到 `fullmesh_v1`，因此 **ops + FT-on 在 EP=4 可用**；ops+FT-off 才是结构性不可用。本轮按用户要求只补性能数据，跳过功能正确性项。

- 被测业务代码：`2c9c328d0e`；驱动 worktree `sglang-policy-default` @ `1a82158f`（基于 `8a6be906f4`，仅 test-only 模式覆盖）。
- 设备：die 10–13（NPU 5/6/7 空闲卡组）。CANN 9.0.0 / torch_npu 2.10.0.post2。
- 服务参数与交接脚本一致：TP=DP=EP=4、DeepEP low_latency、EPLB elasticity_aware、`--disable-cuda-graph --disable-overlap-schedule`、FT-on。

## 实际命令
```bash
source /home/hww/env.sh
export PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH
export MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat
export ASCEND_RT_VISIBLE_DEVICES=10,11,12,13 DEEP_USE_MODE=ops
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 FT_PORT=31000
cd /home/hww/projects/sglang-policy-default
bash test/manual/ep/run_npu_ft_perf_subset.sh run /mnt/share/l00899010/sglang-artifacts/npu_ft/perf-ops-20261215-221639
bash test/manual/ep/run_npu_ft_perf_subset2.sh run /mnt/share/l00899010/sglang-artifacts/npu_ft/perf-ops2-20261215-230725
```
`run_npu_ft_perf_subset*.sh` 是交接驱动的未提交副本，仅把 plan 过滤到本轮子集，未改业务代码。

## 结果：8/9 通过

### parallel / load-*（全部 PASS）
| job | prepare (s) | switch (s) | total (s) | 准备期新请求 | 准备期输出 token | 主负载 normal |
|---|---|---|---|---|---|---|
| parallel-1 | 32.203 | 5.027 | 37.230 | 21 | 462 | 3/3 |
| parallel-2 | 31.120 | 5.090 | 36.210 | 27 | 512 | 3/3 |
| load-low-early (0.05, 64tok) | 31.426 | 4.522 | 35.948 | 27 | 519 | 2/2 |
| load-low-late (0.05, 512tok) | 32.319 | 4.917 | 37.236 | 22 | 480 | 3/3 |
| load-high-early (0.1, 64tok) | 30.736 | 4.964 | 35.700 | 26 | 638 | 4/4 |
| load-high-late (0.1, 512tok) | 32.480 | 4.649 | 37.129 | 27 | 721 | 5/5 |

所有 6 项 `overlap_pass=true`、`switch_admission_pass=true`、`long_spans_switch=true`；`pause_coord_sec≈0.14s`、`commit_sec≈4.7–4.9s`。

### 串行基线（对照）
| job | control_elapsed (s) | overlap_pass | 主负载 normal |
|---|---|---|---|
| serial-1 | 222.52 | false | 0/12 |
| serial-2 | 205.87 | false | 0/11 |

并行相对串行的控制总耗时：约 **36–37s vs 206–223s**（缩短约 5.6–6.2 倍）；串行恢复期间主负载请求全部未正常完成。

### capacity（部分）
四卡、三档速率：
| rate (req/s) | normal/sent | P50 TTFT (s) | qualified |
|---|---|---|---|
| 0.1 | 31/31 | 0.23 | true |
| 0.2 | 31/31 | 0.23 | true |
| 0.4 | 48/48 | 34.96 | false |

**4→3 缩容失败**：`scale_down` 返回 HTTP 000（curl 52）。rank3 在
`apply_fault_tolerance_scale_down` → `eplb_manager.rebalance` → `update_weights_from_disk` →
`npu_format_cast` 报
`RuntimeError: InnerRun ... OPS function error: Identity, error code is 500002`
（底层 `Append atomic_index failed, tilingData size=56, capacity=56`），随后出现
`AclrtSynchronizeStreamWithTimeout(copy_stream) 507046`。三卡与补回四卡数据未采集。

### operator-profile（未采集，连续两次复现）
启动 Profiler 后，rank1/rank3 出现 `AclrtSynchronizeStreamWithTimeout(copy_stream) 507046`，
`NPU MC2 MLP-sync collective failed; entering the FT control loop`，FT 关闭接入，profile 请求失败。
两次独立尝试均在 Profiler 开始阶段失败，判定为 FT + Profiler 在该环境不兼容，保留 `not_collected`。

## 未执行（按约定跳过）
- `healthy-overhead`：已有 default 同模式 4/4 结果；FT-off 臂在 ops 下因 hierarchy EP=16 对齐要求结构上不可用，重跑会产生混模式数据。
- `shrink-vs-restart`：已单独用 ops+FT-on 验证 PASS（restart 91.81s、shrink 12.89s、scale_down HTTP 200、6/6 normal）。
- `eight-cycles`、`two-survivors`：功能正确性项。

## 结论与限制
1. ops + FT-on 在 EP=4 可正常起服、推理和缩容；此前“ops 不可用”的结论仅适用于 FT-off 臂。
2. 并行准备相较串行基线把控制面恢复时间从约 206–223s 降到约 36–37s，并在准备期继续完成 21–27 个新请求。
3. `capacity` 的 4→3 缩容被 EPLB 重平衡与设备恢复冲突阻塞（`Identity 500002`），与 `DEEP_USE_MODE` 无关，需要在业务代码侧修复后重测。
4. `operator-profile` 在 FT-on 下因 MC2 集合通信超时不可采集；若需要算子级数据，应单独关 FT 采样并明确说明。
5. 每项均为 1–2 轮小样本，不构成 P95/P99 或硬件极限结论。

## 证据
- `perf-ops-20261215-221639`：capacity 失败现场（`capacity/`）。
- `perf-ops2-20261215-230725`：8 项通过 + profile 首次失败（`summaries/`、`profile/`）。
- `perf-ops3-20261215-235543`：profile 第二次复现（`profile/`）。
