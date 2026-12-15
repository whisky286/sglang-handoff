# 附录：shrink 失败在另一组芯片上的独立复测

本附录补充 `REPORT.md` 第二节“只有一次尝试，不能判定可复现性”的判断。正式运行（尝试 D）结束后，使用另一组互不重叠的空闲 die 对 `shrink-vs-restart` 单独复测一次（尝试 E），未改动任何业务代码。

## 配置

- 驱动：`1a82158fc6b3a4dd9674b6bac65f9584534803c9`（仅 `DEEP_USE_MODE` 可覆盖），业务代码仍为 `2c9c328d0e`。
- 设备：`ASCEND_RT_VISIBLE_DEVICES=10,11,12,13`（chip 5 die0/1、chip 6 die0/1），与尝试 D 的 12–15 不重叠。
- 环境：`DEEP_USE_MODE=default`、EP=4、低时延 DeepEP、elastic EPLB、关闭图与调度 overlap；其余变量与交接脚本一致。
- 命令（完整记录见归档内 `handoff-20261215-run3/shrink-retry-1013/retry-command.txt`）：

```bash
env FT_SERVING_SOURCE=/home/hww/projects/sglang-policy-default FT_EXPECT_PARALLEL=1 \
  FT_LOAD_RATE=0.05 FT_DRAIN_TOKENS=256 \
  timeout --foreground --signal=TERM --kill-after=30s 1500 \
  bash test/manual/ep/run_npu_ft_bench.sh recovery --rounds 2 --window 120 \
  --output /home/l00899010/handoff-20261215-run3/shrink-retry-1013/run
```

- 开始：`2026-12-15T20:10:44+08:00`；服务 ready 后注入故障。

## 结果

- 故障注入：对 rank 1 发 SIGKILL，`observed_output_tokens=6`，与 D 相同。
- 故障后约 1 秒：rank 1 `dead`，rank 0/2/3 由 `healthy` 转为 `unhealthy`。
- 首个异常与 D 同类：`eplb/expert_distribution.py` 的 `with_forward_pass` → `model_runner._maybe_rebalance_after_rank_fault`；随后三张存活卡均在 `AclrtSynchronizeStreamWithTimeout(copy_stream)` 超时。
- 错误码：rank 0/2/3 均为 `507015`（D 中为 `507046`），并伴随 `op_api_common.h` 调用失败；`FT observed scheduler exception on rank 0/2/3`。
- `scale_down`：`started=242398.00`，`returned=242408.83`，约 **10.83 s**，HTTP `000`，`curl_exit=52`（Empty reply from server）。
- 驱动结论：`STOP: scale-down response unknown; operation will NOT be resent`，未得到 shrink 恢复耗时，也未继续执行后续臂。

## 对比

| 项目 | 尝试 D（正式） | 尝试 E（复测） |
|---|---|---|
| 设备 | 12,13,14,15 | 10,11,12,13 |
| 故障 | rank 1 SIGKILL | rank 1 SIGKILL |
| 存活卡状态 | 全部 unhealthy | 全部 unhealthy |
| 失败位置 | rebalance 的 copy_stream | rebalance 的 copy_stream |
| 存活卡错误码 | 507046 | 507015 |
| scale_down 响应 | 000 / curl 52 | 000 / curl 52 |
| 响应耗时 | 10.84 s | 10.83 s |

## 结论

两次使用互不重叠的 die、独立重启的服务，均在同一恢复阶段以同一类流超时失败，且 `scale_down` 均在约 10.8 s 后无响应。失败不是单张卡或单次硬件异常，而是当前环境（`DEEP_USE_MODE=default` + EP=4 + elastic EPLB）下可复现的缩容阻塞。

因此：

- `shrink-vs-restart` 仍判 **failed**，没有 shrink 端到端时间与阶段分解。
- 其余依赖恢复路径的 12 项仍为 **not_collected**；复测没有改变 `report.json` 的 `execution_complete=false`。
- 历史 12/12 结论（`DEEP_USE_MODE=ops`）不能用于填补本轮缺口。当前主机 `ops` 路径在 EP=4 下无法起服（`epWorldSize should be 16 Aligned, but got 4`），本轮无法在历史相同模式下复现。

## 证据位置

归档 `handoff-newtests-20261215.tgz` 内：

- `handoff-20261215-run3/shrink-retry-1013/retry-command.txt`
- `handoff-20261215-run3/shrink-retry-1013/console.log`
- `handoff-20261215-run3/shrink-retry-1013/run/recovery-1-shrink/events.jsonl`
- `handoff-20261215-run3/shrink-retry-1013/run/recovery-1-shrink/server/server.log`
- `handoff-20261215-run3/shrink-retry-1013/run/recovery-1-shrink/status-*.json`
