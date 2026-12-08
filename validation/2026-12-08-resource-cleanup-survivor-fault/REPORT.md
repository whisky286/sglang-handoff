# 3a701cd52 通信资源回收：survivor-fault 回归（A/B 已定位）

日期：2026-12-08（实机）
被测提交：`3a701cd52dc158d92395e9fd18b6c2fb313c2ae4`（回收并行恢复中的退休通信资源）
对照提交：`ae3a577c3ef96ec91ac09efe42b452b1a39b7c9c`（仅文档，代码同 `12740d8aa`）
环境：单机 4 卡 `0,1,2,3`，DeepSeek-V2-Lite-Chat，端口 31000，关闭图，`HCCL_SOCKET_IFNAME=lo`，`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512`。

## 结论

`3a701cd52` 引入的退休 Gloo 组销毁在 survivor-fault 的第二次缩容（epoch 3）上确定性触发
`RuntimeError: dictionary changed size during iteration`，位置是 `torch_npu.npu.stop_device`
内部对 `torch.distributed` 全局 `_pg_map` 的迭代：

```
scheduler.py:4636 _recover_npu_fault_tolerance_scale_down
model_runner.py:1946 recover_npu_device_for_fault_tolerance_scale_down
torch_npu/npu/_recovery.py:78  for pg in _pg_map:
RuntimeError: dictionary changed size during iteration
```

同一环境、同一命令在 `ae3a577c3` 上 survivor-fault 两轮 **2/2 PASS**，因此回归由
`3a701cd52` 的 `dist.destroy_process_group` 路径引入，不是环境偶发。

## 复现与 A/B

| 运行 | 提交 | 命令 | 结果 |
|---|---|---|---|
| 全场景 | `3a701cd52` | `reliability --case all --repeat-cycles 3 --rounds 2` | normal/repeat/joiner-exit/timeout/cancel PASS；survivor-fault FAIL，fail-fast 退出 |
| 单独重跑 | `3a701cd52` | `reliability --case survivor-fault --rounds 2` | FAIL（两轮均失败） |
| A/B 对照 | `ae3a577c3` | `reliability --case survivor-fault --rounds 2` | **2/2 PASS**，两轮最终 rank0/3 healthy、rank1/2 dead、epoch 3 |

三次 `3a701cd52` 运行都在 epoch 3 的第二次缩容失败：

- 全场景首轮：rank0 失败，rank3 成功。
- 单独重跑：rank0 与 rank3 均失败；控制面返回
  `FT command completed: command=scale_down epoch=3 acked=[] failed={3: ..., 0: ...}`。
- 客户端看到 `second-scale-down` HTTP `000`、curl exit 52（空回复），事件时间线为
  `attempt 503` → `second-scale-down_started` → 约 306 秒后 `second-scale-down_returned http=000`。

## 资源回收本身的有效性（同一次全场景运行）

normal/repeat/joiner-exit/timeout/cancel 均通过，repeat 的资源断言通过：

- 每次恢复后各存活 rank `retired_gloo_groups=0`、`retired_buffers=0`、`retired_hccl_groups=4`（HCCL 按设计保留）。
- cleanup 日志：epoch 4 `gloo_destroyed=8 buffers_released=2 retained_hccl=8`；
  epoch 6 `gloo_destroyed=12 buffers_released=3 retained_hccl=12`。
- repeat 的 `resource_growth`（同 PID）：allocated/reserved 增量 0，fd 增量 0；
  retired 对象 +8、retired HCCL 组 +8、RSS +40/60/65 MB、线程 +24。
  即 Gloo 与 DeepEP buffer 已回收，HCCL 组按当前默认仍随轮次累积。

normal 摘要：prepare 28.71 秒、switch 4.44 秒，准备内完成 25 个新请求、输出 459 token，
`overlap_pass=true`、`long_spans_switch=true`。

## 归因与建议

`3a701cd52` 之前 survivor-fault 通过；新增代码在 `rebuild_survivor_groups` 中把旧
`mlp_sync_group` 记入 `retired_gloo_groups`，随后 `_cleanup_replaced_mlp_groups()` 调用
`dist.destroy_process_group(group)`。该调用会修改 `torch.distributed._world.pg_map`。
下一次缩容的 `torch_npu.npu.stop_device` 正在遍历同一个 `_pg_map`，观测到字典大小变化。

建议方向（供修复者判断）：

1. 把退休 Gloo 组销毁移出缩容/设备恢复关键路径，至少在 `stop_device` 前后不修改 `_pg_map`；
   例如延迟到 `restart_device` + `reinit_process_group` 完成之后、或下一个稳定窗口。
2. 若必须在恢复流程内销毁，先对 `_pg_map` 做快照式处理，或与设备恢复串行化并加锁，
   避免与 torch_npu 的 `_pg_map` 迭代并发。
3. 修复后需重跑 `--case all --repeat-cycles 3 --rounds 2`，确认 12/12 且 repeat 资源断言仍通过。

## 证据文件

- `logs/survivor-fault-first-run-server.log.gz`：全场景首轮失败现场（rank0 栈）。
- `logs/survivor-fault-second-run-server.log.gz`：单独重跑失败现场（rank0/3 栈）。
- `logs/survivor-fault-events.jsonl`：首轮事件时间线尾部。
- `logs/all-run-case-results.txt`：全场景各 case 通过/失败与关键摘要。
- `logs/repeat-summary.json`：repeat 资源回收与增长数据（精简）。
- `logs/ab-ae3a577c3-summary.json`：A/B 对照 2/2 PASS（精简）。
- `logs/commit.txt`、`logs/runtime-env.txt`：提交与环境。

未包含完整 SSE、逐 token 时间线或每个成员的暂停时刻；本报告只针对 survivor-fault 回归与
资源回收断言，不重新声明 12/12 全场景通过。
