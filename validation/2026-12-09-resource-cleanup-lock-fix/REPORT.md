# 2c9c328d0 通信组建销与设备恢复串行化：NPU 复验

日期：2026-12-09（实机）
被测提交：`2c9c328d0ea297a99c4835da88b297373c652e18`（fix(npu): 串行执行通信组建销与设备恢复）
上一版：`3a701cd52`（survivor-fault 在 epoch-3 第二次缩容失败，见 handoff `54f514c`）
环境：单机 4 卡 `0,1,2,3`，DeepSeek-V2-Lite-Chat，端口 31000，关闭图，`HCCL_SOCKET_IFNAME=lo`，`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512`。

## 结论

`2c9c328d0` 修复有效：survivor-fault 不再出现 `dictionary changed size during iteration`；两轮独立专项复验 2/2 PASS，全场景两轮按场景覆盖 12/12。设备恢复获取组生命周期锁的最大等待为 **46 微秒**，未观察到额外停顿。

需要说明：完整 `--case all --rounds 2` 首次运行在 round 2 cancel 启动时遇到一次 `EADDRINUSE`（端口 41023），属服务启动端口冲突，不是功能失败；随后单独重跑 cancel 1/1、survivor-fault 1/1 均 PASS。因此 12/12 是“6 场景 × 2 轮”的覆盖结果，不是单次套件一次跑完的 root summary。

## 验证结果

| 运行 | 结果 |
|---|---|
| 单测 `test/registered/unit/fault_tolerance/` | **217 passed** |
| 专项 `reliability --case survivor-fault --rounds 2` | **2/2 PASS**，两轮均 rank0/3 healthy、rank1/2 dead、epoch 3 |
| 完整 `reliability --case all --repeat-cycles 3 --rounds 2` | round 1：6/6 PASS；round 2：normal/repeat/joiner-exit/timeout PASS，cancel 因启动端口 `EADDRINUSE` 失败，未跑到 survivor-fault |
| 补跑 `--case cancel --rounds 1` | **1/1 PASS**（aborted_epoch=2） |
| 补跑 `--case survivor-fault --rounds 1` | **1/1 PASS**（epoch 3，rank0/3 healthy） |

所有 survivor-fault 日志 `dictionary changed` 计数为 0。

## 修复点核对

- 新增 `python/sglang/srt/fault_tolerance/npu_group_lifecycle.py`：进程内 `threading.RLock()`，只在恢复控制路径使用。
- `model_runner.recover_npu_device_for_fault_tolerance_scale_down` 在锁内执行 `stop_device` / `restart_device` / `reinit_process_group` / `synchronize`，并打印 `acquired group lifecycle lock ... wait_sec`。
- 候选建组、`install_default`、`cleanup_retired_resources`、`abort_survivor` 的销毁均在锁内；等候选构造 future 放在锁外，拿到锁后检查取消标志。
- 正常推理不获取该锁。

实机日志：所有 `acquired group lifecycle lock` 的 `wait_sec` 最大 0.000046 秒，未出现秒级等待。

## 资源与性能

normal（round 1 / round 2）：

- prepare 29.79 / 29.74 秒，switch 4.42 / 4.96 秒，pause_coord 0.137 / 0.136 秒。
- 准备内完成 26 / 26 个新请求，输出 499 / 491 token；`overlap_pass=true`、`switch_admission_pass=true`、`long_spans_switch=true`。

repeat（round 1 / round 2）：

- 每次恢复后各存活 rank `retired_gloo_groups=0`、`retired_buffers=0`，HCCL 按默认保留。
- cleanup 日志 epoch 6：`gloo_destroyed=12 buffers_released=3 retained_hccl=12`。
- 同 PID allocated/reserved 增量 0、fd 增量 0；retired 对象 +8、HCCL 组 +8、RSS +38–72 MB、线程 +24。
- `process_hbm_growth_bytes` 本次已可读（不再全 null）：rank0 约 +104–109 MB，rank2/3 约 **+12.9 GB**。这与 HCCL 退休组默认保留一致，不能据此宣称物理显存零增长。

## 证据文件

- `logs/unit-tests.txt`：217 passed。
- `logs/survivor-fault-targeted-summary.json`：专项两轮结果。
- `logs/full-run-case-results.txt`：完整套件各 case 结果与 round2 cancel 失败说明。
- `logs/repeat-summary.json`、`logs/normal-summary.json`：资源与时间数据（精简）。
- `logs/round2-cancel-EADDRINUSE-excerpt.txt`：端口冲突原始片段。
- `logs/survivor-fault-server.log.gz`：专项 round 1 完整 server.log。
- `logs/lock-waits.txt`：锁等待最大值。
- `logs/commit.txt`、`logs/runtime-env.txt`。

未包含完整 SSE、逐 token 时间线或每个成员的暂停时刻；本报告验证的是 survivor-fault 回归修复与资源回收断言，不重新声明物理内存零增长。
