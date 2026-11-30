# SGLang FT request-recovery 验证状态（2026-11-30，第二轮）

## 代码版本
- 仓库: /home/hww/projects/sglang
- 分支: npu-0908-request-continuity
- HEAD: df4c4e78a (fix(ft): allow cancellation while request recovery is paused)
- 与远端 flurway/npu-0908-request-continuity 一致，线性历史
- 相关提交:
  - 1826c4bb7 fix(ft): resync control-plane fan-out on route mask change（本次主改动）
  - df4c4e78a fix(ft): allow cancellation while request recovery is paused（外部 agent 修复）

## 运行环境
- 服务器: sg144 (node73-144), CANN 9.0.0, driver 26.1.1
- NPU: ASCEND_RT_VISIBLE_DEVICES=12,13,14,15
- Python: /home/hww/miniconda3/envs/sglang-ft/bin/python (3.11.15, torch_npu 2.10.0.post2)
  - 注意: /usr/bin/python 与 envs/sglang 为 3.9 / torch_npu 2.8.0，会失败，不能用于 FT
- 模型: /mnt/share/weights/DeepSeek-V2-Lite-Chat
- 命令: bash test/manual/ep/run_ft_request_recovery.sh --device npu --case all
  以及单独 --case repeat

## 结果: 4 PASS / 1 FAIL
| case | 结果 | 说明 |
|---|---|---|
| nonstream | PASS | |
| stream | PASS | |
| before-first | PASS | |
| repeat | PASS | 两轮故障（kill rank1, rank2），两次 scale-down success，membership_epoch 1->2 |
| cancel | FAIL | abort 已 200，但后续 scale_down 等待 ACK 600s 超时 |

### repeat 关键证据
- run: artifacts/ft_request_recovery/run-20261130-202507-411997
- scale-down-1: {"success":true,"membership_epoch":1}
- scale-down-2: {"success":true,"membership_epoch":2}
- result.json: success true
结论: on_route_changed -> fan-out 重同步在多次 route mask 变化下工作正常。

## cancel 失败分析（新问题，位于 abort 修复之后）
日志: artifacts/ft_request_recovery/run-20261130-200023-4092837/cancel/server.log
时间线:
- 20:10:24 rank2/rank3 NPU stream synchronize timeout (507046)，KV release deferred until device recovery
- 20:10:24 POST /generate -> 503（符合预期）
- 20:10:24 POST /abort_request -> 200 OK（df4c4e78a 生效）
- 20:20:24 fault tolerance apply scale_down failed:  （空消息 = asyncio.TimeoutError）
- 20:20:24 kill_process_tree，server 保留诊断

分析:
- _send_command_collect 等待存活 rank 0,2,3 的 ACK，600s 内未收齐
- 最可能 rank2 在 stream timeout 后卡住，无法处理 FT 控制命令
- 与 fan-out 改动无关: FT 命令 ACK 走 send_to_scheduler 原始 ZMQ + PendingFTCommand，
  不是 on_route_changed 重设的 FanOutCommunicator
- 其他 4 个 case 也出现 stream timeout 但均恢复；cancel 中 rank2 未恢复

## 待外部 agent 分析
1. 为什么 cancel 场景 abort 之后 rank2 的 FT 控制命令 ACK 超时（设备恢复是否卡住）
2. abort 一个位于已 kill rank 上的请求，是否影响存活 rank 的控制面/设备恢复
3. 是否需要让 scale_down 对已故障 rank 的 ACK 更宽容，或先完成设备恢复再下发命令

## 产物
- 第一轮（3 PASS / cancel 503）: validation/2026-11-30/logs/（旧）
- 第二轮:
  - repeat: validation/2026-11-30/logs/repeat/
  - cancel: validation/2026-11-30/logs/cancel-v2/
