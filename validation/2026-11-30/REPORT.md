# SGLang FT request-recovery 验证状态（2026-11-30，最终）

## 结论: 5/5 PASS
代码: npu-0908-request-continuity @ 1046dba98
命令: bash test/manual/ep/run_ft_request_recovery.sh --device npu --case all
结果: nonstream / stream / before-first / cancel / repeat 全部 PASS

## 代码版本
- 仓库: /home/hww/projects/sglang
- 分支: npu-0908-request-continuity
- HEAD: 1046dba98 (fix(ft): keep paused cancellations off dead scheduler sockets)
- 与远端 flurway/npu-0908-request-continuity 一致，线性历史
- 相关提交:
  - 1826c4bb7 fix(ft): resync control-plane fan-out on route mask change（主改动）
  - df4c4e78a fix(ft): allow cancellation while request recovery is paused
  - 1046dba98 fix(ft): keep paused cancellations off dead scheduler sockets

## 运行环境
- 服务器: sg144 (node73-144), CANN 9.0.0, driver 26.1.1
- NPU: ASCEND_RT_VISIBLE_DEVICES=12,13,14,15
- Python: /home/hww/miniconda3/envs/sglang-ft/bin/python (3.11.15, torch_npu 2.10.0.post2)
  - 注意: /usr/bin/python 与 envs/sglang 为 3.9 / torch_npu 2.8.0，会失败，不能用于 FT
- 模型: /mnt/share/weights/DeepSeek-V2-Lite-Chat

## 第三轮结果（最终）
| case | 结果 | 关键证据 |
|---|---|---|
| nonstream | PASS | 非流式重放结果精确 |
| stream | PASS | 流式前缀保留、恢复续接 |
| before-first | PASS | 首 token 前故障恢复 |
| cancel | PASS | abort 200；scale_down success epoch1；resumed_requests=3, active=0 |
| repeat | PASS | 两轮 scale_down success epoch1/2；resumed_requests=8, active=0 |

- 单测: test/registered/unit/fault_tolerance/test_request_recovery.py -> 37 passed
- cancel 耗时约 2.5 分钟（上一轮在 scale_down ACK 处 600s 超时）
- repeat 连续 kill rank1/rank2，两次 route mask 变化均正常

## 修复演进
1. 第一轮（1826c4bb7）: nonstream/stream/before-first PASS；cancel 因 /abort_request
   不在 FT_ADMISSION_BYPASS_PATHS 返回 503；repeat 未跑
2. 第二轮（df4c4e78a）: abort 放行成功，但后续 scale_down 等存活 rank ACK 600s 超时；
   rank2 在 NPU stream timeout 后疑似卡死；repeat PASS
3. 第三轮（1046dba98）: 暂停期取消不再向仍连着死 rank 的 DPC socket 广播 abort，
   scale_down 正常下发；5/5 PASS

## 产物
- 第一轮: logs/（旧）
- 第二轮: logs/repeat/, logs/cancel-v2/
- 第三轮: logs/round3/
  - console.log, result.json
  - cancel: scale-down-1.json, cancel.json.http, final-status.json, server.log.gz
  - repeat: scale-down-1/2.json, final-status.json, server.log.gz
