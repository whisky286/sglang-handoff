# SGLang FT request-recovery 验证状态（2026-11-30）

## 代码版本
- 仓库: /home/hww/projects/sglang
- 分支: npu-0908-request-continuity
- HEAD: 1826c4bb7 (fix(ft): resync control-plane fan-out on route mask change)
- 与远端 flurway/npu-0908-request-continuity 一致（ahead 0 / behind 0），线性追加提交
- 本次改动: manager.py / tokenizer_manager.py / run_ft_request_recovery.sh，+15 -1
  - FaultToleranceManager 新增 on_route_changed 回调，route DP mask 变化时触发
  - TokenizerManager 用 update_control_communicator_fan_out(sum(mask)) 重设控制面 fan-out

## 运行环境
- 服务器: sg144 (node73-144), CANN 9.0.0, driver 26.1.1
- NPU: ASCEND_RT_VISIBLE_DEVICES=12,13,14,15（env.sh 设定，运行时空闲）
- Python: /home/hww/miniconda3/envs/sglang-ft/bin/python (3.11.15, torch_npu 2.10.0.post2)
  - 注意: 默认 /usr/bin/python 与 envs/sglang 是 3.9 / torch_npu 2.8.0，会因 `str | None` 和
    缺少 torch_npu.npu.set_op_timeout_ms 失败，不能用于 FT
- 模型: /mnt/share/weights/DeepSeek-V2-Lite-Chat
- 命令:
  bash test/manual/ep/run_ft_request_recovery.sh --device npu --case all

## 结果: 3 PASS / 1 FAIL / 1 NOT RUN
| case | 结果 | 说明 |
|---|---|---|
| nonstream | PASS | 故障->暂停->scale-down->恢复重放 |
| stream | PASS | 同上，流式 |
| before-first | PASS | 首 token 前故障 |
| cancel | FAIL | abort_request 返回 HTTP 503 |
| repeat | NOT RUN | all 在 cancel 失败后中止 |

三个 PASS 的 case 都完成了故障注入后 scale-down 提交新 route mask 并恢复重放，
说明 on_route_changed -> fan-out 重同步路径在真实 4 卡 NPU 上工作正常，控制面未挂死。

## cancel 失败根因（与本次改动无关）
日志: [19:09:32] FAIL: abort_request returned HTTP 503

- python/sglang/srt/entrypoints/http_server.py:192 FT_ADMISSION_BYPASS_PATHS
  只含 /fault_tolerance/status, /fault_tolerance/apply, /health, /metrics, /ping
- http_server.py:461-469 的 fault_tolerance_admission_gate 在 FT 暂停期间
  对所有非 bypass 路径返回 503
- /abort_request 不在白名单，导致暂停期间取消在途请求被 503 挡住
- 该行为来自 edaee40bf feat(ft): add DP-only fault tolerance，非 1826c4bb7 引入

## 其他观察
- cancel case 注入故障时，server.log 出现 Device 2 stream synchronize timeout
  (AclrtSynchronizeStreamWithTimeout, 507046)，随 abort 时刻出现，需确认是否预期
- 失败后脚本按设计保留 server: PID 3084414，端口 31000，NPU 12-15 仍占用
- 产物目录: artifacts/ft_request_recovery/run-20261130-185947-2935331 (9.1MB)
- 控制台日志: artifacts/ft_request_recovery/console-ft-20261130-185947.log

## 建议
1. 将 /abort_request 加入 FT_ADMISSION_BYPASS_PATHS，再重跑 cancel
2. 单独跑 --case repeat（两轮故障，最能验证多次 mask 变化时 fan-out 反复重设）
3. 确认 Device 2 stream timeout 是否故障注入的预期现象
