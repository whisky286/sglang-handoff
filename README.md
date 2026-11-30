# sglang-handoff

SGLang NPU 故障容错（FT）验证交接仓库。

## 记录
- [2026-11-30 FT request-recovery 验证](validation/2026-11-30/REPORT.md)
  - 第二轮代码: npu-0908-request-continuity @ df4c4e78a
  - 结果: nonstream/stream/before-first/repeat PASS；cancel FAIL（abort 已放行，scale_down ACK 600s 超时）
  - 日志: validation/2026-11-30/logs/（第一轮）、logs/repeat/、logs/cancel-v2/
