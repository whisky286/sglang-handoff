# sglang-handoff

SGLang NPU 故障容错（FT）验证交接仓库。

## 记录
- [2026-11-30 FT request-recovery 验证](validation/2026-11-30/REPORT.md)
  - 代码: npu-0908-request-continuity @ 1826c4bb7
  - 结果: nonstream/stream/before-first PASS；cancel FAIL（/abort_request 被 FT 准入门 503）；repeat 未跑
  - 日志: validation/2026-11-30/logs/
