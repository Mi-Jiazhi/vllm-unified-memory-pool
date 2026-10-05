#!/usr/bin/env bash
set -u
cd /dockerdata/vllm-unified-memory-pool || exit 1
started=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
record="writeback-edge-${started// /_}-$$"
{
  printf '\n================================================================================\n'
  printf '## %s (Asia/Shanghai) | 写回等待关系诊断验证\n' "$started"
  printf -- '- 记录编号: %s\n- 开始时间: %s (Asia/Shanghai)\n' "$record" "$started"
  printf -- '- 执行目录: /dockerdata/vllm-unified-memory-pool\n'
  printf -- '- 任务目的: 验证可选的写回任务编号和等待对象诊断，供下一次采集区分显式等待与显卡调度延迟。\n'
  printf -- '- 作用说明: 运行构建或针对性测试；产物只放在 /tmp/trace128-12k-f542-analysis，避免覆盖工作区现有扩展。\n'
  printf -- '- 完整命令:\n```bash\ncd /dockerdata/vllm-unified-memory-pool\n'
  printf '%q ' "$@"
  printf '\n```\n'
  printf -- '- 关键参数: PYTHONPATH 指向已有的 Python 3.12 Torch 环境；TORCH_CUDA_ARCH_LIST=9.0 生成所需的 H20 架构代码；MAX_JOBS=1 限制并发编译；build-lib/build-temp 把编译结果与中间文件放到 /tmp。\n'
} >> history_command
"$@"
result=$?
finished=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')
printf -- '- 执行结果 [%s]: 退出码 %s；结束时间 %s (Asia/Shanghai)。\n================================================================================\n' "$record" "$result" "$finished" >> history_command
exit "$result"
