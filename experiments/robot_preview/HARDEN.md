# Harden 对接清单

从 `preview-timing` 仓库根目录、干净的本地 `main` 开始，执行 `git pull --ff-only origin main`。同步后可自行建分支，例如 `git switch -c harden/robomme-adapter`。见 [运行说明](README.md)、[实验协议](PROTOCOL.md) 和 [固定版本的上游调用链](UPSTREAM.md)。

**真实接口适配尚待双方确认。** 仓库提供 [Adapter 协议](adapters/base.py) 和 [数组转换工具](adapters/robomme.py)。请先对齐 RoboMME 版本、冻结权重、数据划分、历史读取位置和逐次 mask 的取证方式。下方假定先做 VideoUnmask，建议用 val 开发。官方 EnvRunner 默认指向 test。

## 先做哪几组

1. **官方路径 5–10 次**。A 保留官方跨步重采样。确认模型正常行动、重置可复现，首轮实际历史索引与预期一致。
2. **诊断 10 × 3**。同一批 10 个 episode 分别跑 Full、NoHistory、EvidenceRemoved。Full 锁定官方首轮选中的预览帧。独立标出全部可见证据帧，EvidenceRemoved 用非证据帧等量替换。核查 Full 实际命中、首个目标和成功率。若证据未命中、组间输入相同或任务几乎全失败，先定位原因。
3. **真实 pilot 10–20 × 6**。确认诊断能检验历史依赖、逐次输入审计通过后，按预先固定的 ID 跑 B、E、F、G、I、K。每组锁定 8 帧预览。先看配对结果和有效差异，勿按成功与否筛选 ID。

## 导出 NPZ 做离线检查

在已为指定 `episode_id` 建立的上游环境中调用一次 `env_runner.get_init_obs()`。若已取得 `pre_traj`，直接复用。以下示例仅适用于已核实的 512 token、每帧 16 token、单历史视角配置。

```python
from pathlib import Path
from experiments.robot_preview.adapters.robomme import from_pre_traj, export_npz

pre_traj = env_runner.get_init_obs()
history = from_pre_traj(pre_traj, total_slots=32)
path = Path("runs/unmask_npz") / f"{episode_id}.npz"
export_npz(path, history)  # 有独立标注时加 evidence_indices=原始帧号列表
```

每集一份，文件名去掉后缀即字符串 ID。工具将最后一帧单独作为执行起点计算摘要。证据索引从零开始、严格递增，范围为 `[0, len(history.images))`。标注未知时省略。离线仅查选帧，运行目录必须是新目录。

```sh
python -m experiments.robot_preview offline --input runs/unmask_npz --config pilot --out runs/check_01
```

## 接入真实策略

以下各行分阶段调用。每次传入实现上述协议的真实 `adapter`，并提供非空 `model`、`checkpoint` 标识。示例的 `evidence_by_id` 是独立标注的字典，键为字符串 ID，值为非空证据帧号序列。仅诊断需要它。

```python
from experiments.robot_preview.config import load_config
from experiments.robot_preview.runner import run_panel

ids = [str(i) for i in range(20)]
run_panel(adapter, load_config("baseline"), ids[:5], "runs/a_01")
run_panel(adapter, load_config("diagnostic"), ids[:10], "runs/diag_01",
          annotations=evidence_by_id)
run_panel(adapter, load_config("pilot"), ids[10:20], "runs/pilot_01",
          annotations=evidence_by_id)  # 可选，缺标注时只统计操作结果与选帧
```

- 每个条件重新初始化环境、策略历史、KV 缓存、随机数和动作队列。重置后重新安装读取钩子。核对 `history_digest`、`initial_observation_digest` 和指令。读取初始观测时禁止提前将完整预览写入模型。
- A 跳过 `set_history_indices`。其余组在**每次推理**只允许读取 `SelectedHistory` 和截至该步的执行观测。用 `gather_indices` 时，pilot 预留 8 个预览槽，诊断三组均预留 `len(history.default_indices)` 个。NoHistory 的预览槽留空且 mask 为假，保留有效当前帧，勿用额外执行帧补满。压缩存储时映射回原始时间编号。
- 从最终输入张量和 mask 读取真实使用情况，每次记录 `HistoryUse(indices, tokens)`，只计有效预览帧及其 token，排除执行帧与 padding。由 `execute_episode()` 返回 `Outcome(success, calls=tuple(calls), ...)`。勿把计划索引当成实测，勿把未选图像、腕视图、状态、子目标、证据标注或分组信息旁路送入策略。发现越界或残留时抛 `AuditError` 停止比较。

## 最小回传清单

- [ ] 仓库与上游提交号、checkpoint 版本、实际历史配置、split、任务、episode ID、随机种子、硬件和运行命令。
- [ ] 每阶段的 `manifest.json`、`episodes.jsonl`、`equal_inputs.json`、`summary.json`、`report.html`。若中止，保留 `aborted.json`、已有日志和脱敏错误栈，单列超时和报错。
- [ ] 至少一组配对样例的首轮与后续推理原始索引、实际 mask、有效预览 token、证据标注依据及首个目标判断。注明无法测量的指标和是否建议进入下一阶段。无需回传权重或整套视频。
