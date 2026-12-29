# Preview timing in frozen embodied policies

[实验协议 / Protocol](PROTOCOL.md) · [Harden 接入清单](HARDEN.md) · [RoboMME 源码核对](UPSTREAM.md) · [Adapter API](adapters/base.py)

**当前可用**。选帧、离线视频检查、配对运行器和报告均可独立运行。真实策略、模拟器和模型内部访问审计待接入。现有论文和封存结果独立于此目录。

**Scope.** Test whether a late preview changes which pre-action observations reach a frozen policy. This package implements selection, logging, paired analysis and a trusted adapter boundary. Real rollouts require an external policy and simulator. Synthetic outcomes only test the software.

## 五分钟自检 · Quick start

从仓库根目录执行。使用 Python 3.12 和现有环境即可。若使用空环境，只需安装下方两个包。CLI 不会下载权重或调用 GPU。

Run from the repository root. Use a fresh output directory for each run. The install command is optional if the two dependencies are already present.

```sh
python -m pip install numpy==2.5.3 pillow==11.3.0
python -B -m unittest discover -s experiments/robot_preview/tests
python -B -m experiments.robot_preview synthetic --config full --episodes 20 --out runs/robot-full
python -B -m experiments.robot_preview analyze runs/robot-full
```

打开 `runs/robot-full/report.html`。先看顶部的 **SYNTHETIC** 标识，再展开 **One decision at a time**（当 G、K 有差异时出现）。可逐帧检查某张图何时被淘汰、分数何时到达、两种容量最终各锁定哪张图。此处用三帧绿色提示和手写规则模拟读取，目标正确与任务成功按同一规则生成，token 计数也只是占位。严禁当作真实机器人结果。

## 导入真实历史 · Offline video check

One `.npz` per episode, named by its unique string ID. Supply only the pre-action prefix. Keep the execution-start observation separate. See the [export example](HARDEN.md) for RoboMME.

| NPZ key | Input |
| --- | --- |
| `images` | Required. RGB `uint8[T,H,W,3]`. For B–L, `T >= history_budget`. |
| `states`, `wrist_images`, `timestamps` | Optional synchronized numeric arrays, first dimension `T`. Include only legitimate policy observations. |
| `instruction`, `initial_observation_digest` | Optional scalar strings. The second fingerprints the first live observation. |
| `default_indices` | Official initial prefix IDs for Full and EvidenceRemoved. Recommended for A. |
| `evidence_indices` | Independently annotated IDs for scoring. Required by EvidenceRemoved. Omit if unknown. |

IDs inside arrays are nonempty, zero-based, strictly increasing integers below `T`. Do not include Python objects, labels or simulator state in policy inputs. To exercise the loader without a simulator, use the optional fixture export below.

```python
from pathlib import Path
from experiments.robot_preview.adapters.fixtures import fixture
from experiments.robot_preview.adapters.robomme import export_npz

history, evidence, _ = fixture("demo")
export_npz(Path("runs/demo_npz/demo.npz"), history, evidence_indices=evidence)
```

```sh
python -B -m experiments.robot_preview offline --input runs/demo_npz --config pilot --out runs/check-demo
```

替换 `--input` 指向实际导出的目录。可用 `--episodes 10` 按文件名字典序取前十个文件做接口检查。正式 ID 应预先指定。`--config` 支持 [baseline](configs/baseline.json)、[diagnostic](configs/diagnostic.json)、[pilot](configs/pilot.json)、[full](configs/full.json) 或自定义 JSON 路径。`--method difference` 可单独检查帧差。所有离线行均标记 `skipped`，没有模型成功率。

## 选帧接口 · Selection API

```python
from experiments.robot_preview.scheduler import compute_preview, select_history
from experiments.robot_preview.analysis import analyze_paired_results
from experiments.robot_preview.records import read_records

frames = history.images
score0 = compute_preview(frames[0], method="visibility")
choice = select_history(frames, history_budget=8, candidate_capacity=2,
                        preview_delay=2, preview_method="visibility")
print(score0, choice["selected_indices"])
report = analyze_paired_results(read_records("runs/check-demo/episodes.jsonl"))
print(report["timing_checks"])
```

Use `select_history(frames, scores, ...)` for a supplied score vector. Without scores, the low-level API defaults to `difference`. The bundled profiles explicitly choose `visibility` for the candidate task. For a live stream with known length, call [`PreviewSelector.step`](scheduler/selection.py) once per arrival with only the score due now. The caller owns raw-frame storage.

[`run_panel`](runner.py) 接受外部真实适配器。`synthetic` 和 `offline` 仅用于自检与筛查。三种来源不得混合统计。

## 运行产物 · Outputs

| File | What to check |
| --- | --- |
| `manifest.json` | Episode IDs, resolved conditions, software versions, model and checkpoint |
| `episodes.jsonl` | One row per episode and condition, including score release, eviction, access and outcome |
| `equal_inputs.json` | Same selected prefix IDs within each episode. Each controlled rollout is still executed separately. |
| `summary.json` / `report.html` | Paired outcomes, observed counts, uncertainty, evidence coverage, controls and resource use |
| `rollouts/<condition>/<ordinal>/` | Separate output directory for each adapter execution. Ordinal follows the manifest. |
| `aborted.json` | Setup or audit failure. Inspect the partial log and rerun in a new directory. |

`analyze` 核对计划、配对和逐步决策再重建报告。重放只用日志中的分数。若需核验 RGB 到分数的转换，请保留原始 NPZ 再跑一次离线检查。将视频、权重与本地结果保留在 Git 追踪范围之外。
