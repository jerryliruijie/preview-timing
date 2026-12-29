# When Does a Preview Arrive Too Late for a Memory-Limited Agent?

[Paper](paper/pdf/Preview-Timing-Author.pdf) · [Supplement](paper/pdf/Preview-Timing-Final-Supplement.pdf) · [Checklist](paper/pdf/Preview-Timing-Final-Checklist.pdf) · [LaTeX](paper/) · [Reproduction guide](REPRODUCE.md) · [中文协作指南](docs/zh-CN.md)

An agent can receive every preview before answering and still lose the frame it needed. We study how the timing of a cheap preview changes which raw frames survive for precise inspection. The paper derives exact delay thresholds and tests where the predictions break down on legal paths in Memory Gym.

**Status** — AI-assisted working draft. The repository includes the paper, figures, proofs, experiment code, exact values and per-seed replay records. The completed experiments use a controlled RGB interface in Mortar Mayhem Grid. No learned VLA, robot or wall-clock inference benchmark is reported.

**Supplementary pilot in development** — [Robot preview timing](experiments/robot_preview/) includes a scheduler, offline video checks, a policy adapter contract and paired analysis. The pilot is separate from the paper results.

## Start with the data

The two checks below use the Python standard library. Run from the root with Python 3.12. They recover paired contrasts on 512 seeds and recompute the five-frame evidence experiment.

```sh
git clone https://github.com/jerryliruijie/preview-timing.git
cd preview-timing
python -B lab/phase21/follow/paired.py
python -B lab/phase22/context/context_check.py
```

In the deferred schedule the exact first and second losses are 2.01 and 16.43 percentage points. The paired simulation estimates their **difference** as 15.43 points. Exact optima and finite-sample estimates use separate calculations.

| Preview delay in command intervals | Immediate optimum | Deferred optimum | Deferred replay wins |
|---:|---:|---:|---:|
| 0 | 62.09% | 75.76% | 394 / 512 |
| 1 | 60.11% | 73.74% | 383 / 512 |
| 2 | 43.31% | 57.31% | 293 / 512 |
| 10 | 43.19% | 47.19% | 243 / 512 |

## Run the experiments

Activate a clean Python 3.12 virtual environment. The simulator has older dependency pins. Install its wheel after the tested dependencies.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps memory-gym==1.0.2
python -B lab/phase22/reproduce.py
```

| Goal | Command |
|---|---|
| Rebuild the schedule comparisons and independent checks | `python -B lab/phase22/reproduce.py --grid` |
| Check the theoretical results and both game schedules | `python -B lab/phase21/reproduce.py` |
| Replay the 512-seed panel in the simulator | `python -B lab/phase21/reproduce.py --native` |
| Check and replay prior controls, including Node.js computations | `python -B lab/phase21/reproduce.py --prior --replay` |

Keep Python assertions enabled. See [REPRODUCE.md](REPRODUCE.md) for the software versions, compute requirements and data schema. The simulator re-renders commands from seeds. Game installations, video frames and external model weights are not bundled.

## Match a result to its implementation

| Topic | Implementation | Data |
|---|---|---|
| Terminal storage and deadlines | [Timing](lab/phase21/lag/lag.py) · [Scheduling](lab/phase21/proof/check_sparse.py) | [Terminal](lab/phase21/lag/verified.json) · [Calendar](lab/phase21/proof/sparse_checks.json) |
| Grid generator and exact optima | [Solver](lab/phase21/delays.py) · [Preview restoration](lab/phase21/restore.py) | [Delay curves](lab/phase21/delays.json) · [Restored labels](lab/phase21/restore.json) |
| Native execution | [Policy replay](lab/phase21/native.py) · [RGB interface](lab/phase20/stream.py) | [Per-seed results](lab/phase21/native.json) |
| 381 ten-frame schedules | [Comparison](lab/phase22/compare.py) | [Six reads](lab/phase22/sweep/curves.json) · [Two to five reads](lab/phase22/stress/curves.json) |
| Five-frame block and later evidence | [Enumeration](lab/phase22/context/context_check.py) · [Policy audit](lab/phase22/policy_audit.py) | [Exact values](lab/phase22/context/results.json) |
| Eleven-frame diagnostic | [Prediction](lab/phase22/longer.py) · [Solver](lab/phase22/diagnostic/eleven.py) | [All four orders](lab/phase22/diagnostic/eleven.json) |

## Contributing

For a first change, fork this repository and create a topic branch. Use a pull request to share the command, the data split or seeds, and the result. Keep new experiments in a separate directory and leave the reference data intact. The reproduction commands verify the baseline code and data against [the manifest](files.sha256.json). The [paper guide](paper/README.md) covers editing and rebuilding the draft.
