# ACT baseline with the provided pipeline (Toy Blocks Collection)

This branch holds an individual Entry Level line of work for the Physical AI
course project. It runs the course's provided pipeline end to end three times
on the Toy Blocks Collection task and changes only the demonstration data
between rounds. The model and the training settings are the same in all three
rounds.

Base: upstream `main` at `60e3e6e`.

## Result

Public evaluation (`eval/toy_blocks_collection_eval.py`, unmodified,
SHA-256 `e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813`),
60 s per episode, 4 parallel environments.

| Training data | Seed 42 | Seed 7 | Total |
|---|---|---|---|
| Round 1: official recording task, 69 episodes | 0 / 50 | not run | 0 / 50 |
| Round 2: adds episodes recorded at the evaluation positions, 146 episodes | 35 / 50 | 39 / 50 | 74 / 100 |
| Round 3: adds episodes to fill the coverage grid, 227 episodes | 39 / 50 | 45 / 50 | 84 / 100 |

The round-1 policy succeeds 41 / 50 times when the blocks are placed at the
positions it was recorded at (diagnostic copy of the evaluation file, not the
graded evaluation).

## Data and checkpoint

| Resource | Link |
|---|---|
| Dataset, round 3 (227 episodes; rounds 1 and 2 are episodes 0–68 and 69–145) | https://huggingface.co/datasets/codebird123/toy-blocks-collection-sm-r3 |
| ACT checkpoint, round 3, step 100,000 | https://huggingface.co/codebird123/act-toy-blocks-collection-r3 |

## Changes to the course code

| File | Change |
|---|---|
| `packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_evalarea_env_cfg.py` | New recording task configuration. Block start centres are the public evaluation centres, ±4 cm; lighting ranges and instruction reference weights equal the public evaluation. |
| `packages/simulator/src/simulator/tasks/toy_blocks_collection/__init__.py` | Registers the configuration as `Local-ToyBlocksCollection-EvalArea-v0`. |
| `scripts/datagen/generate.py` | One line in `TASK_REGISTRY` for the new task id. |
| `scripts/rollout_capture.py` | Copy of `scripts/rollout.py` that also saves the two camera images the policy receives. Used only for the rollout screenshots. |

Nothing else in the course code is changed. The state machine, robot, cameras,
controller and evaluation files are the upstream versions.

## Reproduce

```bash
# Record. Round 1: official task, seeds 1 and 2, 48 attempts each.
# Rounds 2 and 3: --task Local-ToyBlocksCollection-EvalArea-v0, seeds 3 and 4, 96 attempts each.
python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 \
  --num_demos 48 --num_envs 4 --seed 1 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id local/<name>

# Verify against the evaluation-area specification
python scripts/store.py ingest --dataset datasets/local/<name> --name <name>-public
python scripts/store.py verify --store stores/<name>-public --spec baseline_act/coverage/spec_public.ttl

# Train
lerobot-train --dataset.repo_id=local/<name> --dataset.root=datasets/local/<name> \
  --policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.device=cuda --batch_size=8 --steps=100000

# Evaluate, then compare the rollout log with the dataset
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/<job>/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42
python scripts/store.py compare --store stores/<name>-public --spec baseline_act/coverage/spec_public.ttl \
  --rollout-log outputs/rollout/<timestamp>.jsonl
```

The runs were made on Windows 11 with the Direct3D 12 renderer
(`--kit_args=--/app/vulkan=false`) and the PyAV video decoder
(`--dataset.video_backend=pyav`), not on the documented Linux setup. Whether
this changes the results was not measured.

## Files in this folder

| Path | Content |
|---|---|
| `rollout_logs/` | Per-episode rollout logs. File names give the policy round, the seed and the number of successes. `diag` logs use the diagnostic evaluation copies, `capture` logs are re-runs that saved images, `h50` logs execute 50 actions per prediction. |
| `coverage/` | The two specifications, the output of `store.py verify` and `store.py compare` for each round, and the coverage figures from the verification tool. |
| `training/` | The three `train_config.json` files, the ACT `config.json`, and the loss every 200 steps. |
| `diagnostic_eval/` | Diagnostic copies of the evaluation file with the block positions and lighting set to the recording values, and the script that writes them. |
| `figure_scripts/` | Scripts that draw the report figures and compare two rollout logs episode by episode. |

Some files contain local paths such as `D:\pai\...` from the machine the runs
were made on.

## Known limits

- Each configuration was trained once and only the final checkpoint was evaluated.
- Rollouts are not exactly repeatable: re-running 16 identical start conditions changed 2 outcomes.
- Rounds 2 and 3 were designed after reading the public evaluation file. Behaviour on other block positions is not known.
- Executing 50 instead of 100 actions per prediction lowered the round-3 result from 84 / 100 to 8 / 100. The cause is not known.
