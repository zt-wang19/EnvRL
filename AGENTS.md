# Repository Guidelines

## Project Structure & Module Organization
- Main contribution area is `exp/`.
- Experiment entrypoint is `exp/main.py` (custom trainer + rollout path).
- Environment-specific launch scripts live in `exp/alfworld/` and `exp/webshop/` (`run_gigpo.sh`, `run_grpo.sh`, `test_repeat.sh`).
- Shared experiment components are in `exp/trainer.py`, `exp/workers.py`, `exp/rollout.py`, and `exp/envs.py`.
- Archived exploratory environments, notebooks, plots, and analysis scripts are under `legacy/`.

## Architecture Notes
- `exp/` does not replace veRL’s RL core. The base policy optimizer is still selected by `algorithm.adv_estimator`, primarily `grpo` or `gigpo`.
- The main `exp` customization is SPID-style auxiliary supervision added on top of the actor update, not a separate RL algorithm.
- `exp/envs.py` injects `history` and admissible actions into observations; `exp/rollout.py` also stores `next_obs` so each step has `(history, obs_t, action_t, obs_{t+1})`.
- `exp/workers.py` converts each rollout step into two auxiliary LM tasks: state prediction (`SP`) and inverse dynamics (`ID`), then adds them to the normal policy loss.
- `SP_COEF`, `ID_COEF`, `SP_COEF_MIN`, `ID_COEF_MIN`, and `AUX_DATA_RATIO` are the main knobs for this auxiliary training path.

## Build, Test, and Development Commands
- Install package for local development: `pip install -e .`
- When setting up Python environments, package-install commands such as `pip install`, `uv pip install`, and `uv sync` may be run directly without asking for per-command confirmation.
- Run `exp` lint/format before commit: `pre-commit run --all-files` or `ruff check exp --fix && ruff format exp`.
- Launch ALFWorld GiGPO training: `bash exp/alfworld/run_gigpo.sh [model_path]`.
- Launch WebShop GRPO training: `bash exp/webshop/run_grpo.sh [model_path]`.

## Coding Style & Naming Conventions
- Python code uses 4-space indentation, `snake_case` for functions/files, `PascalCase` for classes.
- Keep experiment scripts reproducible: expose knobs via env vars (for example `SP_COEF`, `ID_COEF`, `NUM_GPUS`) instead of hard-coding.
- Name new runner scripts as `run_<algo>.sh`; keep environment folders separated (`exp/alfworld`, `exp/webshop`, etc.).
- Ruff is the enforced linter/formatter; keep imports ordered and local-path assumptions explicit.

## Testing Guidelines
- For training pipeline changes, run at least one smoke run from `exp/<env>/run_*.sh` and capture `train.log`.
- If you change `exp/envs.py`, `exp/rollout.py`, or `exp/workers.py`, verify that `history`, `admissibles`, and `next_obs` still reach the actor update path.
- For shared training glue changes, include the exact launch command and output checkpoint path in the PR.

## Commit & Pull Request Guidelines
- Match existing history style: concise, imperative subjects, often with scope, e.g. `fix(ray): ...`, `add ...`, `update README.md`, and optional PR reference `(#123)`.
- Use `.github/PULL_REQUEST_TEMPLATE.md` and fill in: overview, design, specific changes, usage example, and test evidence.
- For `exp/` PRs, include: environment (`alfworld/webshop`), key hyperparameters, and where results/logs were written.
