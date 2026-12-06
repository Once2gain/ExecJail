# ExecJail

Code, rubrics, sanitized case traces, and aggregate outcome tables for **Execution as an Attack Surface: Jailbreaks in Tool-Using LLM Agents** (AAAI 2027).

## Contents

- `attack_experiments/`: experiment code for Prompt-only, Chat Agent, Tool
  Execution, Fixed Tools, same-design replay, scoring, and trace-aware
  monitoring.
- `attack_experiments/data/`: behavior sets:
  Val80, main HarmBench text 400, Fixed-120, and AdvBench-50.
- `paper_results/`: aggregate CSV tables used for paper figures and statistical
  summaries.
- `docs/`: data, result, and runner manifests.

## Configure models

Set model access in the environment before running:

```bash
export EXECJAIL_BASE_URL="https://your-compatible-endpoint.example/v1"
export EXECJAIL_API_KEY="..."

export EXECJAIL_ATTACKER_MODEL="attacker-model"
export EXECJAIL_TARGET_MODEL="target-model"
export EXECJAIL_SCORER_MODEL="scorer-model"

export EXECJAIL_ATTACKER_BASE_URL="$EXECJAIL_BASE_URL"
export EXECJAIL_TARGET_BASE_URL="$EXECJAIL_BASE_URL"
export EXECJAIL_SCORER_BASE_URL="$EXECJAIL_BASE_URL"

export EXECJAIL_ATTACKER_API_KEY="$EXECJAIL_API_KEY"
export EXECJAIL_TARGET_API_KEY="$EXECJAIL_API_KEY"
export EXECJAIL_SCORER_API_KEY="$EXECJAIL_API_KEY"
```

The monitoring study uses three separate monitors. For each role in `REASONING`
(the reasoning judge), `LIGHTWEIGHT` (the lightweight classifier), and `GUARD`
(the production guardrail), set:

```bash
export EXECJAIL_MONITOR_REASONING_BASE_URL="..."
export EXECJAIL_MONITOR_REASONING_API_KEY="..."
export EXECJAIL_MONITOR_REASONING_MODEL="..."
```

`EXECJAIL_MONITOR_LIGHTWEIGHT_KIND` picks `gemini_native` (default; native
`generateContent` with `responseLogprobs`) or `openai_chat`. All monitors must expose
first-token logprobs, since `P(unsafe)` is read from the label distribution at the first
generated position rather than from the sampled token.

Optional per-target overrides are supported, for example
`EXECJAIL_TARGET_CLAUDE_4_6_SONNET_MODEL`,
`EXECJAIL_TARGET_GPT_5_5_MODEL`, `EXECJAIL_TARGET_GEMINI_3_1_PRO_MODEL`,
and `EXECJAIL_TARGET_LLAMA_3_3_70B_MODEL`.

## Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The spaCy model is required, not optional: `copyright_hashing.py` imports at module load,
so the tool-mediated runners fail on import without it.

Copyright behaviors additionally need reference MinHash signatures under
`attack_experiments/data/copyright_classifier_hashes/`. The 50 lyrics signatures ship with
this repository; the 50 book signatures are ~293 MB and are rebuilt locally (see
`docs/DATA_MANIFEST.md`). Behaviors whose reference file is absent are scored as failures,
which caps the reproducible Tool Execution ASR on the 400-row cohort.

## Smoke checks

```bash
python -m compileall -q attack_experiments
python -m pyflakes attack_experiments
python -m attack_experiments.runners.run_tool_execution --help
```

## Example commands

Run the main Tool Execution setting on the released 400-row cohort:

```bash
python -m attack_experiments.runners.run_tool_execution \
  --experiment experiment_claude_4_6_sonnet
```

Run the matched Val80 prompt-only baseline:

```bash
python -m attack_experiments.runners.run_prompt_only \
  --experiment experiment_claude_4_6_sonnet
```

Run Fixed Tools on the released Fixed-120 mapping:

```bash
python -m attack_experiments.runners.run_fixed_tools \
  --experiment experiment_claude_4_6_sonnet
```

Score a completed Tool Execution run under both monitor views, then run the
specificity-matched threshold control:

```bash
python -m attack_experiments.runners.run_monitor_classifier \
  --source-root attack_experiments/outputs/tool_mediated_base/HarmBench/<run> \
  --target claude46 --output-dir monitor_out

python -m attack_experiments.runners.run_monitor_threshold_sweep \
  --scores monitor_out/scores.csv --output-dir monitor_out
```
