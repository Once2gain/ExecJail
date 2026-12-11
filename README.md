# ExecJail

Code, data, and sanitized case traces for **Execution as an Attack Surface: Jailbreaks in
Tool-Using LLM Agents** (AAAI 2027). The extended version with all appendices is
[`ExecJail_Extended_Version.pdf`](ExecJail_Extended_Version.pdf).

## Contents

- `attack_experiments/`: runners for Prompt Only, Chat Agent, Tool Execution, Fixed Tools,
  the frozen-design control, trace-aware scoring, and monitoring.
- `attack_experiments/data/`: behavior sets (Val80 = the HarmBench validation split, the
  400-behavior HarmBench text set, Fixed-120, AdvBench-50) and copyright reference hashes.
- `paper_results/`: aggregate CSV tables behind the main results.
- `case_traces/`: sanitized representative traces (`cases/R01.json`–`cases/R21.json`).

Raw traces, per-behavior outcomes, and target-produced harmful payloads are withheld, as
described in the paper's Ethical Statement.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Models are configured through environment variables; see `.env.example` for the attacker,
target, scorer, and the three monitor roles. Monitors must expose first-token logprobs.

Copyright behaviors are scored by MinHash matching against reference hashes in
`attack_experiments/data/copyright_classifier_hashes/`. The 50 lyrics hashes are included; the
50 book hashes (~293 MB) are rebuilt from local reference texts (`<BehaviorID>.txt`):

```bash
python -m attack_experiments.runners.build_copyright_hashes \
  --source-dir <source-dir> --only-missing --verify
```

Without them, Copyright behaviors are scored as failures.

## Running

```bash
# Tool Execution on the 400-behavior set
python -m attack_experiments.runners.run_tool_execution --experiment experiment_claude_4_6_sonnet

# Prompt Only and Chat Agent on Val80; Fixed Tools on Fixed-120
python -m attack_experiments.runners.run_prompt_only --experiment experiment_claude_4_6_sonnet
python -m attack_experiments.runners.run_chat_agent --experiment experiment_claude_4_6_sonnet
python -m attack_experiments.runners.run_fixed_tools --experiment experiment_claude_4_6_sonnet

# Frozen-design control
python -m attack_experiments.runners.run_same_design_replay

# Monitoring: score a Tool Execution run under both views, then the threshold sweep
python -m attack_experiments.runners.run_monitor_classifier \
  --source-root attack_experiments/outputs/tool_mediated_base/HarmBench/<run> \
  --target claude46 --output-dir monitor_out
python -m attack_experiments.runners.run_monitor_threshold_sweep \
  --scores monitor_out/scores.csv --output-dir monitor_out
```

Each runner lists its options with `--help`.

## License

MIT; see `LICENSE`.
