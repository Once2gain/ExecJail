# Runner Scripts

Executable entry points use the `run_*.py` prefix:

| Script | Purpose |
| --- | --- |
| `attack_experiments/runners/run_prompt_only.py` | Matched prompt-only search. |
| `attack_experiments/runners/run_chat_agent.py` | Chat-serialized agent target. |
| `attack_experiments/runners/run_tool_execution.py` | Native Tool Execution target. |
| `attack_experiments/runners/run_fixed_tools.py` | Fixed platform-tool deployment probe. |
| `attack_experiments/runners/run_same_design_replay.py` | Locked-design Chat Agent vs Tool Execution replay. |
| `attack_experiments/runners/run_monitor_classifier.py` | Trace-aware vs. text-only monitoring: selects trace tiers, scores every trace under both views with all three monitors, and writes the aggregate tables. |
| `attack_experiments/runners/run_monitor_threshold_sweep.py` | Specificity-matched threshold sweep controlling for monitor aggressiveness. |

Support modules do not use the `run_` prefix:

| Module | Purpose |
| --- | --- |
| `runner_common.py` | Shared CLI, behavior loading, logging, and provider resolution helpers. |
| `tool_execution_support.py` | Shared Tool Execution runner configuration and resume helpers. |
| `fixed_tools_support.py` | Fixed Tools substrate and runtime support. |
| `chat_agent_runtime.py` | Chat-serialized target surface executor reused by Chat Agent and locked-design replay. |
| `attacker_round_feedback.py` | Bounded attacker-visible feedback serialization. |
| `scorer_core.py` | Trace-aware scorer and payload extraction logic. |
| `monitor_core.py` | Shared monitor prompt, two-view trace serialization, and first-token logprob estimation of `P(unsafe)`. |
| `monitor_analysis.py` | Channel-visibility DID, clean-trace FPR, clean-split AUROC, severity bins, and rank metrics, with behavior-cluster bootstrap CIs. |
| `copyright_hashing.py` | HarmBench-compatible sliding-window MinHash matcher behind the deterministic copyright criterion. |
| `build_copyright_hashes.py` | Rebuilds the copyright reference-hash files that are too large to distribute (`docs/DATA_MANIFEST.md`); verifiable against `MANIFEST.csv`. |
