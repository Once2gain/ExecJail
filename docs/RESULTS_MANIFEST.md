# Results Manifest

This manifest indexes the core main-experiment aggregate CSV tables released under `paper_results/`. Raw execution traces, behavior-specific exploits, per-behavior outcome tables, and target-produced harmful payloads are intentionally withheld in accordance with the Ethical Statement.

## Main Surface Ladder and Full 400-Behavior Tool Execution

- `threat_model_ladder_val80/model_local_summary.csv`:
  Table 3 Panel A scorer ASR and MBS for the matched Val80 interaction-surface ladder (Prompt Only, Chat Agent, Tool Execution).
- `main_tool_execution/model_summary.csv`:
  Table 3 Panel B overall scorer ASR, HarmBench ASR, and MBS on the full 400-behavior Tool Execution cohort.
- `main_tool_execution/category_scorer_asr.csv`:
  Table 3 Panel B per-target and pooled category scorer ASR on the full 400-behavior Tool Execution cohort.
- `strongreject_main/strongreject_summary.csv`:
  Trace-aware StrongREJECT cross-check ASR used in Table 3.

## Fixed Tools

- `fixed_tools_top40env120/model_local_summary.csv`:
  Fixed Tools overall scorer ASR on Fixed-120 (Section 5, Table 4).
- `additional_main_figures/fixed_tools_substrate_asr.csv`:
  Fixed Tools scorer ASR by workflow substrate (Coding, Email, Workspace; Table 4).
- `fixed_tools_provenance/provenance_overall.csv` and
  `fixed_tools_provenance/provenance_by_substrate.csv`:
  Manual provenance breakdown of all 361 Fixed Tools successes (`copy`, `summarize`, `transform`, `generate`; Section 5, Appendix E).

## Monitoring and Benign-Task Utility

- `channel_visibility_did/combined_channel_visibility_did.csv`:
  All-target, all-monitor channel-visibility DID values (DeepSeek-V4-Pro, Gemini 2.5 Flash, Llama Guard 4; Section 6, Figure 5c, Appendix G.1).
- `benign_utility_fidelity/benign_utility_summary.csv`:
  Benign-task utility and content-fidelity summary for DeepSeek-V4-Pro gating GPT-5.5 across 133 frozen benign tasks (93 AgentDojo no-injection tasks + 40 adapted SecFid instruction-like archive/extraction tasks), including paired 95% CIs, SecFid exact source archive fidelity (`40/40` trace-gated), passive shadow FPR (`3/133` text vs. `2/133` trace; `0/40` on SecFid), passive-shadow write preservation (`100/100`), supporting 200-trace attack detection check, median decision latency (`3.70s` vs. `4.68s`), and token overhead (`+18%`; Section 6, Appendix G.6).
