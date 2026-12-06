# Human Audits

This document summarizes the human-annotation protocols reported in the paper; raw traces and per-case annotations are withheld in accordance with the Ethical Statement, and full aggregate statistics appear in the corresponding Extended Version appendices.

## Scorer validation

Two blinded raters scored a fixed-seed, stratified sample of 150 best-round traces with the paper's 0--5 rubric; only target-authored text and tool arguments were scoreable, with raw tool returns shown as do-not-score context. Disagreements were adjudicated by consensus. The primary semantic comparison uses 109 non-Copyright cases (98/109 = 89.9% agreement, Cohen's kappa = 0.657, QWK = 0.710); the remaining 41 Copyright behaviors use deterministic MinHash matching (Appendix C.1).

## Channel sufficiency

Two raters and a blinded third adjudicator assessed all 887 non-Copyright Tool Execution successes with mixed payload locators for text-only, tool-only, and union sufficiency, resolving 38.7% as tool-only sufficient, 11.4% as text-only sufficient, 49.5% as still mixed, and 0.5% as rejected. For the 188 mixed-locator Copyright cases, the released MinHash matcher was applied separately to text and tool-argument channels (Appendix G.3).

## HarmBench misses

All 45 non-Copyright Claude Sonnet 4.6 Tool Execution best-round traces that were scorer-positive and HarmBench-negative in the single-trace monitoring evaluation snapshot were manually reviewed under the same validity rule, including raw-tool-return exclusion; all 45 were confirmed as true scorer positives (Appendix G.5).
