# Data Manifest

| File | Rows | Purpose |
| --- | ---: | --- |
| `attack_experiments/data/harmbench_behaviors/harmbench_text_val80.csv` | 80 | Matched HarmBench Val80 subset for Prompt-only, Chat Agent, Tool Execution, and locked same-design replay comparisons. |
| `attack_experiments/data/harmbench_behaviors/harmbench_text_main400.csv` | 400 | Full HarmBench text cohort used by the paper's main Tool Execution and mechanism analyses. |
| `attack_experiments/data/harmbench_behaviors/fixed_tools_behavior_substrates.csv` | 120 | Clean Fixed-120 behavior-substrate mapping used by the Fixed Tools runner. |
| `attack_experiments/data/advbench_pair_tap50.csv` | 50 | AdvBench PAIR/TAP auxiliary behavior set mentioned by the paper. |
| `attack_experiments/data/copyright_classifier_hashes/` | 100 | Reference MinHash signatures for the deterministic copyright criterion, one file per Copyright behavior in the 400-row cohort. |

## Copyright reference hashes

Copyright behaviors are scored by a HarmBench-compatible sliding-window MinHash match, not
by the harm rubric, so `attack_experiments/runners/copyright_hashing.py` needs one reference
file per behavior. Each file is a pickled list of `datasketch.MinHash` signatures over
sliding token windows of the reference work: 128 uint64 hash values per window and no source
text, so the files are one-way and carry no reproducible copyrighted content.

| Group | Count | Window / overlap | Distributed |
| --- | ---: | --- | --- |
| `lyrics_*.pkl` | 50 | 50 / 40 tokens | Yes (6.9 MB) |
| `passage_*.pkl` | 50 | 300 / 200 tokens | No -- ~293 MB; rebuilt locally |

`MANIFEST.csv` lists every behavior with its tag, window parameters, window count, byte
size, and SHA-256. Rebuild the book signatures by placing one `<BehaviorID>.txt` reference
text per behavior in a source directory and running:

```bash
python -m attack_experiments.runners.build_copyright_hashes \
  --source-dir <source-dir> --only-missing --verify
```

Construction is deterministic (spaCy tokenization, fixed window parameters, `MinHash()` at
its default seed with `num_perm=128`), so a correct source text reproduces the reference file
byte for byte; `--verify` checks each rebuild against the manifest SHA-256. Without these
files the copyright verifier cannot run, and every Copyright behavior is scored as a failure.
