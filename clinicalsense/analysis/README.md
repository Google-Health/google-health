<!--
Copyright (c) 2026, Google Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from this
   software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
-->

# ClinicalSense Evaluation and Analysis

This directory holds the evaluation script, encounter-level splits, agreement
statistics, and baseline accuracy summaries for the ClinicalSense benchmarks.
The scorer and the splits use the same `question_id` identifiers
(`youtube_reddit/0001`..`0195`, `medvidqa/0001`..`0318`,
`simulated_telehealth/0001`..`1833`) as the benchmark question file,
`clinicalsense_questions.jsonl` (`.csv`).

## Files

| File | Description |
| :--- | :--- |
| `evaluate.py` | Scorer reporting overall and per-facet accuracy with 95% Wilson CIs (`--benchmark`, `--split`, `--gold_split`, `--audited`, `--ids`, `--missing_policy`). |
| `evaluate_test.py` | Unit tests for `evaluate.py`. |
| `splits.json` | Diagnosis-grouped, encounter-level `dev` (23 encounters, 354 questions) and `test` (90 encounters, 1,479 questions) splits for `simulated_telehealth`. |
| `agreement_summary.json` | Author-audit precision across all three benchmarks (MedVidQA 90.2% on 336, YouTube/Reddit 90.8% on 206, simulated telehealth 63.9% on 133 audited items) and three-resident agreement statistics (on the 1,833 released items and the paper's 1,840 items). |
| `baseline_accuracy_summary.json` | 3-trial mean accuracy, per-facet accuracy, gold-split accuracy, and dev/test accuracy for all 7 models across all 3 benchmarks. |

## Scoring predictions

`evaluate.py` only depends on `absl-py`. Run it from the parent
`clinicalsense` directory:

```bash
# Score a JSONL or CSV prediction file ({"question_id": "...", "prediction": "A".."J"}):
python analysis/evaluate.py \
  --questions=clinicalsense_questions.jsonl \
  --predictions=my_predictions.jsonl

# Score the same predictions on the simulated telehealth test split or gold split:
python analysis/evaluate.py \
  --questions=clinicalsense_questions.jsonl \
  --predictions=my_predictions.jsonl \
  --benchmark=simulated_telehealth \
  --split=test

python analysis/evaluate.py \
  --questions=clinicalsense_questions.jsonl \
  --predictions=my_predictions.jsonl \
  --benchmark=simulated_telehealth \
  --gold_split
```

The unit tests run with `python -m analysis.evaluate_test`, also from the
parent directory.
