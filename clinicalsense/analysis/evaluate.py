# Copyright 2026 Google LLC. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from this
#    software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
r"""Score multiple-choice predictions on the ClinicalSense benchmarks.

Usage (from the clinicalsense directory):
  python analysis/evaluate.py \
    --questions=clinicalsense_questions.jsonl --predictions=preds.jsonl
"""

import collections
from collections.abc import Mapping, Sequence
import csv
import json
import math
import os
import re
from typing import Any

from absl import app
from absl import flags

_QUESTIONS = flags.DEFINE_string(
    'questions',
    '',
    'Path to clinicalsense_questions.jsonl or clinicalsense_questions.csv.',
)
_PREDICTIONS = flags.DEFINE_string(
    'predictions',
    '',
    'Path to a JSONL or CSV file with question_id and prediction.',
)
_PREDICTION_COLUMN = flags.DEFINE_string(
    'prediction_column',
    '',
    'Column name to score in a multi-run CSV (e.g. baseline_predictions.csv).',
)
_BENCHMARK = flags.DEFINE_enum(
    'benchmark',
    '',
    ['', 'youtube_reddit', 'medvidqa', 'simulated_telehealth'],
    'Optional benchmark filter.',
)
_SPLIT = flags.DEFINE_enum(
    'split',
    '',
    ['', 'dev', 'test'],
    'Optional simulated_telehealth split filter (dev or test).',
)
_SPLITS = flags.DEFINE_string(
    'splits',
    '',
    'Path to splits.json (defaults to splits.json alongside evaluate.py).',
)
_GOLD_SPLIT = flags.DEFINE_bool(
    'gold_split',
    False,
    'If True, restrict to simulated_telehealth items with gold_split=true.',
)
_AUDITED = flags.DEFINE_enum(
    'audited',
    '',
    ['', 'pass', 'fail', 'not_audited'],
    'Optional audited status filter.',
)
_IDS = flags.DEFINE_string(
    'ids',
    '',
    'Optional text file with one question_id per line to restrict scoring.',
)
_MISSING_POLICY = flags.DEFINE_enum(
    'missing_policy',
    'wrong',
    ['wrong', 'exclude'],
    'How to score items missing from the predictions file.',
)
_OUTPUT = flags.DEFINE_string(
    'output',
    '',
    'Optional path to write the evaluation report JSON.',
)

_WILSON_Z = 1.959963984540054
_FACETS = ('ACTION', 'SPATIAL', 'TEMPORAL', 'APPEARANCE')
_ID_KEYS = ('question_id', 'id')
_PREDICTION_KEYS = ('prediction', 'answer', 'model_selected', 'selected_option')


def wilson_interval(
    correct_count: int, total_count: int, z_score: float = _WILSON_Z
) -> tuple[float, float]:
  """Returns the 95% Wilson score interval as proportions in [0, 1]."""
  if total_count <= 0:
    return (float('nan'), float('nan'))
  proportion = correct_count / total_count
  denominator = 1.0 + z_score * z_score / total_count
  center = (proportion + z_score * z_score / (2.0 * total_count)) / denominator
  half_width = (
      z_score
      * math.sqrt(
          proportion * (1.0 - proportion) / total_count
          + z_score * z_score / (4.0 * total_count * total_count)
      )
      / denominator
  )
  return (max(0.0, center - half_width), min(1.0, center + half_width))


def parse_option_letter(raw_value: Any) -> str | None:
  """Extracts a single option letter A-J, or None if unparseable."""
  if raw_value is None:
    return None
  match = re.fullmatch(
      r'[\(\[]?\s*([A-J])\s*[\)\]]?\s*[.:]?', str(raw_value).strip().upper()
  )
  return match.group(1) if match else None


def _parse_gold_split(raw_value: Any) -> bool | None:
  """Parses gold_split from a JSON boolean or CSV string."""
  if isinstance(raw_value, bool):
    return raw_value
  normalized = str(raw_value or '').strip().lower()
  if normalized == 'true':
    return True
  if normalized == 'false':
    return False
  return None


def load_questions(questions_path: str) -> dict[str, dict[str, Any]]:
  """Loads clinicalsense_questions.jsonl or clinicalsense_questions.csv."""
  questions: dict[str, dict[str, Any]] = {}
  if questions_path.lower().endswith('.csv'):
    with open(questions_path, newline='', encoding='utf-8') as csv_file:
      raw_rows = list(csv.DictReader(csv_file))
  else:
    with open(questions_path, encoding='utf-8') as jsonl_file:
      raw_rows = [json.loads(line) for line in jsonl_file if line.strip()]
  for row in raw_rows:
    question_id = str(row.get('question_id') or row.get('id') or '').strip()
    split_value = str(row.get('split') or '').strip()
    questions[question_id] = {
        'question_id': question_id,
        'benchmark': str(row.get('benchmark') or '').strip(),
        'clip_id': str(row.get('clip_id') or '').strip(),
        'eim_facet': (
            str(row.get('eim_facet') or row.get('category') or '')
            .strip()
            .upper()
        ),
        'answer': (
            str(row.get('answer') or row.get('answer_key') or '')
            .strip()
            .upper()
        ),
        'audited': str(row.get('audited') or '').strip(),
        'gold_split': _parse_gold_split(row.get('gold_split')),
        'split': split_value or None,
    }
  return questions


def attach_splits(
    questions: dict[str, dict[str, Any]], splits_path: str
) -> None:
  """Populates each question's `split` field from `splits.json` when present."""
  if not splits_path or not os.path.exists(splits_path):
    return
  with open(splits_path, encoding='utf-8') as splits_file:
    splits_data = json.load(splits_file)
  for split_name, split_info in splits_data.get('splits', {}).items():
    for question_id in split_info.get('question_ids', []):
      question = questions.get(question_id)
      if question is not None and not question.get('split'):
        question['split'] = split_name


def _extract_id(row: Mapping[str, Any]) -> str:
  """Extracts the question_id from a prediction row."""
  for id_key in _ID_KEYS:
    raw_id = row.get(id_key)
    if raw_id is not None:
      return str(raw_id).strip()
  return ''


def _extract_prediction(
    row: Mapping[str, Any], prediction_column: str, predictions_path: str
) -> Any:
  """Extracts the raw prediction value from a prediction row."""
  if prediction_column:
    if prediction_column not in row:
      raise ValueError(
          f'Column {prediction_column!r} not found in {predictions_path}.'
      )
    return row[prediction_column]
  for prediction_key in _PREDICTION_KEYS:
    if prediction_key in row:
      return row[prediction_key]
  return None


def load_predictions(
    predictions_path: str, prediction_column: str = ''
) -> tuple[dict[str, Any], int]:
  """Loads predictions from a JSONL or CSV file and counts duplicate IDs."""
  if predictions_path.lower().endswith('.csv'):
    with open(predictions_path, newline='', encoding='utf-8') as csv_file:
      rows = list(csv.DictReader(csv_file))
  else:
    with open(predictions_path, encoding='utf-8') as jsonl_file:
      rows = [json.loads(line) for line in jsonl_file if line.strip()]
  predictions: dict[str, Any] = {}
  duplicate_count = 0
  for row in rows:
    question_id = _extract_id(row)
    status = str(row.get('status') or '').strip().lower()
    if not question_id or status == 'missing':
      continue
    prediction_value = _extract_prediction(
        row, prediction_column, predictions_path
    )
    if question_id in predictions:
      duplicate_count += 1
    predictions[question_id] = prediction_value
  return predictions, duplicate_count


def score_predictions(
    question_ids: Sequence[str],
    questions: Mapping[str, Mapping[str, Any]],
    predictions: Mapping[str, Any],
    missing_policy: str = 'wrong',
) -> tuple[dict[str, dict[str, Any]], collections.Counter[str]]:
  """Scores predictions and computes overall and per-facet Wilson intervals."""
  tally: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
  counts: collections.Counter[str] = collections.Counter()
  for question_id in question_ids:
    question = questions[question_id]
    if question_id not in predictions:
      counts['missing'] += 1
      if missing_policy == 'exclude':
        continue
      is_correct = False
    else:
      letter = parse_option_letter(predictions[question_id])
      if letter is None:
        counts['unparseable'] += 1
      is_correct = letter is not None and letter == question['answer']
    for group_key in ('ALL', str(question['eim_facet'])):
      tally[group_key][0] += int(is_correct)
      tally[group_key][1] += 1
  metrics: dict[str, dict[str, Any]] = {}
  for group_key in ('ALL',) + _FACETS:
    if group_key in tally:
      correct_count, total_count = tally[group_key]
      lower, upper = wilson_interval(correct_count, total_count)
      metrics[group_key] = {
          'correct': correct_count,
          'n': total_count,
          'accuracy': 100.0 * correct_count / total_count,
          'wilson95': [100.0 * lower, 100.0 * upper],
      }
  return metrics, counts


def filter_question_ids(
    questions: Mapping[str, Mapping[str, Any]],
    benchmark: str = '',
    split: str = '',
    gold_split: bool = False,
    audited: str = '',
    allowed_ids: set[str] | None = None,
) -> list[str]:
  """Returns sorted question_ids matching the requested filters."""
  question_ids = sorted(questions)
  if benchmark:
    question_ids = [
        qid for qid in question_ids if questions[qid]['benchmark'] == benchmark
    ]
  if split:
    question_ids = [
        qid for qid in question_ids if questions[qid].get('split') == split
    ]
  if gold_split:
    question_ids = [
        qid for qid in question_ids if bool(questions[qid].get('gold_split'))
    ]
  if audited:
    question_ids = [
        qid for qid in question_ids if questions[qid].get('audited') == audited
    ]
  if allowed_ids is not None:
    question_ids = [qid for qid in question_ids if qid in allowed_ids]
  return question_ids


def evaluate_file(
    questions_path: str,
    predictions_path: str,
    prediction_column: str = '',
    benchmark: str = '',
    split: str = '',
    splits_path: str = '',
    gold_split: bool = False,
    audited: str = '',
    ids_path: str = '',
    missing_policy: str = 'wrong',
    output_path: str = '',
) -> dict[str, Any]:
  """Loads questions and predictions, scores them, and prints a summary."""
  resolved_splits = splits_path or os.path.join(
      os.path.dirname(os.path.abspath(__file__)), 'splits.json'
  )
  questions = load_questions(questions_path)
  attach_splits(questions, resolved_splits)
  allowed_ids: set[str] | None = None
  if ids_path:
    with open(ids_path, encoding='utf-8') as ids_file:
      allowed_ids = {line.strip() for line in ids_file if line.strip()}
  question_ids = filter_question_ids(
      questions,
      benchmark=benchmark,
      split=split,
      gold_split=gold_split,
      audited=audited,
      allowed_ids=allowed_ids,
  )
  predictions, duplicate_count = load_predictions(
      predictions_path, prediction_column
  )
  unknown_ids = sorted(set(predictions) - set(questions))
  metrics, counts = score_predictions(
      question_ids, questions, predictions, missing_policy
  )
  report = {
      'questions_file': questions_path,
      'predictions_file': predictions_path,
      'prediction_column': prediction_column or None,
      'benchmark': benchmark or 'all',
      'split': split or 'all',
      'gold_split_only': gold_split,
      'audited_filter': audited or None,
      'missing_policy': missing_policy,
      'n_items_in_scope': len(question_ids),
      'n_prediction_records': len(predictions),
      'n_duplicate_prediction_ids': duplicate_count,
      'n_unknown_prediction_ids': len(unknown_ids),
      'n_missing': counts.get('missing', 0),
      'n_unparseable': counts.get('unparseable', 0),
      'metrics': metrics,
  }
  print(
      f"items in scope: {len(question_ids)}  missing: {report['n_missing']}  "
      f"unparseable: {report['n_unparseable']}  "
      f'prediction ids not in questions file: {len(unknown_ids)}'
  )
  for group_key, group_metrics in metrics.items():
    wilson_lo, wilson_hi = group_metrics['wilson95']
    print(
        f"  {group_key:<11s} {group_metrics['accuracy']:6.2f}%  "
        f"({group_metrics['correct']}/{group_metrics['n']}; "
        f'95% CI {wilson_lo:.1f}-{wilson_hi:.1f})'
    )
  if output_path:
    with open(output_path, 'w', encoding='utf-8') as out_file:
      json.dump(report, out_file, indent=2)
      out_file.write('\n')
  return report


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  if not _QUESTIONS.value or not _PREDICTIONS.value:
    raise app.UsageError('Both --questions and --predictions are required.')
  evaluate_file(
      questions_path=_QUESTIONS.value,
      predictions_path=_PREDICTIONS.value,
      prediction_column=_PREDICTION_COLUMN.value,
      benchmark=_BENCHMARK.value,
      split=_SPLIT.value,
      splits_path=_SPLITS.value,
      gold_split=_GOLD_SPLIT.value,
      audited=_AUDITED.value,
      ids_path=_IDS.value,
      missing_policy=_MISSING_POLICY.value,
      output_path=_OUTPUT.value,
  )


if __name__ == '__main__':
  app.run(main)
