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
"""Unit tests for ClinicalSense benchmark evaluation in evaluate.py."""

import json
import os

from absl.testing import absltest
from analysis import evaluate


class EvaluateTest(absltest.TestCase):

  def test_parse_option_letter_handles_wrapped_and_invalid_values(self):
    self.assertEqual(evaluate.parse_option_letter('b'), 'B')
    self.assertEqual(evaluate.parse_option_letter(' (J). '), 'J')
    self.assertIsNone(evaluate.parse_option_letter('K'))
    self.assertIsNone(evaluate.parse_option_letter('option B'))
    self.assertIsNone(evaluate.parse_option_letter(None))

  def test_evaluate_file_filters_by_benchmark_split_and_gold_split(self):
    temp_dir = self.create_tempdir().full_path
    questions_path = os.path.join(temp_dir, 'questions.jsonl')
    splits_path = os.path.join(temp_dir, 'splits.json')
    predictions_path = os.path.join(temp_dir, 'predictions.csv')
    output_path = os.path.join(temp_dir, 'report.json')

    questions = [
        {
            'question_id': 'simulated_telehealth/0001',
            'benchmark': 'simulated_telehealth',
            'clip_id': 'simulated_telehealth/case_0003_clip_09',
            'eim_facet': 'APPEARANCE',
            'question': 'Q1?',
            'options': [{'key': 'A', 'text': 'Opt A'}],
            'answer': 'F',
            'audited': 'pass',
            'gold_split': True,
        },
        {
            'question_id': 'simulated_telehealth/0002',
            'benchmark': 'simulated_telehealth',
            'clip_id': 'simulated_telehealth/case_0042_clip_01',
            'eim_facet': 'ACTION',
            'question': 'Q2?',
            'options': [{'key': 'A', 'text': 'Opt A'}],
            'answer': 'H',
            'audited': 'fail',
            'gold_split': False,
        },
        {
            'question_id': 'medvidqa/0001',
            'benchmark': 'medvidqa',
            'clip_id': 'medvidqa/abc_clip_01',
            'eim_facet': 'SPATIAL',
            'question': 'Q3?',
            'options': [{'key': 'A', 'text': 'Opt A'}],
            'answer': 'C',
            'audited': 'pass',
            'gold_split': None,
        },
    ]
    with open(questions_path, 'w', encoding='utf-8') as questions_file:
      for record in questions:
        questions_file.write(json.dumps(record) + '\n')

    with open(splits_path, 'w', encoding='utf-8') as splits_file:
      json.dump(
          {
              'splits': {
                  'test': {'question_ids': ['simulated_telehealth/0001']},
                  'dev': {'question_ids': ['simulated_telehealth/0002']},
              }
          },
          splits_file,
      )

    with open(predictions_path, 'w', encoding='utf-8') as predictions_file:
      predictions_file.write(
          'question_id,run_a\n'
          'simulated_telehealth/0001,F\n'
          'simulated_telehealth/0002,A\n'
          'medvidqa/0001,C\n'
      )

    report = evaluate.evaluate_file(
        questions_path=questions_path,
        predictions_path=predictions_path,
        prediction_column='run_a',
        benchmark='simulated_telehealth',
        split='test',
        splits_path=splits_path,
        gold_split=True,
        output_path=output_path,
    )
    self.assertEqual(report['n_items_in_scope'], 1)
    self.assertEqual(report['metrics']['ALL']['correct'], 1)
    self.assertEqual(report['metrics']['ALL']['accuracy'], 100.0)
    self.assertEqual(report['metrics']['APPEARANCE']['correct'], 1)

  def test_score_predictions_respects_missing_policy(self):
    questions = {
        'medvidqa/0001': {'eim_facet': 'ACTION', 'answer': 'A'},
        'medvidqa/0002': {'eim_facet': 'ACTION', 'answer': 'B'},
    }
    predictions = {'medvidqa/0001': 'A'}

    wrong_metrics, wrong_counts = evaluate.score_predictions(
        ['medvidqa/0001', 'medvidqa/0002'],
        questions,
        predictions,
        missing_policy='wrong',
    )
    self.assertEqual(wrong_counts['missing'], 1)
    self.assertEqual(wrong_metrics['ALL']['n'], 2)
    self.assertEqual(wrong_metrics['ALL']['accuracy'], 50.0)

    exclude_metrics, _ = evaluate.score_predictions(
        ['medvidqa/0001', 'medvidqa/0002'],
        questions,
        predictions,
        missing_policy='exclude',
    )
    self.assertEqual(exclude_metrics['ALL']['n'], 1)
    self.assertEqual(exclude_metrics['ALL']['accuracy'], 100.0)


if __name__ == '__main__':
  absltest.main()
