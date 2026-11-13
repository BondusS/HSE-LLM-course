'''CPU tests for ToolACE unrolling. No downloads.'''

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_data import dialogue_to_examples, extract_tools, percentile_summary, split_indices


class PrepareTests(unittest.TestCase):
    def test_longest_tool_list(self) -> None:
        system = (
            'ignore [1, 2] then '
            '[{"name": "Ratings", "parameters": {"type": "dict", "properties": '
            '{"symbol": {"type": "string"}}}}]'
        )
        tools = extract_tools(system)
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]['function']['name'], 'Ratings')
        self.assertEqual(tools[0]['function']['parameters']['type'], 'object')

    def test_unroll_keeps_tool_calls(self) -> None:
        row = {
            'system': '[{"name": "Ratings", "parameters": {"type": "dict", "properties": {}}} ]',
            'conversations': [
                {'from': 'human', 'value': 'rate VFIAX'},
                {'from': 'gpt', 'value': '[Ratings(symbol="VFIAX")]'},
                {'from': 'tool', 'value': '[{"name": "Ratings", "results": "A"}]'},
                {'from': 'gpt', 'value': 'The score is A.'},
            ],
        }
        examples, reason = dialogue_to_examples(row, 7)
        self.assertIsNone(reason)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]['messages'], [{'role': 'user', 'content': 'rate VFIAX'}])
        self.assertEqual(examples[0]['gold_calls'][0]['name'], 'Ratings')
        second = examples[1]['messages']
        self.assertEqual(second[1]['content'], '')
        self.assertEqual(second[1]['tool_calls'][0]['function']['name'], 'Ratings')
        self.assertEqual(second[2]['role'], 'tool')
        self.assertEqual(second[2]['name'], 'Ratings')
        self.assertEqual(examples[1]['gold_calls'], [])

    def test_bad_call_unknown_role_and_no_tools(self) -> None:
        examples, reason = dialogue_to_examples({
            'system': '[{"name": "Foo", "parameters": {"type": "dict", "properties": {}}}]',
            'conversations': [
                {'from': 'human', 'value': 'go'},
                {'from': 'gpt', 'value': '[Foo(]'},
            ],
        }, 1)
        self.assertEqual(examples, [])
        self.assertEqual(reason, 'bad_call')
        _rows, why = dialogue_to_examples({
            'system': '[{"name": "Foo", "parameters": {"type": "dict", "properties": {}}}]',
            'conversations': [{'from': 'critic', 'value': 'no'}],
        }, 1)
        self.assertEqual(why, 'unknown_role')
        empty, missing = dialogue_to_examples({
            'system': 'no tools here',
            'conversations': [{'from': 'human', 'value': 'hi'}],
        }, 2)
        self.assertEqual(missing, 'no_tools')
        self.assertEqual(empty, [])

    def test_split_is_deterministic(self) -> None:
        train_a, val_a = split_indices(20, seed=42)
        train_b, val_b = split_indices(20, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(set(train_a) | set(val_a), set(range(20)))
        self.assertEqual(percentile_summary([1, 2, 3, 4])['p0'], 1.0)
        self.assertEqual(percentile_summary([1, 2, 3, 4])['p100'], 4.0)


if __name__ == '__main__':
    unittest.main()
