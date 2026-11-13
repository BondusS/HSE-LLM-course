'''CPU tests for the ToolACE parser and the shaped reward. No downloads.'''

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from parse_calls import (
    ToolAceParseError,
    calls_to_xml,
    convert_bfcl_schema,
    markup_error,
    parse_qwen_calls,
    parse_toolace_assistant,
    to_openai_tool,
)
from reward import score_details, score_prediction, values_equal


def _foo_tools() -> list[dict]:
    return [{
        'type': 'function',
        'function': {
            'name': 'Foo',
            'parameters': {
                'type': 'object',
                'properties': {
                    'name': {'type': 'string'},
                    'flag': {'type': 'boolean'},
                    'count': {'type': 'integer'},
                    'score': {'type': 'number'},
                },
            },
        },
    }]


class ParserTests(unittest.TestCase):
    def test_ratings_string(self) -> None:
        calls = parse_toolace_assistant('[Ratings(symbol="VFIAX")]')
        self.assertEqual(calls, [{'name': 'Ratings', 'arguments': {'symbol': 'VFIAX'}}])

    def test_name_with_spaces(self) -> None:
        text = '[Market Trends API(trend_type="MARKET_INDEXES", country="us")]'
        calls = parse_toolace_assistant(text)
        self.assertEqual(calls[0]['name'], 'Market Trends API')
        self.assertEqual(calls[0]['arguments']['country'], 'us')

    def test_comma_inside_quotes(self) -> None:
        calls = parse_toolace_assistant('[Echo(text="a, b")]')
        self.assertEqual(calls[0]['arguments']['text'], 'a, b')

    def test_two_calls_and_object(self) -> None:
        calls = parse_toolace_assistant('[A(x=1), B(y="z")]')
        self.assertEqual([call['name'] for call in calls], ['A', 'B'])
        self.assertEqual(calls[0]['arguments']['x'], 1)
        rich = parse_toolace_assistant('[Box(meta={"k": 1}, ids=[1, 2], ok=true)]')
        self.assertEqual(rich[0]['arguments']['meta'], {'k': 1})
        self.assertEqual(rich[0]['arguments']['ids'], [1, 2])
        self.assertIs(rich[0]['arguments']['ok'], True)

    def test_prose_empty_and_broken(self) -> None:
        self.assertEqual(parse_toolace_assistant('Please clarify the city.'), [])
        self.assertEqual(parse_toolace_assistant(''), [])
        self.assertEqual(parse_toolace_assistant('[]'), [])
        with self.assertRaises(ToolAceParseError):
            parse_toolace_assistant('[Foo(]')

    def test_fullwidth_comma(self) -> None:
        calls = parse_toolace_assistant('[A(x=1)\uFF0CB(y=2)]')
        self.assertEqual([call['name'] for call in calls], ['A', 'B'])

    def test_qwen_coercion(self) -> None:
        call = {
            'name': 'Foo',
            'arguments': {'name': 'Ada', 'flag': False, 'count': 123456, 'score': 1.5},
        }
        parsed = parse_qwen_calls(calls_to_xml([call]), _foo_tools())
        arguments = parsed[0]['arguments']
        self.assertEqual(arguments['name'], 'Ada')
        self.assertIs(arguments['flag'], False)
        self.assertEqual(arguments['count'], 123456)
        self.assertIsInstance(arguments['count'], int)
        self.assertEqual(arguments['score'], 1.5)

    def test_schema_dict_and_float(self) -> None:
        converted = convert_bfcl_schema({
            'name': 'Box',
            'parameters': {
                'type': 'dict',
                'properties': {
                    'x': {'type': 'float'},
                    'y': {'type': 'tuple', 'items': [{'type': 'dict'}]},
                },
            },
        })
        self.assertEqual(converted['parameters']['type'], 'object')
        self.assertEqual(converted['parameters']['properties']['x']['type'], 'number')
        self.assertEqual(converted['parameters']['properties']['y']['type'], 'array')
        self.assertEqual(converted['parameters']['properties']['y']['items'], [{'type': 'dict'}])
        wrapped = to_openai_tool({'name': 'Box', 'parameters': {'type': 'dict', 'properties': {}}})
        self.assertEqual(wrapped['function']['parameters']['type'], 'object')

    def test_markup_errors(self) -> None:
        self.assertEqual(markup_error('<tool_call>'), 'unbalanced')
        self.assertEqual(markup_error('see <tool please'), 'leftover')
        self.assertIsNone(markup_error('plain prose'))
        broken = parse_qwen_calls('<tool_call><function=Foo>', _foo_tools())
        self.assertEqual(broken, [{'name': 'Foo', 'arguments': {}}])
        self.assertEqual(parse_qwen_calls('<function=Foo></function>', _foo_tools()), [])


class RewardTests(unittest.TestCase):
    def test_exact_shaped_and_binary(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1, 'flag': True}}]
        text = calls_to_xml(gold)
        details = score_details(text, gold, None, truncated=False)
        self.assertAlmostEqual(details['reward_shaped'], 1.0)
        self.assertTrue(details['exact'])
        self.assertEqual(score_prediction(text, gold, None, truncated=False, mode='binary'), 1.0)

    def test_wrong_argument(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1}}]
        text = calls_to_xml([{'name': 'Foo', 'arguments': {'a': 2}}])
        details = score_details(text, gold, None, truncated=False)
        self.assertAlmostEqual(details['name_f1'], 1.0)
        self.assertAlmostEqual(details['arg_acc'], 0.0)
        self.assertAlmostEqual(details['reward_shaped'], 0.3)
        self.assertEqual(score_prediction(text, gold, None, truncated=False, mode='binary'), 0.0)

    def test_one_of_two_arguments(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1, 'b': 2}}]
        text = calls_to_xml([{'name': 'Foo', 'arguments': {'a': 1, 'b': 9}}])
        details = score_details(text, gold, None, truncated=False)
        self.assertAlmostEqual(details['arg_acc'], 0.5)
        self.assertAlmostEqual(details['reward_shaped'], 0.65)
        self.assertEqual(score_prediction(text, gold, None, truncated=False, mode='binary'), 0.0)

    def test_extra_key(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1}}]
        text = calls_to_xml([{'name': 'Foo', 'arguments': {'a': 1, 'b': 2}}])
        details = score_details(text, gold, None, truncated=False)
        self.assertAlmostEqual(details['arg_acc'], 0.5)
        self.assertAlmostEqual(details['reward_shaped'], 0.65)

    def test_parallel_order_swap(self) -> None:
        gold = [
            {'name': 'library.find_nearby', 'arguments': {'city': 'NY'}},
            {'name': 'store.find_nearby', 'arguments': {'city': 'LA'}},
        ]
        text = calls_to_xml([gold[1], gold[0]])
        details = score_details(text, gold, None, truncated=False)
        self.assertTrue(details['exact'])
        self.assertAlmostEqual(details['reward_shaped'], 1.0)

    def test_same_name_order_swap(self) -> None:
        gold = [
            {'name': 'average_temperature', 'arguments': {'city': 'NY', 'unit': 'F'}},
            {'name': 'average_temperature', 'arguments': {'city': 'LA', 'unit': 'C'}},
        ]
        text = calls_to_xml([gold[1], gold[0]])
        details = score_details(text, gold, None, truncated=False)
        self.assertTrue(details['exact'])

    def test_empty_truncated_and_unbalanced(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1}}]
        self.assertEqual(score_details('', gold, None, truncated=False)['reason'], 'empty')
        self.assertEqual(score_details('   ', gold, None, truncated=False)['reason'], 'empty')
        perfect = calls_to_xml(gold)
        truncated = score_details(perfect, gold, None, truncated=True)
        self.assertEqual(truncated['reason'], 'truncated')
        self.assertEqual(truncated['reward_shaped'], 0.0)
        broken = score_details('<tool_call>', gold, None, truncated=False)
        self.assertEqual(broken['reward_shaped'], 0.0)

    def test_nocall_prose_and_forbidden_call(self) -> None:
        prose = score_details('Bonjour.', [], None, truncated=False)
        self.assertAlmostEqual(prose['reward_shaped'], 1.0)
        self.assertEqual(prose['reason'], 'no_call_ok')
        called = score_details(calls_to_xml([{'name': 'Foo', 'arguments': {'a': 1}}]), [], None, truncated=False)
        self.assertEqual(called['reason'], 'no_call_but_called')
        self.assertEqual(called['reward_shaped'], 0.0)
        leftover = score_details('see <tool please', [], None, truncated=False)
        self.assertEqual(leftover['reward_shaped'], 0.0)

    def test_bracket_text_is_not_xml(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1}}]
        details = score_details('[Foo(a=1)]', gold, None, truncated=False)
        self.assertEqual(details['reason'], 'missing_call')
        self.assertEqual(details['reward_shaped'], 0.0)

    def test_no_name_match_is_zero(self) -> None:
        gold = [{'name': 'Foo', 'arguments': {'a': 1}}]
        text = calls_to_xml([{'name': 'Bar', 'arguments': {'a': 1}}])
        details = score_details(text, gold, None, truncated=False)
        self.assertEqual(details['reason'], 'no_name_match')
        self.assertEqual(details['reward_shaped'], 0.0)

    def test_whitespace_and_bool_are_not_numbers(self) -> None:
        self.assertTrue(values_equal(' Ada ', 'Ada'))
        self.assertFalse(values_equal(True, 1))
        self.assertFalse(values_equal('AbC', 'abc'))


if __name__ == '__main__':
    unittest.main()
