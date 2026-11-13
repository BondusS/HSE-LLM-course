'''Fail if the local XML parser disagrees with vLLM Qwen3CoderToolParser.'''

from __future__ import annotations

import json
import sys
from typing import Any

from constants import BASE_MODEL_ID, BASE_REVISION
from parse_calls import canonical_calls, parse_qwen_calls

NL = chr(10)


def block(name: str, arguments: list[tuple[str, str]]) -> str:
    lines = ['<tool_call>', '<function=' + name + '>']
    for key, value in arguments:
        lines.append('<parameter=' + key + '>' + NL + value + NL + '</parameter>')
    lines.append('</function>')
    lines.append('</tool_call>')
    return NL.join(lines)


def main() -> None:
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

    tools: list[dict[str, Any]] = [
        {
            'type': 'function',
            'function': {
                'name': 'Foo',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'count': {'type': 'integer'},
                        'flag': {'type': 'boolean'},
                    },
                },
            },
        },
        {
            'type': 'function',
            'function': {
                'name': 'Bar',
                'parameters': {
                    'type': 'object',
                    'properties': {'city': {'type': 'string'}},
                },
            },
        },
    ]
    samples = {
        'single': block('Foo', [('count', '123456'), ('flag', 'true')]),
        'two': block('Foo', [('count', '1'), ('flag', 'false')]) + NL + block('Bar', [('city', 'NY')]),
        'prose': 'No tool is needed here.',
        'broken': '<tool_call><function=Foo>',
    }
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    parser = Qwen3CoderToolParser(tokenizer)
    request = ChatCompletionRequest.model_validate({
        'model': BASE_MODEL_ID,
        'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': tools,
    })
    parser.tools = request.tools
    failed = False
    for name, text in samples.items():
        parsed = parser.extract_tool_calls(text, request)
        vllm_calls = []
        for call in parsed.tool_calls:
            raw_arguments = call.function.arguments
            if isinstance(raw_arguments, str):
                raw_arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
            vllm_calls.append({'name': call.function.name, 'arguments': raw_arguments})
        ours = parse_qwen_calls(text, tools)
        if canonical_calls(vllm_calls) != canonical_calls(ours):
            failed = True
            print('parser mismatch', name, flush=True)
            print('vllm', vllm_calls, flush=True)
            print('ours', ours, flush=True)
    if failed:
        sys.exit(1)
    print('parser matches vLLM', flush=True)


if __name__ == '__main__':
    main()
