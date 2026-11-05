'''Prompts and the assistant-only loss mask for Qwen2.5-Instruct.

TRL builds the loss mask from ``{% generation %}`` and ``{% endgeneration %}``.
Qwen's template has no such tags. The patch splits the shared user/system/assistant
branch so only the assistant text and ``<|im_end|>`` fall inside the tags.
HomeWork3 used the same split. Tool-call rows are patched only when that branch
matches exactly; this dataset never emits tool calls.
'''

from __future__ import annotations

NL = chr(10)

SYSTEM_PROMPT = (
    'You are a SQLite expert. Return exactly one SQL query that answers the question '
    'using the given schema. Do not explain, do not use markdown, and do not add a trailing comment.'
)

MMLU_SYSTEM_PROMPT = (
    'Answer the multiple-choice question. Reply with a single letter: A, B, C, or D.'
)

_COND = (
    '{%- if (message.role == "user") or (message.role == "system" and not loop.first) '
    'or (message.role == "assistant" and not message.tool_calls) %}'
)


class TemplateError(RuntimeError):
    '''The tokenizer template does not match the Qwen2.5 branches this patch knows.'''


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(' \t'))]


def _nl_token() -> str:
    return "'" + chr(92) + "n'"


def _snippet(template: str) -> str:
    picked = [
        line
        for line in template.split(NL)
        if 'assistant' in line or 'im_start' in line or 'generation' in line
    ]
    return NL.join(picked[:25])


def _assistant_echo(echo_indent: str) -> str:
    nl = _nl_token()
    return (
        echo_indent
        + "{{- '<|im_start|>' + message.role + "
        + nl
        + " }}{% generation %}{{- message.content + '<|im_end|>' }}{% endgeneration %}{{- "
        + nl
        + ' }}'
    )


def _plain_new_lines(if_indent: str, echo: str) -> list[str]:
    return [
        if_indent + '{%- if (message.role == "user") or (message.role == "system" and not loop.first) %}',
        echo,
        if_indent + '{%- elif message.role == "assistant" and not message.tool_calls %}',
        _assistant_echo(_indent(echo)),
    ]


def _call_old() -> str:
    quote = chr(34)
    slash = chr(92)
    tool_open = (
        "            {{- '"
        + slash
        + 'n<tool_call>'
        + slash
        + 'n'
        + quote
        + 'name'
        + quote
        + ': '
        + quote
        + "' }}"
    )
    arguments = "            {{- '" + quote + ', ' + quote + 'arguments' + quote + ": ' }}"
    tool_close = "            {{- '}" + slash + "n</tool_call>' }}"
    content = "            {{- '" + slash + "n' + message.content }}"
    last = "        {{- '<|im_end|>" + slash + "n' }}"
    return NL.join(
        [
            '{%- elif message.role == "assistant" %}',
            "        {{- '<|im_start|>' + message.role }}",
            '        {%- if message.content %}',
            content,
            '        {%- endif %}',
            '        {%- for tool_call in message.tool_calls %}',
            '            {%- if tool_call.function is defined %}',
            '                {%- set tool_call = tool_call.function %}',
            '            {%- endif %}',
            tool_open,
            '            {{- tool_call.name }}',
            arguments,
            '            {{- tool_call.arguments | tojson }}',
            tool_close,
            '        {%- endfor %}',
            last,
        ]
    )


def _call_new() -> str:
    lines = _call_old().split(NL)
    lines[1] = lines[1] + '{% generation %}'
    lines[-1] = "        {{- '<|im_end|>' }}{% endgeneration %}{{- " + _nl_token() + ' }}'
    return NL.join(lines)


def _patch_plain(template: str) -> str:
    lines = template.split(NL)
    hits = [index for index, line in enumerate(lines) if line.strip() == _COND]
    if len(hits) != 1:
        raise TemplateError(
            f'plain assistant condition found {len(hits)} times' + NL + _snippet(template)
        )
    index = hits[0]
    if index + 1 >= len(lines):
        raise TemplateError('plain assistant condition is the last line of the template')
    echo = lines[index + 1]
    if 'message.content' not in echo or '<|im_end|>' not in echo or 'message.role' not in echo:
        raise TemplateError('the line after the plain assistant condition is not the role echo: ' + echo)
    lines[index : index + 2] = _plain_new_lines(_indent(lines[index]), echo)
    return NL.join(lines)


def _patch_tool(template: str) -> tuple[str, str]:
    old = _call_old()
    if old not in template:
        return template, 'missing'
    return template.replace(old, _call_new(), 1), 'exact'


def patch_chat_template(template: str) -> tuple[str, str]:
    if '{% generation %}' in template or '{% endgeneration %}' in template:
        if template.count('{% generation %}') != template.count('{% endgeneration %}'):
            raise TemplateError('unbalanced generation tags')
        return template, 'generation tags already present'
    patched = _patch_plain(template)
    patched, tool_how = _patch_tool(patched)
    note = 'plain branch: line; tool branch: ' + tool_how
    if tool_how == 'missing':
        note += '; SQL rows have no tool calls, so the unpatched tool branch is unused'
    if patched.count('{% generation %}') < 1 or patched.count('{% endgeneration %}') < 1:
        raise TemplateError('generation tags were not inserted')
    return patched, note


def user_content(question: str, context: str) -> str:
    return 'Schema:' + NL + context.strip() + NL + NL + 'Question:' + NL + question.strip()


def build_messages(question: str, context: str, answer: str | None = None) -> list[dict]:
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': user_content(question, context)},
    ]
    if answer is not None:
        messages.append({'role': 'assistant', 'content': answer})
    return messages


def mmlu_messages(question: str, choices: list[str]) -> list[dict]:
    letters = 'ABCD'
    rendered = NL.join(f'{letters[index]}. {choice}' for index, choice in enumerate(choices))
    return [
        {'role': 'system', 'content': MMLU_SYSTEM_PROMPT},
        {'role': 'user', 'content': question.strip() + NL + NL + rendered},
    ]


def prompt_only(messages: list[dict]) -> list[dict]:
    return [message for message in messages if message['role'] != 'assistant']


def _first_word(answer: str) -> str:
    token: list[str] = []
    for char in answer.strip():
        if char.isalnum() or char == '_':
            token.append(char)
        elif token:
            break
    return ''.join(token)


def _as_list(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def _first_diff(left: str, right: str) -> str:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            start = max(0, index - 40)
            return f'at {index}: {left[start:index + 40]!r} != {right[start:index + 40]!r}'
    return f'lengths {len(left)} and {len(right)}'


def assert_assistant_mask(tokenizer, messages: list[dict], answer: str) -> dict:
    '''Patch ``tokenizer`` in place and reject an empty or shifted mask.'''
    original = tokenizer.chat_template
    patched, note = patch_chat_template(original)
    tokenizer.chat_template = patched
    try:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt = tokenizer.apply_chat_template(
            prompt_only(messages), tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        tokenizer.chat_template = original
        rendered_orig = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt_orig = tokenizer.apply_chat_template(
            prompt_only(messages), tokenize=False, add_generation_prompt=True
        )
    finally:
        tokenizer.chat_template = patched
    if rendered != rendered_orig or prompt != prompt_orig:
        detail = _first_diff(rendered, rendered_orig) if rendered != rendered_orig else _first_diff(prompt, prompt_orig)
        raise TemplateError('generation tags changed the rendered text (' + detail + ')')
    if 'assistant_masks' not in encoded:
        raise TemplateError('tokenizer did not return assistant_masks; the generation tags were ignored')
    mask = _as_list(encoded['assistant_masks'])
    ids = _as_list(encoded['input_ids'])
    kept = sum(mask)
    if kept <= 0:
        raise TemplateError('assistant loss mask is empty')
    trained = tokenizer.decode([token for token, flag in zip(ids, mask) if flag], skip_special_tokens=False)
    if 'SQLite expert' in trained:
        raise TemplateError('assistant mask includes the system prompt')
    keyword = _first_word(answer)
    if not keyword or keyword not in trained:
        raise TemplateError(
            'assistant mask decoded without the answer keyword ' + repr(keyword) + ': ' + repr(trained[:200])
        )
    return {
        'note': note,
        'assistant_tokens': int(kept),
        'sequence_tokens': len(mask),
        'masked_preview': trained[:300],
    }


def _self_check() -> None:
    echo = (
        "        {{- '<|im_start|>' + message.role + "
        + _nl_token()
        + " + message.content + '<|im_end|>' + "
        + _nl_token()
        + ' }}'
    )
    exact = 'START' + NL + _COND + NL + echo + NL + _call_old() + NL + 'TAIL'
    patched, note = patch_chat_template(exact)
    assert 'tool branch: exact' in note, note
    assert patched.count('{% generation %}') == 2, patched.count('{% generation %}')
    assert patched.count('{% endgeneration %}') == 2
    assert patched.startswith('START' + NL) and patched.endswith('TAIL')
    assert _COND not in patched
    assert 'not message.tool_calls' in patched
    assert len(_call_old().split(NL)) == 16

    fallback_src = 'HEAD' + NL + _COND + NL + ' ' + echo + NL + 'FOOT'
    fallback, fallback_note = patch_chat_template(fallback_src)
    assert 'tool branch: missing' in fallback_note, fallback_note
    assert '{% generation %}' in fallback and 'FOOT' in fallback
    assert _COND not in fallback
    assert (' ' + echo) in fallback

    messages = build_messages('How many?', 'CREATE TABLE t (a INT)', 'SELECT COUNT(*) FROM t')
    assert [item['role'] for item in messages] == ['system', 'user', 'assistant']
    assert prompt_only(messages)[-1]['role'] == 'user'
    assert _first_word('(SELECT COUNT(*) FROM t') == 'SELECT'
    mmlu = mmlu_messages('Which?', ['one', 'two', 'three', 'four'])
    assert 'A. one' in mmlu[1]['content'] and 'D. four' in mmlu[1]['content']
    twice, twice_note = patch_chat_template(patched)
    assert twice == patched
    assert 'already present' in twice_note
    print('formatting ok')


if __name__ == '__main__':
    _self_check()
