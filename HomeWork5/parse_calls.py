'''ToolACE bracket calls and Qwen3-Coder XML. No torch or vLLM.'''

from __future__ import annotations

import json
from typing import Any


class ToolAceParseError(Exception):
    '''Raised when a bracket call list is recognizable but invalid.'''


_TYPE_MAP = {
    'dict': 'object',
    'float': 'number',
    'tuple': 'array',
    'any': 'string',
}

_NL = chr(10)
_TAB = chr(9)
_CR = chr(13)
_BS = chr(92)
_APOS = chr(39)
_QUOTE = chr(34)


def convert_bfcl_schema(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    converted = {key: convert_bfcl_schema(item) for key, item in value.items()}
    schema_type = converted.get('type')
    if isinstance(schema_type, str):
        converted['type'] = _TYPE_MAP.get(schema_type, schema_type)
    return converted


def to_openai_tool(schema: dict[str, Any]) -> dict[str, Any]:
    function = schema
    if schema.get('type') == 'function' and isinstance(schema.get('function'), dict):
        function = schema['function']
    return {'type': 'function', 'function': convert_bfcl_schema(function)}


def schema_index(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get('function', tool)
        if not isinstance(function, dict):
            continue
        name = function.get('name')
        params = function.get('parameters') or {}
        props = params.get('properties') if isinstance(params, dict) else {}
        if isinstance(name, str):
            index[name] = props if isinstance(props, dict) else {}
    return index


def _property_type(prop: Any) -> str:
    if not isinstance(prop, dict):
        return 'string'
    raw = prop.get('type', 'string')
    if isinstance(raw, list):
        raw = next((item for item in raw if item != 'null'), 'string')
    if not isinstance(raw, str):
        return 'string'
    return _TYPE_MAP.get(raw, raw)


def _strip_one_newline(text: str) -> str:
    if text.startswith(_NL):
        text = text[1:]
    if text.endswith(_NL):
        text = text[:-1]
    return text


def coerce_param(raw: str, schema_type: str) -> Any:
    text = _strip_one_newline(raw)
    kind = schema_type.lower()
    stripped = text.strip()
    if kind in {'integer', 'int'}:
        try:
            return int(stripped)
        except ValueError:
            try:
                number = float(stripped)
            except ValueError:
                return stripped
            if number.is_integer():
                return int(number)
            return stripped
    if kind in {'number', 'float'}:
        try:
            return float(stripped)
        except ValueError:
            return stripped
    if kind in {'boolean', 'bool'}:
        lowered = stripped.lower()
        if lowered in {'true', '1'}:
            return True
        if lowered in {'false', '0'}:
            return False
        return stripped
    if kind in {'array', 'object'}:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


def _closed_tool_call_bodies(text: str) -> list[str]:
    bodies: list[str] = []
    cursor = 0
    start_token = '<tool_call>'
    end_token = '</tool_call>'
    while True:
        start = text.find(start_token, cursor)
        if start < 0:
            break
        close = text.find(end_token, start + len(start_token))
        if close < 0:
            bodies.append(text[start + len(start_token) :])
            break
        bodies.append(text[start + len(start_token) : close])
        cursor = close + len(end_token)
    return bodies


def parse_qwen_calls(text: str, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    props = schema_index(tools)
    calls: list[dict[str, Any]] = []
    marker = '<function='
    for region in _closed_tool_call_bodies(text):
        cursor = 0
        while True:
            start = region.find(marker, cursor)
            if start < 0:
                break
            name_end = region.find('>', start)
            if name_end < 0:
                break
            close = region.find('</function>', name_end)
            name = region[start + len(marker) : name_end].strip()
            if not name:
                break
            if close < 0:
                arguments = _parse_parameters(region[name_end + 1 :], props.get(name, {}))
                calls.append({'name': name, 'arguments': arguments})
                break
            arguments = _parse_parameters(region[name_end + 1 : close], props.get(name, {}))
            calls.append({'name': name, 'arguments': arguments})
            cursor = close + len('</function>')
    return calls


def _parse_parameters(body: str, properties: dict[str, Any]) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    cursor = 0
    marker = '<parameter='
    while True:
        start = body.find(marker, cursor)
        if start < 0:
            break
        key_end = body.find('>', start)
        if key_end < 0:
            break
        key = body[start + len(marker) : key_end].strip()
        value_start = key_end + 1
        ends = []
        for token in ('</parameter>', '<parameter=', '</function>'):
            pos = body.find(token, value_start)
            if pos >= 0:
                ends.append(pos)
        value_end = min(ends) if ends else len(body)
        raw = body[value_start:value_end]
        arguments[key] = coerce_param(raw, _property_type(properties.get(key)))
        if body.startswith('</parameter>', value_end):
            cursor = value_end + len('</parameter>')
        else:
            cursor = value_end
    return arguments


def markup_error(text: str) -> str | None:
    pairs = (
        ('<tool_call>', '</tool_call>'),
        ('<function=', '</function>'),
        ('<parameter=', '</parameter>'),
    )
    if any(text.count(opening) != text.count(closing) for opening, closing in pairs):
        return 'unbalanced'
    calls = parse_qwen_calls(text, None)
    if text.count('<tool_call>') != len(calls):
        return 'unparsed'
    if not calls and any(tag in text for tag in ('<tool', '<function', '<parameter')):
        return 'leftover'
    return None


def looks_like_toolace_calls(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped.startswith('[') and stripped.endswith(']') and '(' in stripped)


def parse_toolace_assistant(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []
    if not looks_like_toolace_calls(stripped):
        return []
    return _Parser(stripped).parse_list()


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.i = 0

    def peek(self) -> str:
        if self.i < self.n:
            return self.text[self.i]
        return ''

    def skip_ws(self) -> None:
        while self.peek() and self.peek().isspace():
            self.i += 1

    def eat(self, expected: str) -> None:
        if not self.text.startswith(expected, self.i):
            raise ToolAceParseError('expected delimiter at ' + str(self.i))
        self.i += len(expected)

    def parse_list(self) -> list[dict[str, Any]]:
        self.skip_ws()
        self.eat('[')
        calls: list[dict[str, Any]] = []
        while self.i < self.n:
            self.skip_ws()
            if self.peek() == ']':
                self.i += 1
                break
            if self.peek() in {',', '\uFF0C'}:
                self.i += 1
                continue
            before = self.i
            calls.append(self.parse_call())
            if self.i <= before:
                raise ToolAceParseError('parser did not advance')
        else:
            raise ToolAceParseError('unclosed call list')
        self.skip_ws()
        if self.i != self.n:
            raise ToolAceParseError('trailing junk after call list')
        return calls

    def parse_call(self) -> dict[str, Any]:
        start = self.i
        in_string = False
        quote = ''
        name_at = -1
        while self.i < self.n:
            ch = self.text[self.i]
            if in_string:
                if ch == _BS:
                    self.i += 2
                    continue
                if ch == quote:
                    in_string = False
                self.i += 1
                continue
            if ch in {_APOS, _QUOTE}:
                in_string = True
                quote = ch
                self.i += 1
                continue
            if ch == '(':
                name_at = self.i
                break
            self.i += 1
        if name_at < 0:
            raise ToolAceParseError('call name has no parenthesis')
        name = self.text[start:name_at].strip()
        if not name:
            raise ToolAceParseError('empty call name')
        self.i = name_at + 1
        return {'name': name, 'arguments': self.parse_args()}

    def parse_args(self) -> dict[str, Any]:
        arguments: dict[str, Any] = {}
        while True:
            self.skip_ws()
            if self.peek() == ')':
                self.i += 1
                return arguments
            if self.peek() in {',', '\uFF0C'}:
                self.i += 1
                continue
            if self.peek() == '':
                raise ToolAceParseError('unclosed arguments')
            key = self.parse_key()
            self.skip_ws()
            self.eat('=')
            arguments[key] = self.parse_value()

    def parse_key(self) -> str:
        self.skip_ws()
        if self.peek() in {_APOS, _QUOTE}:
            return str(self.parse_string())
        start = self.i
        stop = set('=),[]{}(')
        stop.add(' ')
        stop.add(',')
        stop.add('\uFF0C')
        stop.add(_NL)
        stop.add(_TAB)
        while self.i < self.n and self.peek() not in stop:
            self.i += 1
        if self.i == start:
            raise ToolAceParseError('empty argument name')
        return self.text[start:self.i].strip()

    def parse_value(self) -> Any:
        self.skip_ws()
        ch = self.peek()
        if ch in {_APOS, _QUOTE}:
            return self.parse_string()
        if ch == '[':
            return self.parse_array()
        if ch == '{':
            return self.parse_object()
        return self.parse_atom()

    def parse_string(self) -> str:
        quote = self.text[self.i]
        self.i += 1
        chars: list[str] = []
        while self.i < self.n:
            ch = self.text[self.i]
            if ch == _BS:
                if self.i + 1 >= self.n:
                    raise ToolAceParseError('unterminated string')
                nxt = self.text[self.i + 1]
                mapping = {
                    'n': _NL,
                    't': _TAB,
                    'r': _CR,
                }
                mapping[_BS] = _BS
                mapping[_APOS] = _APOS
                mapping[_QUOTE] = _QUOTE
                chars.append(mapping.get(nxt, nxt))
                self.i += 2
                continue
            if ch == quote:
                self.i += 1
                return ''.join(chars)
            chars.append(ch)
            self.i += 1
        raise ToolAceParseError('unterminated string')

    def parse_array(self) -> list[Any]:
        self.eat('[')
        items: list[Any] = []
        while True:
            self.skip_ws()
            if self.peek() == ']':
                self.i += 1
                return items
            if self.peek() in {',', '\uFF0C'}:
                self.i += 1
                continue
            if self.peek() == '':
                raise ToolAceParseError('unclosed list')
            items.append(self.parse_value())

    def parse_object(self) -> Any:
        decoder = json.JSONDecoder()
        try:
            value, offset = decoder.raw_decode(self.text[self.i :])
        except json.JSONDecodeError as exc:
            raise ToolAceParseError('bad object') from exc
        self.i += offset
        return value

    def parse_atom(self) -> Any:
        start = self.i
        stop = set(',)]}')
        stop.add(' ')
        stop.add('(')
        stop.add('[')
        stop.add(']')
        stop.add('{')
        stop.add('\uFF0C')
        stop.add(_NL)
        stop.add(_TAB)
        stop.add(_APOS)
        stop.add(_QUOTE)
        while self.i < self.n and self.peek() not in stop:
            self.i += 1
        token = self.text[start:self.i].strip()
        if not token:
            raise ToolAceParseError('empty value')
        lowered = token.lower()
        if lowered == 'true':
            return True
        if lowered == 'false':
            return False
        if lowered in {'null', 'none'}:
            return None
        if _is_int(token):
            return int(token)
        if _is_float(token):
            return float(token)
        return token


def _is_int(token: str) -> bool:
    body = token[1:] if token[:1] in {'+', '-'} else token
    return bool(body) and body.isdigit()


def _is_float(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _xml_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return 'null'
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def calls_to_xml(calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for call in calls:
        name = str(call['name'])
        arguments = call.get('arguments') or {}
        lines = ['<tool_call>', '<function=' + name + '>']
        for key, value in arguments.items():
            rendered = _xml_value(value)
            lines.append('<parameter=' + str(key) + '>' + _NL + rendered + _NL + '</parameter>')
        lines.append('</function>')
        lines.append('</tool_call>')
        blocks.append(_NL.join(lines))
    return _NL.join(blocks)


def canonical_calls(calls: list[dict[str, Any]]) -> list[str]:
    rows = []
    for call in calls:
        payload = json.dumps(call.get('arguments') or {}, sort_keys=True, ensure_ascii=False)
        rows.append(str(call['name']) + _NL + payload)
    return sorted(rows)
