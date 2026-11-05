'''SQL and multiple-choice metrics.

Exact match is the task metric: lowercase, collapsed whitespace, one trailing
semicolon removed. Token F1 and the single-statement rate come from the same
generations. MMLU scoring takes the first standalone letter A-D.
'''

from __future__ import annotations

from collections import Counter

NL = chr(10)
_SQL_KEYWORDS = ('select', 'with', 'insert', 'update', 'delete', 'pragma')
_LETTERS = ('A', 'B', 'C', 'D')


def normalize_sql(text: str) -> str:
    collapsed = ' '.join(text.strip().lower().split())
    if collapsed.endswith(';'):
        collapsed = collapsed[:-1].rstrip()
    return collapsed


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_sql(prediction) == normalize_sql(gold)


def sql_tokens(text: str) -> list[str]:
    '''Words, with comparison operators kept intact. Whitespace is not significant.'''
    normalized = normalize_sql(text)
    tokens: list[str] = []
    index = 0
    while index < len(normalized):
        char = normalized[index]
        if char.isspace():
            index += 1
            continue
        if char.isalnum() or char == '_':
            end = index + 1
            while end < len(normalized) and (normalized[end].isalnum() or normalized[end] == '_'):
                end += 1
            tokens.append(normalized[index:end])
            index = end
            continue
        if char in '<>!=':
            end = index + 1
            while end < len(normalized) and normalized[end] in '<>!=':
                end += 1
            tokens.append(normalized[index:end])
            index = end
            continue
        tokens.append(char)
        index += 1
    return tokens


def token_f1(prediction: str, gold: str) -> float:
    predicted = sql_tokens(prediction)
    reference = sql_tokens(gold)
    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(reference)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(reference)
    return 2 * precision * recall / (precision + recall)


def is_single_sql(text: str) -> bool:
    '''One SQL statement, no fence, comment, or blank-line explanation.'''
    raw = text.strip()
    if not raw or '```' in raw or '--' in raw or '/*' in raw or (NL + NL) in raw:
        return False
    first = raw.split(None, 1)[0]
    word: list[str] = []
    for char in first:
        if char.isalnum() or char == '_':
            word.append(char.lower())
        else:
            break
    if ''.join(word) not in _SQL_KEYWORDS:
        return False
    body = raw.rstrip()
    if body.endswith(';'):
        body = body[:-1].rstrip()
    return ';' not in body


def parse_mmlu_letter(text: str) -> str | None:
    '''First standalone A-D. ``ANSWER`` does not count as A.'''
    tokens: list[str] = []
    current: list[str] = []
    for char in text.strip().upper():
        if char.isalpha():
            current.append(char)
        elif current:
            tokens.append(''.join(current))
            current = []
    if current:
        tokens.append(''.join(current))
    for token in tokens:
        if token in _LETTERS:
            return token
    return None


def score_sql(golds: list[str], predictions: list[str]) -> dict:
    if len(golds) != len(predictions) or not golds:
        raise ValueError('SQL scoring expects a non-empty aligned pair of lists')
    matches = [exact_match(prediction, gold) for prediction, gold in zip(predictions, golds)]
    f1_scores = [token_f1(prediction, gold) for prediction, gold in zip(predictions, golds)]
    singles = [is_single_sql(prediction) for prediction in predictions]
    count = len(golds)
    return {
        'exact_match': sum(matches) / count,
        'n_exact': int(sum(matches)),
        'token_f1': sum(f1_scores) / count,
        'single_sql_rate': sum(singles) / count,
        'n': count,
    }


def score_mmlu(letters: list[str], predictions: list[str]) -> dict:
    if len(letters) != len(predictions) or not letters:
        raise ValueError('MMLU scoring expects a non-empty aligned pair of lists')
    parsed = [parse_mmlu_letter(prediction) for prediction in predictions]
    correct = [guess == gold for guess, gold in zip(parsed, letters)]
    return {
        'mmlu_accuracy': sum(correct) / len(letters),
        'n_correct': int(sum(correct)),
        'n': len(letters),
        'n_unparsed': int(sum(guess is None for guess in parsed)),
    }


def _self_check() -> None:
    assert normalize_sql('SELECT  a  FROM t;') == 'select a from t'
    assert normalize_sql('SELECT a FROM t ;') == 'select a from t'
    assert exact_match('SELECT  a  FROM t;', 'select a from t')
    assert not exact_match('SELECT a FROM t', 'SELECT b FROM t')
    assert token_f1('SELECT a FROM t', 'SELECT a FROM t') == 1.0
    partial = token_f1('SELECT a FROM t', 'SELECT b FROM t')
    assert 0.0 < partial < 1.0
    assert sql_tokens('SELECT a FROM t WHERE b >= 2')[-2] == '>='
    assert is_single_sql('SELECT a FROM t')
    assert is_single_sql('  select a from t; ')
    assert is_single_sql('WITH x AS (SELECT 1) SELECT * FROM x')
    assert is_single_sql('SELECT a' + NL + 'FROM t')
    assert not is_single_sql('Here is the query:' + NL + 'SELECT a FROM t')
    assert not is_single_sql('```sql' + NL + 'SELECT a FROM t' + NL + '```')
    assert not is_single_sql('SELECT a FROM t; SELECT b FROM t')
    assert not is_single_sql('SELECT a FROM t; -- comment')
    assert parse_mmlu_letter('C') == 'C'
    assert parse_mmlu_letter('The answer is B.') == 'B'
    assert parse_mmlu_letter('b') == 'B'
    assert parse_mmlu_letter('Answer: C') == 'C'
    assert parse_mmlu_letter('maybe later') is None
    assert parse_mmlu_letter('ANSWER') is None
    sql = score_sql(['SELECT a FROM t', 'SELECT b FROM t'], ['select a from t;', 'nope'])
    assert sql['n'] == 2 and sql['exact_match'] == 0.5 and sql['n_exact'] == 1
    mmlu = score_mmlu(['A', 'C'], ['A', 'I think D'])
    assert mmlu['mmlu_accuracy'] == 0.5 and mmlu['n_unparsed'] == 0
    print('metrics ok')


if __name__ == '__main__':
    _self_check()
