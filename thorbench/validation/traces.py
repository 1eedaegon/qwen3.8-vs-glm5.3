"""Explicit plaintext replay traces; only annotated system metadata is stabilized."""
import copy
import json
from pathlib import Path

MAX_TRACE_BYTES = 2*1024*1024


def builtin_trace():
    reference = '\n'.join(f'Module{i:03}: validate bounds, preserve cache keys, '
                          'and release owned buffers only after completion.' for i in range(96))
    questions = {'dialogue': '비동기 작업의 버퍼 수명과 캐시 키를 분리해야 하는 이유를 설명해줘.',
                 'code': 'Python asyncio에서 소유한 작업만 취소하고 예외를 보존하는 예제를 작성해줘.'}
    traces = {}
    for kind, question in questions.items():
        rows = []
        for turn in range(3):
            marker = f'[request-id:{turn:04}]'
            history = [{'role': 'system', 'content': marker+'\nAnswer in Korean.\n'+reference},
                       {'role': 'user', 'content': question}]
            for prior in range(turn):
                history = history + [{'role': 'assistant', 'content': ('상태와 자원의 소유권을 분리해서 관리합니다.\n'*80)},
                            {'role': 'user', 'content': f'검증 단계{prior+1}을 구체적인 예제로 설명해줘.'}]
            rows = rows + [{'messages': history, 'metadata_original': marker,
                      'metadata_stable': '[request-id:0000]'}]
        traces = {**traces, kind: rows}
    return {'version': 1, 'source': 'synthetic', 'description': 'Controlled Korean/code replay fixture',
            'followup': '방금 생성한 답변의 핵심을 한 문장으로 요약해줘.', 'traces': traces}


def validate_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        raise ValueError('trace snapshot must be an object')
    messages = snapshot.get('messages')
    if not isinstance(messages, list) or not 2 <= len(messages) <= 100:
        raise ValueError('snapshot must contain2..100 plaintext messages')
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                or message['role'] not in ('system', 'user', 'assistant')
                or not isinstance(message['content'], str) or not message['content']):
            raise ValueError('only nonempty plaintext system/user/assistant messages are supported')
    if messages[0]['role'] != 'system' or messages[-1]['role'] != 'user':
        raise ValueError('snapshot must start with system and end with user')
    original, stable = snapshot.get('metadata_original'), snapshot.get('metadata_stable')
    if (not isinstance(original, str) or not original or not isinstance(stable, str)
            or not stable or messages[0]['content'].count(original) != 1):
        raise ValueError('declare one exact system metadata substring and its stable replacement')


def validate_trace(trace):
    if not isinstance(trace, dict) or trace.get('version') != 1:
        raise ValueError('unsupported trace version')
    if trace.get('source') not in ('synthetic', 'captured'):
        raise ValueError('trace source must be synthetic or captured')
    if not isinstance(trace.get('followup'), str) or not trace['followup']:
        raise ValueError('trace requires a followup question')
    if not isinstance(trace.get('traces'), dict) or set(trace['traces']) != {'dialogue', 'code'}:
        raise ValueError('trace requires dialogue and code snapshots')
    for snapshots in trace['traces'].values():
        if not isinstance(snapshots, list) or not 2 <= len(snapshots) <= 20:
            raise ValueError('each trace requires2..20 snapshots')
        for snapshot in snapshots:
            validate_snapshot(snapshot)
    if len(json.dumps(trace, ensure_ascii=False).encode()) > MAX_TRACE_BYTES:
        raise ValueError('trace exceeds2MiB')
    return trace


def load_trace(path=None):
    if path is None:
        return validate_trace(builtin_trace())
    path = Path(path)
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise ValueError('trace exceeds2MiB')
    return validate_trace(json.loads(path.read_text()))


def messages_for(snapshot, mode):
    if mode not in ('original', 'stable'):
        raise ValueError('unknown serialization mode')
    validate_snapshot(snapshot)
    original = snapshot['messages']
    first = original[0]['content']
    if mode == 'stable':
        first = first.replace(snapshot['metadata_original'], snapshot['metadata_stable'], 1)
    return [{'role': 'system', 'content': first}, *copy.deepcopy(original[1:])]
