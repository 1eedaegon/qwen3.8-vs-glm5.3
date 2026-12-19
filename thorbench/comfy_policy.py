"""Closed ComfyUI tool contract and pinned, immutable workflow templates."""
import hashlib
import json
import re


WORKFLOWS = ('flux_image', 'moody_image', 'h3_video')
ID = re.compile(r'[a-f0-9]{32}')
PROMPT_LIMIT = 6000


def tool(name, description, properties, required=()):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties,
                           'required': list(required), 'additionalProperties': False}}}


TOOLS = [
    tool('comfy_list_workflows', 'List registered workflows, fixed limits and available reference image IDs.', {}),
    tool('comfy_status', 'Read live queue counts, available memory and this browser session jobs.', {}),
    tool('comfy_generate', 'Submit ONE asynchronous generation only when the latest user requests it. '
         'Returns a job ID, not a completed video. Use registered workflow and image IDs only.', {
             'workflow': {'type': 'string', 'enum': list(WORKFLOWS)},
             'prompt': {'type': 'string', 'minLength': 1, 'maxLength': PROMPT_LIMIT},
             'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2**32 - 1},
             'image_id': {'type': 'string', 'description': 'For H3: moody_portrait or a generated image ID from comfy_result.'}},
         ('workflow', 'prompt')),
    tool('comfy_result', 'Read this browser session job status and verified output links. Never guess completion.',
         {'job_id': {'type': 'string'}}, ('job_id',)),
    tool('comfy_cancel', 'Cancel ONLY a job owned by this browser session when explicitly requested.',
         {'job_id': {'type': 'string'}}, ('job_id',)),
]


def validate_call(name, args):
    spec = next((t['function']['parameters'] for t in TOOLS if t['function']['name'] == name), None)
    if spec is None or not isinstance(args, dict):
        raise ValueError('허용되지 않은 도구 또는 입력입니다.')
    if set(args) - spec['properties'].keys() or set(spec['required']) - args.keys():
        raise ValueError('도구 입력 항목이 맞지 않습니다.')
    if name in ('comfy_result', 'comfy_cancel') and not valid_id(args['job_id']):
        raise ValueError('유효한 작업 ID가 필요합니다.')
    if name != 'comfy_generate':
        return
    if args['workflow'] not in WORKFLOWS:
        raise ValueError('등록되지 않은 워크플로입니다.')
    prompt = args['prompt']
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= PROMPT_LIMIT or '\0' in prompt:
        raise ValueError('프롬프트는 1~6000자 문자열이어야 합니다.')
    seed = args.get('seed', 0)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError('seed는 0~4294967295 정수여야 합니다.')
    reference = args.get('image_id')
    if reference is not None and reference != 'moody_portrait' and not valid_id(reference):
        raise ValueError('등록된 이미지 ID만 사용할 수 있습니다. 경로와 URL은 받지 않습니다.')
    if reference is not None and args['workflow'] != 'h3_video':
        raise ValueError('이미지 참조는 H3 워크플로에서만 지원합니다.')


def valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


class Registry:
    def __init__(self, root):
        self.root = root
        manifest = json.loads((root / 'configs/comfy-chat-registry.json').read_text())
        if set(manifest) != set(WORKFLOWS):
            raise ValueError('Unexpected workflow registry')
        self.templates = {name: self._load(entry) for name, entry in manifest.items()}

    def _load(self, entry):
        directory = (self.root / 'configs').resolve()
        path = (directory / entry['file']).resolve()
        if path.parent != directory or path.suffix != '.json':
            raise ValueError('Unsafe template path')
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != entry['sha256']:
            raise ValueError('Workflow template checksum mismatch')
        return source

    def catalog(self):
        return [
            {'id': 'flux_image', 'description': 'FLUX.2 Klein image', 'width': 512, 'height': 512, 'steps': 4},
            {'id': 'moody_image', 'description': 'Moody Moss portrait image', 'width': 768, 'height': 1152,
             'note': '512x768 base plus fixed 1.5x latent refinement'},
            {'id': 'h3_video', 'description': 'MiniMax H3 image to video with audio',
             'width': 512, 'height': 768, 'frames': 107, 'fps': 24, 'steps': 8},
        ]

    def graph(self, workflow, prompt, seed, job_id, image=None):
        validate_call('comfy_generate', {'workflow': workflow, 'prompt': prompt, 'seed': seed})
        if not valid_id(job_id):
            raise ValueError('Invalid job identifier')
        graph = json.loads(self.templates[workflow])
        prefix = 'qwen-chat/' + job_id
        if workflow == 'flux_image':
            graph['74']['inputs']['text'] = prompt
            graph['73']['inputs']['noise_seed'] = seed
            for node in ('62', '66'):
                graph[node]['inputs'].update(width=512, height=512)
            graph['78']['inputs']['filename_prefix'] = prefix + '/image'
        elif workflow == 'moody_image':
            graph['4']['inputs']['text'] = prompt
            graph['7']['inputs']['noise_seed'] = seed
            graph['11']['inputs']['noise_seed'] = (seed + 69) % 2**32
            graph['9']['inputs']['filename_prefix'] = prefix + '/image'
        else:
            if not image:
                raise ValueError('H3에는 이미지 ID가 필요합니다.')
            graph['1']['inputs']['image'] = image
            graph['7']['inputs']['prompt'] = prompt
            graph['9']['inputs']['noise_seed'] = seed
            graph['16']['inputs']['filename_prefix'] = prefix + '/video'
        return graph
