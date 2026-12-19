"""Pinned FP4-Local profiles; model bytes shared, vision excluded explicitly."""
import json
from pathlib import Path
import re

from .aligned_runtime import CAMPAIGN, command

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'runs/thor-aligned-20261117/preparation'
STORE = Path.home() / '.cache/thorbench'
REVISION = 'b9ce18a6887e18c089fdea8509a33e63429a3300'
MODEL = STORE / 'models/qwen/fp4-local' / (REVISION + '-flat-aligned-text')
VLLM = 'vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e'
SGLANG = 'sha256:30011d0eb7c9ce905eca2e71f0bdf6b7580ecc041c48ed1184e9876c58472f5b'
VARIANTS = ('sglang-off', 'r8b-off', 'r8b-mtp3', 'r8b-mtp4')


def overlay_mounts():
    mounts = {}
    for root in [PREP/'loader-overlay', *(PREP/'overlays').iterdir()]:
        for package in ('vllm', 'flashinfer'):
            for path in (root/package).rglob('*.py'):
                target = '/usr/local/lib/python3.12/dist-packages/' + str(path.relative_to(root))
                if target in mounts:
                    raise ValueError(f'duplicate overlay target: {target}')
                mounts = {**mounts, target: str(path)}
    return mounts


def vllm_args(variant, slots, context):
    args = ['--model', str(MODEL), '--served-model-name', 'qwen', '--host', '127.0.0.1',
        '--port', '18090', '--language-model-only', '--max-model-len', str(context),
        '--max-num-seqs', str(slots), '--max-num-batched-tokens', '8192',
        '--gpu-memory-utilization', '0.75', '--kv-cache-memory-bytes', str(8*2**30),
        '--kv-cache-dtype', 'bfloat16', '--mamba-cache-dtype', 'bfloat16',
        '--mamba-ssm-cache-dtype', 'bfloat16', '--performance-mode', 'throughput',
        '--optimization-level', '3', '--async-scheduling', '--disable-flashinfer-autotune',
        '--reasoning-parser', 'qwen3', '--enable-prompt-tokens-details',
        '--compilation-config', json.dumps({'cudagraph_mode': 'PIECEWISE',
            'cudagraph_num_of_warmups': 5, 'cudagraph_capture_sizes': [1,2,3,4,5,6,7,8,12,16,20]})]
    if variant != 'r8b-off':
        args += ['--speculative-config', json.dumps({'method': 'mtp', 'num_speculative_tokens': int(variant[-1])})]
    return args


def sglang_args(slots, context):
    source = ROOT/'runs/round7-20261109-radixark/configs/sglang-fp4local-off-agent.chat.config.json'
    config = json.loads(source.read_text())
    args = config['engines']['sglang-r7']['args']
    replacements = {'--max-total-tokens': str(context), '--cuda-graph-max-bs-decode': str(slots)}
    adjusted = [replacements.get(args[i-1], value) if i else value for i, value in enumerate(args)]
    return ['--model-path', str(MODEL), '--served-model-name', 'qwen', '--host', '127.0.0.1',
        '--port', '18090', '--context-length', str(context), '--max-running-requests', str(slots),
        '--mem-fraction-static', '0.94', '--kv-cache-dtype', 'auto',
        '--enable-metrics', '--enable-cache-report', *adjusted]


def plan(variant, identifier, slots=4, context=16384):
    if not re.fullmatch(r'[a-z0-9-]+', identifier):
        raise ValueError('invalid experiment identifier')
    if variant not in VARIANTS or slots not in (1, 4) or context not in (16384, 262144):
        raise ValueError('unsupported experiment profile')
    if variant == 'sglang-off' and context != 16384:
        raise ValueError('SGLang long capacity not validated')
    image = SGLANG if variant == 'sglang-off' else VLLM
    name = 'thor-aligned-'+identifier
    args = ['docker', 'run', '--rm', '--init', '--name', name, '--runtime', 'nvidia',
        '--network', 'host', '--ipc', 'host', '--label', 'thorbench.campaign='+CAMPAIGN,
        '--label', 'thorbench.managed=true',
        '--mount', f'type=bind,src={STORE},dst={STORE},readonly', '-e', 'HF_HUB_OFFLINE=1']
    cache = STORE/'engine-cache/aligned-vllm'
    if variant == 'sglang-off':
        cache = STORE/'engine-cache/sglang-round7'
        for env in ('TRANSFORMERS_OFFLINE=1', 'CUTE_DSL_ARCH=sm_110a', 'TORCH_CUDA_ARCH_LIST=11.0a',
                    'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False,pinned_max_round_threshold_mb:1024'):
            args += ['-e', env]
        args += ['-v', f'{cache}:/root/.cache', '--entrypoint', 'python3', image,
                 '-m', 'sglang.launch_server', *sglang_args(slots, context)]
    else:
        for target, source in sorted(overlay_mounts().items()):
            args += ['--mount', f'type=bind,src={source},dst={target},readonly']
        args += ['-v', f'{cache}:/root/.cache', '-v', f'{cache}/flashinfer:/ws',
                 '-v', f'{PREP}/assets:/opt/qwen4exp:ro']
        for env in ('VLLM_PLE_DISK=1', 'VLLM_PLE_DISK_PREFETCH=1', 'VLLM_PLE_DISK_CACHE_GB=0.5',
                    'VLLM_MARLIN_USE_ATOMIC_ADD=0', 'QWEN4EXP_DRAFT_VOCAB=/opt/qwen4exp/draft_vocab_code_47149.npy',
                    'QWEN4EXP_MTP_DENSE_FP8=1', 'QWEN4EXP_FP8_FORMAT=fp8_per_block',
                    'QWEN4EXP_DRAFT_HEAD_FP8=1', 'VLLM_SPEC_STEP_DRAFT_FULL_CG=1',
                    'QWEN4EXP_LM_HEAD_SCREENED=1', 'QWEN4EXP_HC_FP8=1', 'VLLM_MXFP8_TACTIC=256:8',
                    'FLASHINFER_CUDA_ARCH_LIST=11.0a', 'FLASHINFER_WORKSPACE_BASE=/ws',
                    'VLLM_SPEC_STEP_TIMING=200', 'MAX_JOBS=3'):
            args += ['-e', env]
        args += ['--entrypoint', 'python3', image, '-m', 'vllm.entrypoints.openai.api_server',
                 *vllm_args(variant, slots, context)]
    image_id = command(['docker', 'image', 'inspect', '--format', '{{.Id}}', image]).strip()
    return {'name': name, 'variant': variant, 'argv': args, 'model': str(MODEL),
        'model_flag': '--model-path' if variant == 'sglang-off' else '--model', 'image_id': image_id,
        'port': 18090, 'context': context, 'slots': slots, 'model_revision': REVISION, 'vision': False,
        'differences_from_public': '8GiB fixed vLLM KV pool, common context/slots, localhost; same R8b kernels'}
