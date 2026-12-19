import pytest

from thorbench import optimized_compare as bench


def test_qwen_overrides_preserve_input():
    original = ['--speculative-config', '{"method":"mtp","num_speculative_tokens":3}',
                '--max-num-seqs', '4', '--enable-prefix-caching']
    result = bench.arguments(original, 'qwen-mtp4')
    assert original[-1] == '--enable-prefix-caching'
    assert result[result.index('--max-num-seqs') + 1] == '1'
    assert result[result.index('--max-num-batched-tokens') + 1] == '8192'
    assert '"num_speculative_tokens": 4' in result[result.index('--speculative-config') + 1]
    assert '--enable-prefix-caching' not in result


def test_inkling_split_cache_and_head_are_independent():
    args = bench.arguments([], 'inkling-split')
    assert args[args.index('--kv-cache-dtype') + 1] == 'fp8_e4m3'
    assert args[args.index('--kv-cache-memory-bytes') + 1] == str(20 * 2**30)
    qwen = bench.arguments([], 'qwen-mtp3')
    assert qwen[qwen.index('--kv-cache-memory-bytes') + 1] == str(8 * 2**30)
    assert '"kv_cache_dtype": "bfloat16"' in args[args.index('--speculative-config') + 1]
    assert bench.environment('inkling-head') == {'MJOLNIR_LM_HEAD': 'fp8'}
    assert bench.environment('inkling-base') == {'MJOLNIR_LM_HEAD': ''}
    assert bench.environment('qwen-mtp3') == {}


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        bench.arguments([], 'inkling-dspark11')


def test_fixed_and_natural_requests_are_distinct():
    fixed = bench.body('qwen', 'hello', 'fixed')
    natural = bench.body('inkling', 'hello', 'natural')
    assert fixed['min_tokens'] == fixed['max_tokens'] == 1024
    assert fixed['ignore_eos'] is True
    assert natural['max_tokens'] == 4096
    assert 'ignore_eos' not in natural and 'min_tokens' not in natural
    assert natural['chat_template_kwargs'] == {'reasoning_effort': 'none'}


def test_gate_keeps_truncated_answers_out_of_complete_count():
    row = {'valid': True, 'usage': {'completion_tokens': 1024},
           'finish_reason': 'length', 'cached_tokens': 0, 'content': 'partial'}
    assert bench.checked(row, 'fixed')['valid']
    assert not bench.checked(row, 'natural')['answer_complete']
    assert not bench.checked({**row, 'cached_tokens': 5}, 'fixed')['valid']
    assert bench.checked({**row, 'finish_reason': 'stop'}, 'natural')['answer_complete']


def test_selection_uses_equal_case_weights_and_rejects_missing_cases():
    rows = [{'variant': v, 'case': case, 'phase': 'fixed', 'valid': True,
             'elapsed_s': elapsed} for v, elapsed in [('qwen-mtp3', 20), ('qwen-mtp4', 10)]
            for case in ('short', 'code', 'long')]
    assert bench.winner(rows, 'qwen') == 'qwen-mtp4'
    assert bench.winner(rows[:-1], 'qwen') == 'qwen-mtp3'
    with pytest.raises(ValueError):
        bench.winner([], 'inkling')


def test_confirmation_excludes_unrepeated_fast_screening_candidate():
    rows = [{'variant': variant, 'restart': restart, 'case': case, 'phase': 'fixed',
             'valid': True, 'elapsed_s': elapsed}
            for variant, restarts, elapsed in [('inkling-base', (1, 2), 20),
                                               ('inkling-head', (3,), 10)]
            for restart in restarts for case in ('short', 'code', 'long')]
    assert bench.confirmed_winner(rows, 'inkling') == 'inkling-base'
    incomplete = {**rows[-1], 'restart': 4}
    assert bench.confirmed_winner([*rows, incomplete], 'inkling') == 'inkling-base'
