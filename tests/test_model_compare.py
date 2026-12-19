import json

import httpx
import pytest

from thorbench import model_compare as c


def test_aligned_arguments_remove_conflicting_cache_without_mutating():
    original = ['--max-model-len', '262144', '--max-num-seqs', '4',
                '--max-num-batched-tokens', '8192', '--enable-prefix-caching',
                '--gpu-memory-utilization', '0.75']
    aligned = c.aligned_arguments(original)
    assert original[1] == '262144'
    for flag, value in c.COMMON.items():
        assert aligned.count(flag) == 1
        assert aligned[aligned.index(flag)+1] == value
    assert '--enable-prefix-caching' not in aligned
    assert aligned.count('--no-enable-prefix-caching') == 1
    assert aligned[aligned.index('--gpu-memory-utilization')+1] == '0.1'


def test_payload_has_same_text_and_output_cap_with_native_thinking_controls():
    q = c.request_body('qwen', 'same input')
    i = c.request_body('inkling', 'same input')
    assert q['messages'] == i['messages']
    assert q['max_tokens'] == i['min_tokens'] == c.OUTPUT_TOKENS
    assert q['ignore_eos'] and i['ignore_eos']
    assert q['chat_template_kwargs'] == {'enable_thinking': False}
    assert i['chat_template_kwargs'] == {'reasoning_effort': 'none'}
    with pytest.raises(ValueError):
        c.request_body('typo', 'text')


@pytest.mark.parametrize('changes', [{'usage': {'completion_tokens': 255}},
    {'finish_reason': 'stop'}, {'cached_tokens': 12}, {'valid': False}])
def test_invalid_fixed_length_samples_are_rejected(changes):
    row = {'valid': True, 'usage': {'completion_tokens': 256},
           'finish_reason': 'length', 'cached_tokens': 0}
    assert c.checked(row)['valid']
    assert not c.checked({**row, **changes})['valid']


def test_summary_weights_restarts_equally_and_keeps_missing_visible_ttft():
    rows = [{'model':'qwen','restart':r,'case':'short','phase':'measurement',
             'valid':True,'ttft_generation_s':x,'ttft_content_s':None,
             'decode_chunk_estimate_tps':10*x,'elapsed_s':2*x,
             'usage':{'prompt_tokens':100,'completion_tokens':256},'content':''}
            for r, values in [(1,[1,1,100]),(2,[3,3,3]),(3,[5,5,5])] for x in values]
    summary = c.summarize(rows)[0]
    assert summary['ttft_generation_s']['median'] == 3
    assert summary['ttft_generation_s']['min'] == 1
    assert summary['valid_samples'] == 9
    assert summary['no_visible_content_samples'] == 9
    assert summary['ttft_content_s'] is None


def test_empty_summary_and_invalid_samples_are_not_hidden():
    assert c.summarize([]) == []
    row={'model':'inkling','restart':1,'case':'short','phase':'measurement','valid':False}
    result=c.summarize([row])[0]
    assert result['invalid_samples'] == 1 and result['valid_samples'] == 0
    assert result['ttft_generation_s'] is None


def test_prompts_are_fixed_and_distinct():
    assert c.prompts() == c.prompts()
    assert set(c.prompts()) == {'short', 'code', 'long'}
    assert len(c.prompts()['long']) > len(c.prompts()['code']) > len(c.prompts()['short'])


def test_http_stream_uses_shared_parser_and_saves_evidence(tmp_path):
    import asyncio
    def handler(request):
        body=json.loads(request.content)
        assert body['stream'] and body['stream_options']['include_usage']
        events=[{'choices':[{'delta':{'content':'Hello'},'finish_reason':None}]},
                {'choices':[{'delta':{'content':' world'},'finish_reason':'length'}]},
                {'choices':[],'usage':{'prompt_tokens':30,'completion_tokens':256,
                 'prompt_tokens_details':{'cached_tokens':0}}}]
        data=''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n'
        return httpx.Response(200,text=data,headers={'content-type':'text/event-stream'})
    async def run():
        async with httpx.AsyncClient(base_url='http://fixture',transport=httpx.MockTransport(handler)) as client:
            return await c.sample(client,'qwen',1,'short','measurement',0,tmp_path)
    result=asyncio.run(run())
    assert result['valid']
    assert result['content'] == 'Hello world'
    assert list(tmp_path.glob('*.json'))
