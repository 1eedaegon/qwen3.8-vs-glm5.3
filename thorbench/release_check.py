"""After follow-up cleanup, check packaged chat and tool use with both profiles."""
import argparse
import asyncio
import json
from pathlib import Path
import signal
import time

import httpx

from .agent_smoke import chat_probe, prepare_project, run_agent
from .aligned_campaign import verify_loader
from .aligned_profiles import ROOT
from .aligned_runtime import managed_server
from .exploration_campaign import launch
from .packaged_qwen import embedded_plan, image_id
from .validation.backend import LIFECYCLE, ThorBackend
from .validation.records import atomic_json, digest_files
from .validation.traces import builtin_trace


def wait_followup(path, timeout=18000):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        state = json.loads((Path(path)/'state.json').read_text())
        if state['status'] == 'complete':
            ThorBackend(builtin_trace()).validate_previous(Path(path), state)
            return
        if state['status'] not in ('running', 'pending'):
            raise RuntimeError(f'follow-up did not complete: {state["status"]}')
        time.sleep(15)
    raise TimeoutError('follow-up did not finish within5hours')


async def measure(url, out):
    prepare_project(out)
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=120) as client:
        chat = await chat_probe(client, out)
        agent = await run_agent(client, out)
    return {'valid': chat['valid'] and agent['valid'], 'chat': chat, 'agent': agent}


def probe_profile(profile, out, image):
    batch = {'balanced':8192,'responsive':4096}[profile]
    spec = embedded_plan(launch('release-'+profile+'-'+str(time.time_ns()),3,batch,.5),image)
    spec = {**spec,'argv':[*spec['argv'],'--enable-prefix-caching',
                         '--enable-auto-tool-choice','--tool-call-parser','qwen3_coder']}
    directory = Path(out)/spec['name'].removeprefix('thor-aligned-')
    config = json.loads(LIFECYCLE.read_text())
    with managed_server(spec,config,directory,Path(out)/'active-plan.json') as server:
        verify_loader('r8b-mtp3',directory)
        result = asyncio.run(measure(server.url,directory))
    complete = json.loads((directory/'completion.json').read_text())
    clean = complete['shutdown_complete'] and not complete.get('memory_abort') and not complete.get('failure')
    return {**result,'profile':profile,'valid':result['valid'] and clean,'cleanup_verified':bool(clean),
            'directory':str(directory)}


def publish(out, result):
    rows = ['| 프로필 | 대화 유지 | 파일 수정·도구·테스트 | 종료 정리 |',
            '|---|---|---|---|']
    for item in result['profiles']:
        rows.append(f'| {item["profile"]} | {item["chat"]["valid"]} | {item["agent"]["valid"]} | {item["cleanup_verified"]} |')
    relative = Path(out).resolve().relative_to(ROOT)
    text = ('# 패키지 Qwen 코드·대화 연결 검증\n\n'
            f'상태: **{result["status"]}**. 실행 기록: [{relative}/checks.json](../{relative}/checks.json).\n\n'
            +'\n'.join(rows)+'\n\n'
            '코드 검사는 임시 stats.py를 읽고 수정하고6개 고정 테스트를 통과하는 짧은 도구 연결 시험이다. '
            '모델 출력 코드는 네트워크가 없는 읽기 전용 CPU 컨테이너에서 실행한다. '
            '일반 코딩 품질 벤치나 Codex·Claude Code UI 호환성 검증은 아니다. '
            '한국어 대화와 이전 턴의 확인 암호 재현을 별도로 확인한다.\n\n'
            '[컨테이너 실행 방법](THOR-QWEN-CONTAINER.md) · [성능 결과와 후보 설정](THOR-VALIDATION-FINAL.md)\n')
    (ROOT/'docs/THOR-AGENT-CHECK.md').write_text(text)


def run_checks(out):
    out = Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    backend, image = ThorBackend(builtin_trace()), image_id()
    result = {'status':'running','image_id':image,'profiles':[],
              'source_sha256':digest_files([Path(__file__),ROOT/'thorbench/agent_smoke.py',
                                ROOT/'thorbench/packaged_qwen.py',ROOT/'thorbench/packaged_entry.py'])}
    atomic_json(out/'checks.json',result)
    try:
        with backend.lock():
            with backend.paused(out):
                for profile in ('balanced','responsive'):
                    row = probe_profile(profile,out,image)
                    result = {**result,'profiles':[*result['profiles'],row]}
                    atomic_json(out/'checks.json',result)
        result = {**result,'status':'complete' if all(r['valid'] for r in result['profiles']) else 'invalid'}
    except (Exception,KeyboardInterrupt) as exc:
        result = {**result,'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    finally:
        result = {**result,'finished_at':time.time()}
        atomic_json(out/'checks.json',result)
        publish(out,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt('release check interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    if args.after:
        print('Waiting for follow-up completion and verified restoration',flush=True)
        wait_followup(args.after)
    result = run_checks(args.out)
    print(json.dumps({'status':result['status']}),flush=True)
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
