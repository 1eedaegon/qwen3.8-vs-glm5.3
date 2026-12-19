"""Local acceptance run of the portable entrypoint; restores prior host services."""
import asyncio
import argparse
import json
from pathlib import Path
import re
import signal
import subprocess
import time

from thorbench import runner, runtime
from thorbench.aligned_campaign import verify_loader
from thorbench.aligned_runtime import recover
from thorbench.release_check import measure
from thorbench.validation.backend import LIFECYCLE, ThorBackend
from thorbench.validation.records import atomic_json
from thorbench.validation.traces import builtin_trace

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent/'acceptance'
DATA = ROOT/'qwen-data'
IMAGE = json.loads((OUT.parent/'image.json').read_text())['image_id']
NAME = 'thor-portable-check-'+str(time.time_ns())


def cleanup():
    found = subprocess.run(['docker','inspect',NAME],capture_output=True,text=True,timeout=20)
    if found.returncode:
        pattern = rf'(?:error(?: response from daemon)?:\s*)?no such (?:object|container):\s*{re.escape(NAME)}'
        if re.fullmatch(pattern, found.stderr.strip(), flags=re.IGNORECASE):
            return
        raise RuntimeError('cannot verify portable container identity')
    row = json.loads(found.stdout)[0]
    labels = row['Config'].get('Labels',{})
    matches = any(m['Source']==str(DATA) and m['Destination']=='/data' for m in row['Mounts'])
    if row['Name']!='/'+NAME or row['Image']!=IMAGE or labels.get('thorbench.portable-check')!=NAME or not matches:
        raise RuntimeError('portable container identity mismatch; refusing stop')
    subprocess.run(['docker','stop','--time','120',row['Id']],check=True,timeout=140)


def probe(config):
    directory = OUT/'server'
    directory.mkdir()
    argv = ['docker','run','--rm','--init','--pull=never','--name',NAME,'--runtime=nvidia',
            '--ipc=host','--stop-timeout=120','-p','127.0.0.1:18090:8000',
            '--label','thorbench.managed=true','--label','thorbench.portable-check='+NAME,
            '-e','THOR_PROFILE=balanced','-v',str(DATA)+':/data',IMAGE]
    atomic_json(directory/'launch.json',{'argv':argv,'image_id':IMAGE,'data':str(DATA)})
    with runtime.MemoryPolicy():
        runner.settle_memory(config)
        before = runner.reusable_memory(config)
        start = time.monotonic()
        server = runtime.Server(argv,{},18090,directory,startup_timeout=1800,
                                stop_timeout=120,min_available_bytes=8*2**30)
        try:
            with server:
                atomic_json(directory/'ready.json',{'startup_s':time.monotonic()-start})
                verify_loader('r8b-mtp3',directory)
                result = asyncio.run(measure(server.url,directory))
                atomic_json(directory/'probe.json',result)
        finally:
            cleanup()
            released = recover(config,before)
            atomic_json(directory/'completion.json',{'cleanup_verified':True,
                        'memory_abort':server.memory_abort,'release':released})
    return {**result,'valid':result['valid'] and not server.memory_abort}


def main():
    OUT.mkdir(mode=0o700,exist_ok=False)
    result = {'status':'running','image_id':IMAGE}
    atomic_json(OUT/'result.json',result)
    try:
        backend = ThorBackend(builtin_trace())
        with backend.lock():
            with backend.paused(OUT):
                measured = probe(json.loads(LIFECYCLE.read_text()))
        result = {**result,**measured,'status':'complete' if measured['valid'] else 'invalid'}
    except (Exception,KeyboardInterrupt) as exc:
        result = {**result,'status':'failed','error':f'{type(exc).__name__}: {exc}'}
    finally:
        atomic_json(OUT/'result.json',result)
    print(json.dumps({'status':result['status'],'error':result.get('error')}),flush=True)
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    selected = parser.parse_args().out.resolve()
    if selected.parent != OUT.parent:
        parser.error('--out must be a sibling of the default acceptance directory')
    OUT = selected
    def interrupt(*_):
        raise KeyboardInterrupt('portable acceptance interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    raise SystemExit(main())
