"""Comfy-only dispatcher, persistent job ownership and scoped memory guard."""
import logging
from pathlib import PurePosixPath
import secrets
import sqlite3
import threading
import time
import uuid

import httpx

from .comfy_policy import validate_call
from .comfy_store import Store, TERMINAL
from .runtime import available_memory


GIB = 2**30


class Bridge:
    def __init__(self, registry, store, client, memory=available_memory):
        self.registry, self.store, self.client, self.memory = registry, store, client, memory
        self.lock = threading.RLock()

    def request(self, method, path, **kwargs):
        response = self.client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    def call(self, owner, name, args):
        try:
            validate_call(name, args)
            with self.lock:
                result = {'ok': True, **self.dispatch(owner, name, args)}
                logging.info('Comfy tool=%s status=%s job=%s', name, result.get('status'), result.get('job_id'))
                return result
        except (ValueError, httpx.HTTPError, KeyError, TypeError, sqlite3.Error) as exc:
            logging.warning('Comfy tool rejected: %r (%s)', name, type(exc).__name__)
            error = str(exc) if isinstance(exc, ValueError) else 'ComfyUI 응답 오류입니다. 서버 상태를 확인하세요.'
            return {'ok': False, 'error': error}

    def dispatch(self, owner, name, args):
        if name == 'comfy_list_workflows':
            return {'workflows': self.registry.catalog(),
                    'reference_images': [{'image_id': 'moody_portrait', 'description': '기존 성인 인물 기준 사진'}]}
        if name == 'comfy_status':
            queue = self.request('GET', '/queue')
            jobs = [self.public(self.refresh(j)) for j in self.store.jobs(owner)[:20]]
            return {'running_count': len(queue['queue_running']), 'pending_count': len(queue['queue_pending']),
                    'available_gib': round(self.memory() / GIB, 2), 'jobs': jobs}
        if name == 'comfy_generate':
            return self.generate(owner, args)
        job = self.store.job(owner, args['job_id'])
        if job is None:
            raise ValueError('이 브라우저에서 생성한 작업 ID가 아닙니다.')
        if name == 'comfy_cancel':
            return self.public(self.cancel(job))
        return self.public(self.refresh(job))

    def image_reference(self, owner, image_id):
        if image_id == 'moody_portrait':
            return 'Moody-Gal-HD.png'
        asset = self.store.asset(owner, image_id) if image_id else None
        if asset is None or asset['kind'] != 'image':
            raise ValueError('H3에는 등록된 참조 사진 또는 이 브라우저에서 생성한 이미지 ID가 필요합니다.')
        return asset['subfolder'] + '/' + asset['filename'] + ' [output]'

    def generate(self, owner, args):
        queue = self.request('GET', '/queue')
        if queue['queue_running'] or queue['queue_pending']:
            raise ValueError('ComfyUI에 진행/대기 작업이 있습니다. 완료 후 다시 요청하세요.')
        if any(self.refresh(j)['status'] not in TERMINAL for j in self.store.jobs(active=True)):
            raise ValueError('아직 완료 여부가 확인되지 않은 작업이 있습니다. 상태 조회 또는 취소가 필요합니다.')
        if self.memory() < 16 * GIB:
            raise ValueError('가용 메모리가 16GiB 미만입니다. 새 생성 요청을 보류합니다.')
        image = self.image_reference(owner, args.get('image_id')) if args['workflow'] == 'h3_video' else None
        job_id, prompt_id = uuid.uuid4().hex, str(uuid.uuid4())
        seed = args.get('seed', secrets.randbelow(2**32))
        graph = self.registry.graph(args['workflow'], args['prompt'], seed, job_id, image)
        job = self.store.save_job({'id': job_id, 'owner': owner, 'prompt_id': prompt_id,
                                  'workflow': args['workflow'], 'seed': seed, 'status': 'submitting',
                                  'created_at': time.time(), 'assets': []})
        return self.submit(job, graph)

    def submit(self, job, graph):
        try:
            result = self.request('POST', '/prompt', json={'prompt': graph, 'prompt_id': job['prompt_id']})
            if result.get('prompt_id') != job['prompt_id']:
                raise ValueError('Unexpected upstream job identity')
            status = 'queued'
        except httpx.HTTPStatusError as exc:
            status = 'failed' if 400 <= exc.response.status_code < 500 else 'unknown'
        except (httpx.HTTPError, ValueError):
            status = 'unknown'  # Never retry an ambiguous submission.
        saved = self.store.save_job({**job, 'status': status})
        return {**self.public(saved), 'note': '접수 상태입니다. success 및 결과 파일 확인 전에는 생성 완료가 아닙니다.'}

    def refresh(self, job):
        if job['status'] in TERMINAL:
            return job
        history = self.request('GET', '/history/' + job['prompt_id']).get(job['prompt_id'])
        if history:
            status = 'success' if history.get('status', {}).get('status_str') == 'success' else 'failed'
            if status == 'failed' and job['status'] == 'cancel_requested':
                status = 'cancelled'
            assets = self.outputs(job, history.get('outputs', {})) if status == 'success' else []
            return self.store.save_job({**job, 'status': status, 'assets': assets})
        queue = self.request('GET', '/queue')
        running = any(r[1] == job['prompt_id'] for r in queue['queue_running'])
        pending = any(r[1] == job['prompt_id'] for r in queue['queue_pending'])
        status = 'running' if running else 'queued' if pending else 'unknown'
        if job['status'] == 'cancel_requested':
            status = 'cancel_requested' if running or pending else 'cancelled'
        return self.store.save_job({**job, 'status': status})

    def outputs(self, job, outputs):
        assets = []
        for node in outputs.values():
            for field in ('images', 'videos', 'gifs', 'audio'):
                for item in node.get(field, []):
                    asset = self.safe_asset(job, item)
                    if asset:
                        self.store.save_asset(job['owner'], asset)
                        assets.append({'image_id': asset['id'], 'kind': asset['kind'],
                                       'url': '/comfy/media/' + asset['id']})
        return assets

    @staticmethod
    def safe_asset(job, item):
        if not isinstance(item, dict):
            return None
        name, folder = item.get('filename', ''), item.get('subfolder', '')
        if (not isinstance(name, str) or not name or any(c in name for c in '/\\\0')
                or folder != 'qwen-chat/' + job['id'] or item.get('type') != 'output'):
            return None
        suffix = PurePosixPath(name).suffix.lower()
        kinds = {'.png': 'image', '.jpg': 'image', '.webp': 'image', '.mp4': 'video',
                 '.webm': 'video', '.wav': 'audio', '.flac': 'audio'}
        if suffix not in kinds:
            return None
        asset_id = uuid.uuid5(uuid.NAMESPACE_URL, job['id'] + '/' + name).hex
        return {'id': asset_id, 'job_id': job['id'], 'filename': name, 'subfolder': folder,
                'type': 'output', 'kind': kinds[suffix]}

    def cancel(self, job):
        job = self.refresh(job)
        if job['status'] in TERMINAL:
            return job
        result = self.request('POST', '/api/jobs/' + job['prompt_id'] + '/cancel', json={})
        status = 'cancel_requested' if result.get('cancelled') else job['status']
        # A timed-out submission might still be validating upstream. A missing
        # job is not proof it will never be enqueued; keep unknown fail-closed.
        return self.store.save_job({**job, 'status': status})

    @staticmethod
    def public(job):
        return {'job_id': job['id'], 'workflow': job['workflow'], 'status': job['status'],
                'seed': job['seed'], 'assets': job['assets'], 'status_url': '/comfy/jobs/' + job['id']}

    def tick(self):
        with self.lock:
            for job in self.store.jobs(active=True):
                if job['status'] not in TERMINAL:
                    current = self.refresh(job)
                    if current['status'] not in TERMINAL and self.memory() < 8 * GIB:
                        self.cancel(current)

    def watch(self, stop):
        while not stop.wait(2):
            try:
                self.tick()
            except (httpx.HTTPError, ValueError, KeyError, TypeError, sqlite3.Error):
                logging.exception('Comfy watchdog could not refresh owned jobs')
