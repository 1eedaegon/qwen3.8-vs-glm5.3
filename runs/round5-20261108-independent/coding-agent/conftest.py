"""Fail closed if a CPU test accidentally attempts a real process or HTTP call."""
import asyncio
import subprocess

import httpx
import pytest


@pytest.fixture(autouse=True)
def no_real_process_or_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("real process/network access is forbidden in coding-agent unit tests")
    async def blocked_async(*args, **kwargs):
        blocked()
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", blocked_async)
    monkeypatch.setattr(asyncio, "create_subprocess_shell", blocked_async)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked_async)
