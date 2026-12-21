"""Default launch must expose the UI during slow backend startup."""
import pytest

from loopy.operator import cli


@pytest.mark.asyncio
@pytest.mark.parametrize('response', [
    {'ok': True, 'result': {'status': 'pending'}},
    {'ok': False, 'error': 'operation_in_progress'},
])
async def test_default_opens_ui_without_waiting_for_startup(monkeypatch, response):
    calls = []
    async def ensure(paths):
        pass
    async def request(paths, payload):
        calls.append(payload)
        return response
    monkeypatch.setattr(cli, 'ensure_manager', ensure)
    monkeypatch.setattr(cli, 'manager_request', request)
    monkeypatch.setattr(cli, 'launch_pi', lambda paths: calls.append('opened'))
    await cli.execute(cli.parser().parse_args([]), object())
    assert calls[-1] == 'opened'
    assert len(calls) == 2
    assert calls[0]['command'] == 'start'
