"""Default launch must expose the UI during slow backend startup."""
import pytest

from loopy.operator import cli


@pytest.mark.parametrize('words, result, told', [
    (['logs'], {'text': 'one\ntwo'}, 'one\ntwo\n'),
    (['doctor'], {'ready': False, 'checks': [{'name': 'a_key', 'ok': False, 'hint': 'Set it'}]}, 'NO  a key: Set it\nNot ready. 1 thing to mend, marked NO.\n'),
    (['apply', '--revision', '4', '--set', 'body_motion=stream'], {'status': 'pending'}, 'Saved as revision 5.')])
def test_what_somebody_at_the_terminal_reads_is_no_json(monkeypatch, capsys, words, result, told):
    async def execute(args, paths):
        return {'ok': True, 'result': result, 'id': 'x'}

    monkeypatch.setattr(cli, 'execute', execute)
    monkeypatch.setattr(cli, 'Paths', object)
    monkeypatch.setattr('sys.argv', ['loopy', *words])
    assert cli.main() == 0 and capsys.readouterr().out.startswith(told)
    monkeypatch.setattr('sys.argv', ['loopy', '--json', *words])
    assert cli.main() == 0 and capsys.readouterr().out.startswith('{')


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
