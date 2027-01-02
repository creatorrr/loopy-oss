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


@pytest.mark.parametrize('words, bare, waits', [(['end'], None, True), (['end', '--bare'], True, False)])
async def test_end_says_that_it_waits_for_her_hat_and_passes_on_that_her_head_is_bare(monkeypatch, capsys, words, bare, waits):
    sent = []

    async def ensure(paths):
        pass

    async def status(config):
        return dict(hat=dict(last_word='on', said_to_be_bare=False))

    async def request(paths, payload):
        sent.append(payload)
        return {'ok': False, 'error': 'no more of it here'}
    monkeypatch.setattr(cli, 'ensure_manager', ensure)
    monkeypatch.setattr(cli, 'load_config', lambda paths: {})
    monkeypatch.setattr(cli, 'runtime_status', status)
    monkeypatch.setattr(cli, 'manager_request', request)
    await cli.execute(cli.parser().parse_args(words), object())
    assert sent[0]['command'] == 'end' and sent[0].get('bare') is bare
    assert ('waits for somebody to take it off' in capsys.readouterr().err) is waits


def test_no_command_waits_for_the_library_that_opens_pictures():
    import subprocess
    import sys
    code = "import sys; from loopy.operator import cli; cli.parser().parse_args(['end']); print(*(m for m in ('cv2', 'loopy.book.album', 'loopy.perception.fusion') if m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == ""
    args = cli.parser().parse_args(["album", "--add", "hat.jpg", "--when", "2026-05-04 16:30", "--words", "hat"])
    assert (args.add.name, args.when.hour, args.words) == ("hat.jpg", 16, ["hat"])
