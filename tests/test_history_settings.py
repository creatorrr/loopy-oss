"""Managed history choices round-trip without opening providers or devices."""
import json

import pytest

import loopy.runtime.app as loopy_app
import loopy.runtime.config as config


@pytest.mark.parametrize('mode', ['native', 'shadow', 'reconstruct'])
def test_history_mode_round_trips_managed_settings_and_launch(mode, tmp_path):
    settings = config.validate({'live_history_mode': mode})
    assert config.defaults()['live_history_mode'] == 'reconstruct'
    args = config.app_arguments(settings, tmp_path/'control', tmp_path/'coord', tmp_path)
    parsed = loopy_app.parser().parse_args(args)
    assert parsed.live_history_mode == mode
    assert config.imported_settings(args)['live_history_mode'] == mode
    definition = next(r for r in config.catalog() if r['key'] == 'live_history_mode')
    assert definition['effect'] == 'restart'
    assert definition['choices'] == ['native', 'shadow', 'reconstruct']
    with pytest.raises(ValueError, match='live_history_mode'):
        config.validate({'live_history_mode': 'automatic'})


def test_history_preview_is_offline_and_reports_selected_mode(monkeypatch, capsys):
    monkeypatch.setattr(loopy_app, 'run_connected', lambda *a: pytest.fail('Preview opened runtime'))
    assert loopy_app.main(['--live-history-mode', 'reconstruct']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['live_history_mode'] == 'reconstruct'
    assert result['cloud_open'] is result['robot_connected'] is False


def test_unavailable_history_storage_keeps_requested_mode_and_native_fallback(monkeypatch):
    monkeypatch.setattr(config, 'credentials', lambda: {
        'GEMINI_API_KEY': True, 'GOOGLE_API_KEY': False, 'OPENAI_API_KEY': True,
    })
    settings = config.defaults() | {'coordination': 'off', 'live_history_mode': 'reconstruct'}
    blocked = config.readiness(settings)
    assert blocked['live_history_mode']['reason'] == 'coordinator_unavailable'
    assert config.effective(settings, blocked)['live_history_mode'] == 'native'
    rows = config.feature_rows(settings, settings, {'state': 'engaged'}, blocked)
    history = next(r for r in rows if r['key'] == 'live_history_mode')
    assert history['state'] == 'Blocked'
    assert history['reason'] == 'coordinator_unavailable'


def test_history_readiness_is_distinct_from_configured_mode():
    settings = config.defaults() | {'live_history_mode': 'shadow'}
    def row(runtime):
        return next(r for r in config.feature_rows(settings, settings, runtime)
                    if r['key'] == 'live_history_mode')
    assert row({'state': 'asleep'})['reason'] == 'prepares_when_awake'
    pending = row({'state': 'engaged', 'live_history': {'ready': False, 'reason': 'source_gap'}})
    assert (pending['state'], pending['reason']) == ('Blocked', 'source_gap')
    prepared = row({'state': 'engaged', 'live_history': {'ready': True}})
    assert (prepared['state'], prepared['reason']) == ('Active', 'shadow_preparation')


@pytest.mark.parametrize('mode,coordination', [('native', 'chord'), ('shadow', 'off')])
def test_disabled_history_selection_never_reads_credentials(mode, coordination):
    args = loopy_app.parser().parse_args(['--live-history-mode', mode, '--coordination', coordination])
    assert loopy_app.history_selector(args, lambda name: pytest.fail('Credential lookup while disabled')) is None


def test_history_selector_uses_existing_credential_loader_without_requests(monkeypatch):
    import sys
    from types import SimpleNamespace

    import loopy.providers.decisions as loopy_decisions

    calls = []
    def client(key, **kwargs):
        calls.append(('client', key, kwargs))
        return object()
    def selector(client):
        calls.append(('selector', client))
        return client
    monkeypatch.setattr(loopy_decisions, 'DecisionsClient', client)
    monkeypatch.setitem(sys.modules, 'loopy.providers.history_selection', SimpleNamespace(HistorySelector=selector))
    args = loopy_app.parser().parse_args(['--live-history-mode', 'shadow', '--coordination', 'chord'])
    assert loopy_app.history_selector(args, lambda name: None) is None
    assert calls == []
    built = loopy_app.history_selector(args, lambda name: 'unused-fake-key' if name == 'OPENAI_API_KEY' else None)
    assert calls[0] == ('client', 'unused-fake-key', {'timeout': 8., 'model': 'gpt-6-luna'})
    assert calls[1] == ('selector', built)


def test_default_preview_and_legacy_saved_settings_select_usable_history(capsys):
    assert loopy_app.main([]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview['coordination'], preview['live_history_mode']) == ('chord', 'reconstruct')
    assert loopy_app.main(['--coordination', 'off']) == 0
    assert json.loads(capsys.readouterr().out)['live_history_mode'] == 'native'
    assert config.validate({'coordination': 'chord'})['live_history_mode'] == 'reconstruct'
    settings = config.defaults() | dict(coordination='off', interaction=False, cognition=False,
                                        memory=False, autonomy=False)
    del settings['live_history_mode']
    assert config.validate(settings)['live_history_mode'] == 'native'
