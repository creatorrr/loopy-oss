"""Experimental provider normalization uses mocked HTTP; no API credentials."""
import json
from pathlib import Path

import httpx
import pytest

import loopy.providers.decisions as decisions
import loopy.runtime.app as loopy_app
from loopy.behavior.behavior import ReadsClient
from loopy.behavior.behavior_calibration import Calibration

QUESTIONS = {'identity': {'type': 'choice', 'instructions': 'Match the face',
                          'criteria': ['a', 'unknown', 'unclear']}}


def body():
    return {'answers': [{'name': 'identity', 'type': 'choice', 'choice': 'a', 'confidence': .99,
                         'probabilities': [{'value': 'a', 'probability': .8},
                                           {'value': 'unknown', 'probability': .1},
                                           {'value': 'unclear', 'probability': .1}]}]}


def test_comparison_uses_entropy_not_provider_confidence():
    r = decisions.normalize(body(), QUESTIONS)['answers']['identity']
    assert 0 < r['_read']['confidence'] < .5
    assert r['_read']['provider_confidence'] == .99
    assert r['choice'] == 'a'


@pytest.mark.parametrize('answers', [[], ['bad'], [{'name': 'identity', 'type': 'refusal'}],
                                  [{'name': 'unexpected', 'type': 'choice'}]])
def test_incomplete_refused_or_unexpected_answers_abstain(answers):
    assert decisions.normalize({'answers': answers}, QUESTIONS) is None


async def test_images_keep_order_and_ids_and_use_exact_endpoint():
    def respond(request):
        assert request.url.path == '/v1/decisions'
        data = json.loads(request.content)
        assert data['model'] == 'gpt-6-luna'
        assert data['questions'][0]['choices'][0] == {'value': 'a'}
        assert [p['text'] for p in data['input'][0]['content'] if p['type']=='input_text'][1:] == ['Image ID: reference', 'Image ID: QUERY']
        return httpx.Response(200, json=body())
    client = decisions.DecisionsClient('test', transport=httpx.MockTransport(respond))
    try:
        result = await client.ask({}, QUESTIONS, images=[{'id':'reference','data':'YQ=='}, {'id':'QUERY','data':'Yg=='}])
        assert result['answers']['identity']['choice'] == 'a'
    finally:
        await client.close()


async def test_provider_selection_is_independent_and_local_never_reads_cloud_key():
    args = loopy_app.parser().parse_args(['--identity-provider', 'celeris'])
    def credential(name):
        assert name == 'CELERIS_API_KEY'
        return 'test'
    behavior = loopy_app.decision_client(args, 'behavior', lambda name: pytest.fail('Unexpected cloud credential access'))
    identity = loopy_app.decision_client(args, 'identity', credential)
    try:
        assert isinstance(behavior, ReadsClient) and behavior.lane == 'behavior'
        assert isinstance(identity, decisions.DecisionsClient)
    finally:
        await behavior.close()
        await identity.close()


def test_openai_behavior_remains_a_shadow_trial():
    args = loopy_app.parser().parse_args(['--behavior', 'on', '--behavior-provider', 'openai'])
    with pytest.raises(ValueError, match='Shadow'):
        loopy_app.validate_args(args)


def test_no_picture_goes_to_openai_beside_the_words():
    args = loopy_app.parser().parse_args(['--behavior', 'shadow', '--behavior-provider', 'openai', '--behavior-vision'])
    with pytest.raises(ValueError, match='words alone'):
        loopy_app.validate_args(args)


async def test_celeris_uses_exact_endpoint_model_and_provider():
    def respond(request):
        assert str(request.url) == 'https://inference.celeris.ai/celeris-1-decision/v1/decisions'
        assert request.headers['Authorization'] == 'Bearer test'
        data = json.loads(request.content)
        assert data['model'] == 'celeris-1-decision'
        return httpx.Response(200, json=body())
    args = loopy_app.parser().parse_args(['--behavior-provider', 'celeris'])
    def credential(name):
        assert name == 'CELERIS_API_KEY'
        return 'test'
    client = loopy_app.decision_client(args, 'behavior', credential)
    # Inject the mock transport without changing the configured endpoint.
    await client.http.aclose()
    client.http = httpx.AsyncClient(base_url='https://inference.celeris.ai/celeris-1-decision/v1',
                                    headers={'Authorization': 'Bearer test'},
                                    transport=httpx.MockTransport(respond))
    try:
        result = await client.ask({}, QUESTIONS)
        assert result['provider'] == 'celeris_decisions'
        assert result['answers']['identity']['choice'] == 'a'
    finally:
        await client.close()


async def test_celeris_selection_is_independent_and_requires_its_key():
    args = loopy_app.parser().parse_args(['--identity-provider', 'celeris'])
    behavior = loopy_app.decision_client(args, 'behavior', lambda name: pytest.fail('Unexpected cloud credential access'))
    try:
        assert isinstance(behavior, ReadsClient)
        with pytest.raises(RuntimeError, match='CELERIS_API_KEY'):
            loopy_app.decision_client(args, 'identity', lambda name: None)
        identity = loopy_app.decision_client(args, 'identity', lambda name: 'test')
        try:
            assert isinstance(identity, decisions.DecisionsClient)
            assert identity.model == 'celeris-1-decision'
            assert str(identity.http.base_url) == 'https://inference.celeris.ai/celeris-1-decision/v1/'
        finally:
            await identity.close()
    finally:
        await behavior.close()


def test_celeris_is_pickable_in_saved_settings_catalog():
    import loopy.runtime.config as loopy_config
    rows = {row['key']: row for row in loopy_config.catalog()}
    assert 'celeris' in rows['behavior_provider']['choices']
    assert 'celeris' in rows['identity_provider']['choices']
    settings = loopy_config.defaults() | {'behavior': 'shadow', 'behavior_provider': 'celeris',
                                          'identity_provider': 'celeris'}
    assert loopy_config.validate(settings)['behavior_provider'] == 'celeris'


def test_celeris_behavior_remains_a_shadow_trial():
    args = loopy_app.parser().parse_args(['--behavior', 'on', '--behavior-provider', 'celeris'])
    with pytest.raises(ValueError, match='Shadow'):
        loopy_app.validate_args(args)


def test_celeris_calibrated_gate_allows_active_behavior():
    args = loopy_app.parser().parse_args(['--behavior', 'on', '--behavior-provider', 'celeris',
                                          '--behavior-gate', 'celeris'])
    loopy_app.validate_args(args)


@pytest.mark.parametrize('version', ['v1', 'v2'])
def test_historical_celeris_profile_cannot_validate_new_conversational_schema(version):
    with pytest.raises(ValueError, match='contract'):
        Calibration.load(Path(__file__).resolve().parents[1] /
                         f'research/behavior/calibration/celeris-decision-{version}/profile.json')


def test_expressive_profile_uses_looser_floors_and_requires_fresh_validation():
    profile = Calibration.load(Path(__file__).resolve().parents[1] /
                               'research/behavior/calibration/celeris-conversation-v6/profile.json')
    assert profile.backend == 'celeris-1-decision'
    assert profile.gate.addressed_probability == .65 and profile.gate.act_floor == .45
    with pytest.raises(ValueError, match='fresh held-out'):
        profile.validate_fresh_cases([{'id': 'cv5_03'}])
    profile.validate_fresh_cases([{'id': 'new-room-trial'}])


def test_shared_outgoing_prompt_profile_is_stale_after_role_specific_prompt():
    with pytest.raises(ValueError, match='contract'):
        Calibration.load(Path(__file__).resolve().parents[1] /
                         'research/behavior/calibration/celeris-conversation-v5/profile.json')


def test_openai_is_never_asked_whose_face_that_is(capsys):
    """Its terms do not allow that, whoever agrees."""
    from loopy.runtime import config
    with pytest.raises(SystemExit):
        loopy_app.parser().parse_args(['--identity-provider', 'openai'])
    assert config.validate({'identity_provider': 'openai'})['identity_provider'] == 'local'  # as somebody may have saved it


def test_cloud_face_provider_does_not_require_local_image_contention_opt_in(tmp_path):
    args = loopy_app.parser().parse_args(['--behavior', 'shadow', '--identity-provider', 'celeris',
                                       '--identity-gallery', str(tmp_path/'gallery.json')])
    loopy_app.validate_args(args)
    args.identity_provider = 'local'
    with pytest.raises(ValueError, match='contention'):
        loopy_app.validate_args(args)


async def test_celeris_named_images_preserve_reference_and_query_names():
    def respond(request):
        assert request.url.path.endswith('/systemone')
        payload = json.loads(request.content)
        assert payload['state']['data']['query_image'] == 'QUERY'
        assert list(payload['x_celeris']['images']) == ['known_front', 'QUERY']
        assert payload['questions']['identity']['criteria'] == {'a': None, 'unknown': None, 'unclear': None}
        return httpx.Response(200, json={'answers': {'identity': {'type': 'choice', 'choice': 'a',
          'probabilities': {'a': .9, 'unknown': .05, 'unclear': .05}, 'confidence': .85}}})
    client = decisions.CelerisDecisionsClient('test', transport=httpx.MockTransport(respond))
    try:
        reply = await client.ask({'query_image': 'QUERY'}, QUESTIONS,
                                 images=[{'id':'known_front','data':'eA=='},{'id':'QUERY','data':'eQ=='}])
        assert reply['provider'] == 'celeris_decisions'
        assert reply['answers']['identity']['choice'] == 'a'
        assert reply['answers']['identity']['_read']['confidence'] == pytest.approx(decisions.concentration([.9,.05,.05]))
        assert reply['answers']['identity']['_read']['provider_confidence'] == .85
        with pytest.raises(ValueError, match='eight'):
            await client.ask({}, QUESTIONS, images=[{'id':str(i),'data':'eA=='} for i in range(9)])
    finally:
        await client.close()
