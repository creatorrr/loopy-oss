"""Typed OpenAI Decisions adapter; no retries or authority to move the robot."""
from __future__ import annotations

import json
import math

import httpx


def concentration(probabilities):
    return 1 + sum(p * math.log(p) for p in probabilities if p > 0) / math.log(len(probabilities))


def normalize(body, questions, *, provider='openai_decisions'):
    """Preserve distributions; do not treat provider confidence as local entropy."""
    answers = body.get('answers')
    if not isinstance(answers, list) or len(answers) != len(questions):
        return None
    result = {}
    for answer in answers:
        if not isinstance(answer, dict):
            return None
        name = answer.get('name')
        if not isinstance(name, str) or name not in questions or name in result:
            return None
        spec = questions[name]
        if spec['type'] == 'noul' and answer.get('type') == 'predicate':
            p = answer.get('probability')
            if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
                return None
            result[name] = {'noul': p, '_read': {'confidence': concentration([p, 1-p])}}
        elif spec['type'] == 'choice' and answer.get('type') == 'choice':
            values = answer.get('probabilities')
            if not isinstance(values, list):
                return None
            probabilities = {}
            for item in values:
                if not isinstance(item, dict):
                    return None
                value, p = item.get('value'), item.get('probability')
                if (not isinstance(value, str) or value in probabilities or value not in spec['criteria']
                        or type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1):
                    return None
                probabilities[value] = p
            if set(probabilities) != set(spec['criteria']) or abs(sum(probabilities.values())-1) > .02:
                return None
            choice = answer.get('choice')
            if not isinstance(choice, str) or choice not in probabilities or probabilities[choice] < max(probabilities.values()):
                return None
            total = sum(probabilities.values())
            probabilities = {k: p/total for k, p in probabilities.items()}
            result[name] = {'choice': choice, 'probabilities': probabilities,
                            '_read': {'confidence': concentration(list(probabilities.values())),
                                      'provider_confidence': answer.get('confidence')}}
        else:
            # Refusals and unexpected types abstain; no fallback guess.
            return None
    return {'answers': result, 'usage': body.get('usage', {}), 'provider': provider}


class DecisionsClient:
    def __init__(self, key, *, timeout=15, transport=None,
                 base_url='https://api.openai.com/v1', model='gpt-6-luna',
                 provider='openai_decisions'):
        self.model, self.provider = model, provider
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout,
            headers={'Authorization': 'Bearer '+key}, transport=transport)

    async def ask(self, state, questions, *, context='', images=None):
        specs = []
        for name, spec in questions.items():
            if spec['type'] not in ('noul', 'choice'):
                raise ValueError('Trial adapter supports predicates and choices')
            value = {'name': name, 'instructions': spec['instructions'],
                     'type': 'predicate' if spec['type'] == 'noul' else 'choice'}
            if value['type'] == 'choice':
                choices = spec['criteria']
                value['choices'] = [{'value': name, 'description': description}
                                    for name, description in choices.items()] if isinstance(choices, dict) else [
                                        {'value': name} for name in choices]
            specs.append(value)
        text = context + '\n' + json.dumps(state, ensure_ascii=False)
        content = [{'type': 'input_text', 'text': text}]
        for image in images or []:
            content.extend([{'type': 'input_text', 'text': 'Image ID: '+image['id']},
                            {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,'+image['data']}])
        response = await self.http.post('/decisions', json={'model': self.model,
            'input': [{'role': 'user', 'content': content}], 'questions': specs})
        response.raise_for_status()
        return normalize(response.json(), questions, provider=self.provider)

    async def interpret(self, evidence):
        import time

        from loopy.behavior.behavior import (
            CONTEXT,
            QUESTIONS,
            celeris_read_prompt,
            parse_interpretation,
            read_state,
        )

        images = None
        if evidence.image is not None:
            import base64
            images = [{'id': 'scene', 'data': base64.b64encode(evidence.image).decode()}]
        contextual = self.provider == 'celeris_decisions'
        context, questions = celeris_read_prompt(evidence.role) if contextual else (CONTEXT, QUESTIONS)
        result = await self.ask(read_state(evidence, conversational=contextual),
                                questions, context=context, images=images)
        return parse_interpretation(evidence, result, completed_at=time.monotonic())

    async def close(self):
        await self.http.aclose()


class CelerisDecisionsClient(DecisionsClient):
    """Keep reference/query names explicit on Celeris's image API.

    Its OpenAI-compatible endpoint flattens text and calls images image_1,
    image_2, etc.; interleaved 'Image ID' text does not attach a name. The
    System One endpoint preserves names through x_celeris.images.
    """

    behavior_schema = 'celeris-conversation-v6'
    stream_deltas = True

    def __init__(self, key, *, timeout=15, transport=None):
        super().__init__(key, timeout=timeout, transport=transport,
                         base_url='https://inference.celeris.ai/celeris-1-decision/v1',
                         model='celeris-1-decision', provider='celeris_decisions')
        from loopy.behavior.behavior_calibration import schema_sha256
        self.behavior_contract_sha256 = schema_sha256(provider='celeris_decisions')

    async def ask(self, state, questions, *, context='', images=None):
        if not images:
            return await super().ask(state, questions, context=context)
        if len(images) > 8 or len({im['id'] for im in images}) != len(images):
            raise ValueError('Celeris images require at most eight unique names')
        specs = {}
        for name, spec in questions.items():
            if spec['type'] not in ('noul', 'choice'):
                raise ValueError('Celeris adapter supports predicates and choices')
            specs[name] = dict(spec)
            if spec['type'] == 'choice' and not isinstance(spec['criteria'], dict):
                specs[name]['criteria'] = {value: None for value in spec['criteria']}
        response = await self.http.post('/systemone', json={
            'model': self.model, 'state': {'context': context, 'data': state}, 'questions': specs,
            'x_celeris': {'images': {im['id']: 'data:image/jpeg;base64,'+im['data'] for im in images},
                          'max_soft_tokens': 560}})
        response.raise_for_status()
        body = response.json()
        answers = body.get('answers') if isinstance(body, dict) else None
        if not isinstance(answers, dict):
            return None
        converted = []
        for name, answer in answers.items():
            if not isinstance(answer, dict):
                return None
            if answer.get('type') == 'noul':
                converted.append({'name': name, 'type': 'predicate', 'probability': answer.get('noul')})
            elif answer.get('type') == 'choice' and isinstance(answer.get('probabilities'), dict):
                converted.append({'name': name, 'type': 'choice', 'choice': answer.get('choice'),
                                  'confidence': answer.get('confidence'),
                                  'probabilities': [{'value': value, 'probability': p}
                                                    for value, p in answer['probabilities'].items()]})
            else:
                return None
        return normalize({'answers': converted, 'usage': body.get('usage', {})}, questions,
                         provider=self.provider)
