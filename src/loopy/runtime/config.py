"""Loopy's saved choices and feature catalog. Importing performs no I/O."""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from pathlib import Path

from loopy.paths import CHECKOUT_ROOT
from loopy.providers import live_voice
from loopy.runtime.app import parser, validate_args

ROOT = CHECKOUT_ROOT
NO_HOST, NO_ROBOT = 'configure-your-reachy.invalid', 'configure-your-reachy'  # until .env names one
SPECIAL = {'run', 'seconds', 'socket', 'coordination_socket', 'coordination_database', 'room_file', 'hats_file', 'memory_folder', 'history_folder', 'places_folder', 'chest_folder',
           'operator_config',
           'coordination_promote', 'wake_model', 'wake_manifest', 'wake_trial',
           'no_motion', 'no_camera', 'no_face_tracking'}
# Settings of removed features; older saved files may still carry them.
RETIRED = {'background'}
LABELS = {'motion': 'Motion commands', 'camera': 'Cloud camera', 'face_tracking': 'Face tracking',
          'hud': 'Perception HUD', 'diarization': 'Speaker tracking', 'wake': 'Hey Loopy', 'interaction': 'Coordinated interaction',
          'cognition': 'Background research', 'memory': 'Memory', 'autonomy': 'Autonomous work',
          'behavior': 'Local behavior', 'er': 'Robotics ER', 'er_track': 'Object tracking',
          'pointer': 'Visual pointing', 'body_assist': 'Body turn assist', 'sounds': 'Nonverbal sounds',
          'recording': 'Session recording', 'laptop_mic': 'Record laptop microphone',
          'reach_model': 'Head clearance model', 'coordination': 'Coordination mode'}
LABELS['her_memory'] = 'What she knows from before'
LABELS['album'] = 'Her photo album'
LABELS['history'] = 'What was said on other days'
LABELS['own_pictures'] = 'Takes pictures when she wants to'
LABELS['draws'] = 'Draws on her chest'
LABELS['places'] = 'What she knows of her home'
LABELS['chest'] = 'The screen on her chest'
LABELS['curious'] = 'Curious'
LABELS['deep_thought'] = 'Goes quiet to think'
LABELS.update({'memstore': 'Personal MemStore', 'media_resolution': 'Live video detail', 'include_thoughts': 'Live thinking summaries',
               'live_model': 'Live voice model', 'thinking_level': 'How much a Gemini voice thinks', 'proactive_video': 'Speaks up about what she sees', 'vad_silence_ms': 'Pause that ends a turn (Gemini)', 'character': 'Character', 'voice': 'Voice', 'mouth': 'Swearing', 'will': 'A will of her own', 'helper': 'Who asks the helper', 'helper_model': 'Model of the helper', 'helper_tier': 'How fast the helper is', 'decide': 'Quick decision about every line', 'decider': 'Who makes the quick decision', 'decider_model': 'Quick decision model', 'feel': 'How she feels', 'inner': 'What she wants', 'web': 'Web, weather and news', 'web_budget_usd': 'Web spending limit a day', 'place': 'Town',
               'live_history_mode': 'Live conversation history',
               'hud_sound_direction': 'HUD sound direction (experimental)',
               'behavior_provider': 'Behavior inference', 'identity_provider': 'Face matching inference',
               'video_format': 'Live image format', 'er_paid_tier': 'Google project has paid billing',
               'coordination_research_pricing': 'Research pricing card',
               'worker_model': 'Research worker model', 'worker_effort': 'Research reasoning effort',
               'worker_speed': 'Research speed',
               'wake_model': 'Wake model file', 'wake_manifest': 'Wake evaluation manifest',
               'reads_url': 'Local behavior service URL', 'reads_model': 'Local behavior model',
               'hardware_id': 'Robot identity', 'host': 'Robot address',
               'no_motion_recovery': 'Disable automatic link recovery',
               'identity_gallery': 'Known faces file', 'identity_trace': 'Face-match log',
               'voice_gallery': 'Known voices file', 'voice_python': 'Voice worker Python',
               'voice_model': 'Voice embedding model',
               'behavior_gate': 'Local interpretation thresholds',
               'behavior_trace': 'Local behavior log', 'behavior_disposition': 'Local mood cues',
               'behavior_autonomy': 'Local attention bids', 'behavior_vision': 'Local scene input',
               'allow_image_contention': 'Allow competing vision tasks',
               'er_only': 'Robotics ER without Gemini Live', 'er_arm': 'Robotics ER speech input', 'er_calibration': 'Robotics ER camera calibration',
               'pointer_mode': 'Visual pointing mode', 'body_motion': 'Body motion engine', 'body_fixes': 'Repairs to the planned body', 'motors_on_wake': 'Motors on at Hey Loopy',
               'motion_bank': 'Motion clips file', 'line_reader': 'Line reader model', 'line_reader_python': 'Line reader Python',
               'quick_words': 'Quick words Python', 'quick_ears': 'Body hears sooner', 'quick_pictures': 'Pictures without waiting', 'glide': 'No creeping', 'body_sounds': 'Noises of her body', 'keeps_looking': 'Keeps looking', 'hats': 'A hat with a sensor', 'held': 'Knows when she is held', 'patience': 'Patience with pauses',
               'look_reader': 'Look reader model', 'look_reader_python': 'Look reader Python'})
DESCRIPTIONS = {
    'voice': 'Marin is the default. Gemini Live 1 always has Kore. Another English voice of GPT-Live by its name, or one that you have designed yourself, by the name of its file in ~/.local/share/loopy/live-voices.',
    'body_sounds': 'She can be heard to sneeze, yawn, snore, hiccup, sigh, whistle and clear her throat. Seldom by herself, and whenever somebody asks for it. The sounds are not supplied, and she moves in silence without them.',
    'held': 'From your words and the motion sensor in her head she knows that she is in your hands, until she can feel that she stands. On keeps her body still meanwhile. Log only writes it down. Auto is on with the streaming body and a camera.',
    'patience': 'When you pause to look for words the beginning of her reply waits, and is dropped unheard if you go on. Some waits only while you speak and just after. On also listens for a sentence that is still open, up to 2.5 s. It needs the quick words, whose model is not supplied, and does nothing without them.',
    'keeps_looking': 'What somebody asks her to look at, a thing or a view, she goes on looking at until they release her, speak of something else or have said nothing for about a minute. A thing needs Robotics ER and its object tracking, and when it is lost Robotics ER gets a picture now and then to look for it. Without them only a view or a direction counts, and no picture is sent for it. Auto is on with the streaming body.',
    'glide': 'The head trembles while it creeps. Ways rests slow ways out and goes them in one go. All does that with her breath too. One never takes a long one in two goes, and Fall goes down with a slow start and a quick end besides. What is quick stays as it is.',
    'mouth': 'Clean is the default. Cheeky lets the new character swear now and then, in fun. She is told not to before children and guests, or with anybody who is sad, hurt or angry. That is no filter: nothing takes the words out.',
    'live_history_mode': 'Native keeps provider compression. Shadow prepares and measures local conversation history without switching sessions. Reconstruct uses that history for fresh-session handoffs. Shadow and Reconstruct require the coordinator. Apply through the managed restart; sleep ends the conversation.',
    'worker_model': 'OpenAI model used for background research and memory consolidation. Requires a matching verified pricing card; separate from the live voice model and local behavior.',
    'worker_effort': 'How much reasoning the research worker uses: low is quicker; higher levels spend more time and tokens on analysis. Applies to search, synthesis and memory consolidation.',
    'worker_speed': 'Use the selected model’s rate card. Ultrafast on GPT-6.2 Astra costs 3× the standard token rate through February 28, 2027 Pacific. The autonomous spending limit stays in place.',
    'behavior_provider': 'Local uses Qwen on this laptop. OpenAI uses the Decisions API with GPT-6 Luna; Celeris reads each incoming/outgoing transcript delta with recent context and can react during speech. OpenAI runs in Shadow only; Celeris can run actively with the celeris behavior gate.',
    'identity_provider': 'Local shares Qwen with behavior. With the streaming body it is this computer’s own gallery of faces if there is one, and no picture leaves the computer. Celeris sends enrolled reference images and a current face crop to its Decisions API, freeing local inference capacity.',
    'include_thoughts': 'Ask Gemini for thinking summaries and show any returned summaries in Pi. Availability depends on the model; not every turn includes one.',
    'camera': 'Let the live conversation model see camera frames while Loopy is awake. Local face tracking has its own switch.',
    'laptop_mic': 'Save a separate Mac room recording to check audible replies. Loopy still listens through Reachy. The Mac test partner has its own recording.',
    'body_assist': 'Bring the torso under a sustained gaze. In Play this happens between gestures and yields to holds.',
    'body_mirror_policy': 'Optional local NPZ file for deciding when to answer a tilt or lean. Leave blank for the standard reflex.',
    'speech_director': 'Optional local NPZ file for choosing how to act out speech with Gemma. Leave blank for the installed speech controller.',
    'body_mirror_tilt': 'After a brief upright pause, answer a sustained head tilt once. Mirror copies the angle, opposite reverses it. Requested gestures take priority.',
    'interaction': 'Coordinate conversation actions through Chord: track turns and route requests through the robot host. The host still controls all motion.',
    'memory': 'Save completed user transcripts and sourced notes in a local database across sessions. Review, correct or forget them in Memory; consolidation needs Autonomous work.',
    'memstore': 'Use MemStore MCP for requested notes, recall, briefings and personal rollups. Ordinary memories stay in the local notebook.',
    'her_memory': 'What Loopy knows from before today, about the people she lives with and herself. It is off until you choose it, and everybody at home should be asked. Read: it comes to her mind when she sees somebody or is asked, and with a will of her own also when she wonders herself. Then the question goes to her own store at mem.store, if LOOPY_MEMSTORE_TOKEN is set. On also keeps the talk on this computer until she sleeps. A large OpenAI model then makes a few notes of it, which costs money, and they go to that store. Begin a book with python -m loopy.book seed. It takes the place of the notebook in the conversation.',
    'history': 'Asked for what somebody said, or about a certain day, Loopy finds the exact words of earlier talks and tells them to those who were there. It is off until you choose it, and everybody at home should be asked. Every recording of tools/robot/launch.sh is searchable then. Words, vectors and small pictures stay on this computer, and the few lines that she finds go to the voice of OpenAI, which says them. Run loopy history setup and loopy history build once. Loopy history search looks in them for you, and close and forget take something out. Needs what she knows from before.',
    'album': 'Loopy takes a picture when somebody asks for one, or says yes when she asks, once in a visit at most. It is off until you choose it, and everybody at home should be asked. The pictures lie on this computer, and loopy album shows them and takes them out. The voice of OpenAI sees each of them, as it sees her camera. While she sleeps they go to her own store too, if LOOPY_MEMSTORE_TOKEN is set, but for what was told in confidence. Needs what she knows from before.',
    'own_pictures': 'Loopy also takes a picture when she wants one herself, four in a session at most and none of a sad or private moment, as far as she can tell. She asks nobody. She says so just before, and any no ends it. Everybody at home should be asked. The pictures go where all of her album goes. Needs the album.',
    'curious': 'Loopy reads short true pieces while she daydreams, wonders about things and has them found out. On lets her ask you something, or tell of what she has read, once or twice in a session. The last lines of a talk go to OpenAI for it, without the names that she knows and without what was told in confidence. Her own store gets her questions, if she has one. With Gemini as quick decision Google sees the last eight lines before she asks. At most 12 cents a day, and about three more at night. Needs what she knows from before, and the web.',
    'chest': 'A small screen on her chest shows what somebody dictates for it until they take it down, a word that she has to guess, or that she is not in while she sleeps. She may write words of her own there, too, under a heading that says so. Everybody in the room can read it, and the voice of OpenAI is told what stands there. It needs a screen and a program for that, which are not supplied. loopy chest tells the app where the screen is.',
    'draws': 'Loopy draws small pictures on the screen on her chest, when somebody asks for one or because she likes to. For that OpenAI gets a sentence without the names that she knows, and a picture of her camera if she draws who or what is before her. About 7 cents each, and two dollars a day at most. Needs the screen.',
    'deep_thought': 'What deserves more than a quick line she goes quiet over for some seconds, while a stronger model thinks it through for her. OpenAI gets the last seven minutes of the talk for that, up to three lines of what she knows from before, and a picture if it is about what she sees. The names that she knows stay here. About three cents each time, and ten dollars at most until the app starts again.',
    'places': 'Where things are in the room and were on other days, and which of her places Loopy stands at. It is off until you choose it, and everybody at home should be asked. On keeps a few pictures of each visit on this computer, with everybody painted over as far as two small networks find them. Read uses those, has the ones of this visit in memory only, and writes nothing. When somebody asks her about it, and never for a wish of her own, the pictures of two or three visits go to OpenAI with the question. Forget the room deletes them. Needs python -m loopy.perception.home fetch and python -m loopy.perception.faces fetch.',
    'cognition': 'Enable a separate research worker to search the web and summarize findings. Jobs can continue while Loopy sleeps; this does not enable self-directed jobs.',
    'autonomy': 'Let Loopy start research and consolidate saved notes during quiet time or sleep, within her daily budget. Does not grant autonomous movement.',
    'hardware_id': 'The expected physical robot ID. Connection checks reject a different robot; this is not a person or face identity.',
    'identity_gallery': 'Optional file of enrolled people for experimental face matching. Matches are observations only; leave empty to use anonymous face IDs.',
    'voice_gallery': 'Optional enrolled voice profiles stored outside Git. Requires Speaker tracking; uncertain and overlapping speech stays anonymous. This does not identify a visible face or authorize access.',
    'identity_trace': 'Optional diagnostic log of face-match decisions. Does not enroll anyone or enable face recognition by itself.',
    'behavior': 'Earlier controller for listening gestures, gaze, reactions and optional sounds. Shadow logs decisions. Play uses Gemma and keeps this off.',
    'behavior_gate': 'Speech interpretation thresholds: legacy uses the original gates; distill uses the local Distill calibration; celeris is an expressive live trial with act concentration >=0.45 and incoming addressed probability >=0.65. Outgoing text uses its known provider origin. Meaningful partial phrases can react; holding text is excluded.',
    'behavior_trace': 'Optional diagnostic file for local interpretations and gesture decisions. Does not turn local behavior on.',
    'behavior_disposition': 'Track temporary curiosity, warmth and playfulness from conversation for local behavior. Resets between awake sessions; requires Local behavior.',
    'behavior_autonomy': 'Allow one quiet antenna attention bid after friendly engagement and a long pause. Requires Local behavior; separate from autonomous research.',
    'behavior_vision': 'Include a current camera image in local interpretation requests. Experimental; sharing the model with other vision tasks can increase latency.',
    'reads_url': 'Address of the local decision service used by Local behavior and experimental face matching. Runs on the laptop, not the robot.',
    'reads_model': '35B Q6_K (distill) is Qwen3.8-35B-A3B-Q6_K.gguf, the selected model. 27B Q6_K (q6) is a separate dense fallback, not a quantization switch. Does not change Gemini or the research worker.',
    'allow_image_contention': 'Allow experimental local vision features to share the decision service. This can increase latency; it does not enable a camera or upload images by itself.',
    'er_arm': 'Auto sends Gemini Live transcripts during conversation and microphone speech in ER-only mode. Select transcript in ER-only mode for typed prompts only.',
    'er_paid_tier': 'Confirm that the Google project of your key already has paid billing. Robotics ER, the quick decision by Gemini and Gemini Live 1 beside a robot need that, because on a free tier Google may use what it is sent. This switch does not enable billing or change your Google account.',
    'live_model': 'Whose voice she has. GPT-Live 1.2 is the default of Play. Gemini Live 1 is a second one with Google’s ready-made voice Kore. Google then gets the microphone, a picture of her camera about once a second, the names that she knows and the lines that are read to her from her book, wherever it says here that the voice of OpenAI does, and with Memory on also what people said on other days. She only reads her book then. OpenAI still gets what the other features send there. It needs GEMINI_API_KEY, confirmed paid billing (er_paid_tier), thinking_level MINIMAL to be at her best, and memstore off.',
    'thinking_level': 'Reasoning level of a Gemini voice. Minimal is for Gemini Live 1 only, and the one to choose there: only with it she moves without a word about it and waits for her book before she answers.',
    'proactive_video': 'Gemini Live 1 may speak up by herself about what she sees. With off Google gets the pictures all the same, and she only speaks of them when she is asked.',
    'decide': 'A quick decision about each line that somebody says near Loopy. It is off until you choose it. Shadow writes down what it would do and changes nothing. On gives it a word in whom a line is for, beside the rules, and she begins a look sooner where somebody plainly asks her for one. By Gemini it also tells from any words that somebody lifts her, shows her something or has had enough of a game on her chest. It needs the streaming body, GPT-Live or Gemini Live 1 and a camera. Who makes it is a setting of its own (decider), and by default that is Google. Auto, which older profiles have, is the same as off.',
    'decider': 'Gemini Decision 2 gets the last lines of the talk over the net, with how many people are in view, where the voice comes from and whether whoever speaks looks at her. The names of people she knows become letters, also of those who are not there. Every other name goes along. It needs GEMINI_API_KEY and confirmed paid billing (er_paid_tier). Own is a small model on this computer, and nothing leaves it for that. Such a model is not supplied. Without one the rules judge alone.',
    'feel': 'With every line of the quick decision, which it needs: what the line does to her. Google also gets that somebody came in, that everybody has gone, that a song began or ended, and that it was quiet for a minute. Shadow writes her mood into her log and the clear ones into the moments of her life, if she keeps any. On also corrects the sulking and the sorrow of the body, and she can say how she feels.',
    'inner': 'In a pause, what she would like and does not say. The last minute of the talk goes to OpenAI for it, with the names of who said what and who is there, about a cent each time. Write only notes the wish for a minute, and she can tell it when she is asked. Look lets her look there too, at most once in two minutes. It needs the quick decision.',
    'will': 'On makes the helper behind the voice Loopy’s own. She hands it what she wants herself as well, now and then and never during a hold or while people talk with each other, and what people want they ask of her. A stop, safety, a plain question, a child and sleep never wait for that. Each wish of her own is one more paid request to OpenAI. Needs the new character and the streaming body.',
    'helper_model': 'The model at OpenAI that carries out what the voice passes on. Sol costs a quarter of Astra.',
    'helper_tier': 'How fast that model is asked to be. Default costs a third of ultrafast, and in 2,000 made-up requests its call came a quarter of a second later. From 1 March 2027 ultrafast costs twice as much.',
    'helper': 'Hosted lets GPT-Live ask the model that carries out what she passes on. Own lets Loopy ask it herself, for a small part of the money. OpenAI then gets the last lines of the talk for it, one picture and always the name of whoever is speaking, if she knows it. On trial.',
    'er_calibration': 'Convert image positions into gaze directions using camera calibration: sdk uses supplied values; measured uses local measurements; measured-pitch changes only vertical aim.',
    'pointer': 'Ask Perceptron to locate an object named by Robotics ER in the camera image. ER and local object tracking work with this off.',
    'pointer_mode': 'Choose whether visual pointing only compares and logs results (shadow), or can refine approved gaze targets (on). Requires Visual pointing and Robotics ER.',
}
PRIMARY = {'hud', 'diarization', 'wake', 'motion', 'camera', 'face_tracking', 'body_assist', 'interaction',
           'cognition', 'memory', 'autonomy', 'behavior', 'er', 'er_track', 'pointer',
           'sounds', 'recording', 'recorded_moves', 'laptop_mic'}
DEPENDENCIES = {'autonomy': ['cognition', 'memory'], 'memstore': ['memory'], 'er_track': ['er', 'face_tracking'],
                'pointer': ['er'], 'body_assist': ['motion'], 'laptop_mic': ['recording']}
LIVE_CONTROLS = [{'key': k, 'effect': 'live'} for k in
                 ('wake', 'sleep', 'interrupt', 'autonomy_pause', 'autonomy_resume',
                  'release_antennas', 'enable_motors', 'release_all', 'recover_motors')]


def catalog() -> list[dict]:
    result = []
    for action in parser()._actions:
        key = action.dest
        if key in SPECIAL or key == 'help':
            continue
        default = str(action.default) if isinstance(action.default, Path) else action.default
        choices = list(action.choices) if action.choices else None
        if choices is not None and default is None:
            choices.insert(0, None)
        result.append({'key': key, 'label': LABELS.get(key, key.replace('_', ' ').capitalize()),
                       'default': default, 'choices': choices,
                       'kind': 'boolean' if isinstance(default, bool) else
                               'number' if action.type in (int, float) else 'text',
                       'effect': 'restart', 'advanced': key not in PRIMARY,
                       'description': DESCRIPTIONS.get(key, action.help or ''), 'dependencies': DEPENDENCIES.get(key, [])})
    for key, default, choices in [('motion', True, None), ('camera', True, None),
                                  ('face_tracking', True, None), ('wake', 'off', ['off', 'configured', 'trial']),
                                  ('wake_model', None, None), ('wake_manifest', None, None),
                                  ('interaction', True, None), ('cognition', True, None),
                                  ('memory', True, None), ('autonomy', False, None),
                                  ('recording', True, None), ('laptop_mic', True, None),
                                  ('reads_model', 'distill', ['distill', 'q6'])]:
        result.append({'key': key, 'label': LABELS.get(key, key.replace('_', ' ').capitalize()),
                       'default': default, 'choices': choices,
                       'kind': 'boolean' if isinstance(default, bool) else 'text',
                       'effect': 'restart', 'advanced': key not in PRIMARY,
                       'description': DESCRIPTIONS.get(key, ''), 'dependencies': DEPENDENCIES.get(key, [])})
    order = ['wake', 'motion', 'camera', 'face_tracking', 'body_assist', 'interaction',
             'cognition', 'memory', 'autonomy', 'behavior', 'er', 'er_track', 'pointer',
             'sounds', 'recording', 'laptop_mic', 'recorded_moves']
    return sorted(result, key=lambda row: order.index(row['key']) if row['key'] in order else len(order))


def defaults() -> dict:
    settings = {row['key']: row['default'] for row in catalog()}
    settings.update(coordination='chord', behavior='off', host='configure-your-reachy.invalid',
                    coordination_research_pricing=str(ROOT / 'coordinator/config/research-pricing-gpt-6.2-astra-2026-12-21.json'))
    model = ROOT / 'wake/local/hey-loopy-first-candidate-20260921/hey_loopy.onnx'
    manifest = ROOT / 'wake/local/hey-loopy-accepted-20261011/hey_loopy.manifest.json'
    if model.is_file() and manifest.is_file():
        settings.update(wake='configured', wake_model=str(model), wake_manifest=str(manifest))
    return settings


def named_robot() -> dict:
    """The robot that .env or the environment names now, as far as they do."""
    from dotenv import dotenv_values
    env = {**dotenv_values(ROOT / '.env'), **os.environ}
    return {key: env[name] for key, name in (('host', 'LOOPY_HOST'), ('hardware_id', 'LOOPY_HARDWARE_ID')) if env.get(name)}


def play_defaults() -> dict:
    """First-run Mac profile. Saved operator choices take precedence thereafter."""
    from dotenv import dotenv_values

    from loopy.runtime.arguments import GPT_LIVE_MODEL
    env = {**dotenv_values(ROOT / '.env'), **os.environ}
    models = Path.home() / '.local/share/loopy/models'
    er = 'on' if env.get('LOOPY_ER_PAID_TIER') == '1' else 'off'
    return validate(dict(host=NO_HOST, hardware_id=NO_ROBOT) | named_robot() | dict(
        body_controller='gemma', live_model=GPT_LIVE_MODEL, video_format='jpeg',
        media_resolution='high', memstore=bool(env.get('LOOPY_MEMSTORE_TOKEN')),
        body_checkpoint=str(models / 'v62/checkpoint'), speech_gestures='playful',
        speech_director=str(models / 'stage-c/director.npz'),
        body_mirror_policy=str(models / 'stage-c/mirror.npz'),
        body_face_follow=True, body_idle_motion=True, body_assist='on', body_mirror_tilt='mirror',
        body_mirror_distance=True, body_camera_fps=4, body_hud=True, hud='on',
        tracking_speed=42, reach_model='refined', er=er, er_track=er,
        er_paid_tier=er == 'on', er_heartbeat=0, er_track_seconds=20,
        sounds=True, recorded_moves=True, autonomy=True, laptop_mic=False, wake='configured',
        wake_model=str(models / 'wake/hey_loopy.onnx'),
        wake_manifest=str(models / 'wake/hey_loopy.manifest.json'),
    ))


def active(value) -> bool:
    return value is not None and value is not False and value not in ('off', '')


def validate(settings: dict, *, saved: bool = False) -> dict:
    """``saved``: read again from the disk and not chosen just now, see ``validate_args``."""
    if not isinstance(settings, dict):
        raise ValueError('Settings must be an object')
    known = {row['key']: row for row in catalog()}
    settings = {key: value for key, value in settings.items() if key not in RETIRED}
    unknown = set(settings) - known.keys()
    if unknown:
        raise ValueError('Unknown settings: ' + ', '.join(sorted(unknown)))
    result = defaults() | settings
    if result['identity_provider'] == 'openai':  # was a choice once. No picture goes there to find out who somebody is
        result['identity_provider'] = 'local'
    if 'live_history_mode' not in settings and result['coordination'] == 'off':
        result['live_history_mode'] = 'native'
    # Migrate this repository's former default only. Custom operator rate cards
    # and explicit app flags retain their own validity checks.
    old = str(ROOT / 'coordinator/config/research-pricing-gpt-6.1-sol-2026-10-18.json')
    sol = str(ROOT / 'coordinator/config/research-pricing-gpt-6.1-sol-2026-12-20.json')
    if result.get('coordination_research_pricing') == old or 'coordination_research_pricing' not in settings:
        if result['worker_model'] == 'gpt-6.1-sol':
            result['coordination_research_pricing'] = sol
        elif result['worker_model'] == 'gpt-6.2-astra':
            result['coordination_research_pricing'] = defaults()['coordination_research_pricing']
    for key, value in result.items():
        row = known[key]
        if row.get('available') is False and value != row['default']:
            raise ValueError(f'{key} is not available')
        if row['kind'] == 'number' and value is None and row['default'] is None:
            continue  # The runtime resolves optional numeric defaults.
        if row['kind'] == 'boolean' and type(value) is not bool:
            raise ValueError(f'{key} must be a boolean')
        if row['kind'] == 'number' and (type(value) not in (int, float)):
            raise ValueError(f'{key} must be a number')
        if key == 'body_camera_fps' and type(value) is not int:
            raise ValueError('body_camera_fps must be an integer')
        if row['kind'] == 'text' and value is not None and not isinstance(value, str):
            raise ValueError(f'{key} must be text')
        if row['choices'] is not None and value not in row['choices']:
            raise ValueError(f'{key} must be one of {row["choices"]}')
        if isinstance(value, str) and any(c in value for c in ('\x00', '\n', '\r')):
            raise ValueError(f'{key} contains control characters')
    for key in ('body_mirror_policy', 'speech_director', 'motion_bank', 'line_reader', 'line_reader_python', 'quick_words', 'look_reader', 'look_reader_python', 'decider_model'):
        if result[key] == '':
            result[key] = None
    check = namespace(result)
    # A selected but missing wake pair is a readiness block, not a reason to
    # prevent editing or starting the other configured capabilities.
    if result['wake'] != 'off' and (not result.get('wake_model') or not result.get('wake_manifest')):
        check.wake_model = check.wake_manifest = None
        check.wake_trial = False
    if (check.er != 'off' or check.er_only) and check.er_trace is None:
        check.er_trace = Path('managed-er.jsonl')
    validate_args(check, saved=saved)
    return result


def namespace(settings: dict) -> argparse.Namespace:
    args = parser().parse_args([])
    for key in vars(args):
        if key not in SPECIAL and key in settings:
            value = settings[key]
            setattr(args, key, Path(value) if value is not None and key in {
                'sim_room', 'body_checkpoint', 'body_mirror_policy', 'speech_director', 'motion_bank', 'line_reader', 'line_reader_python', 'quick_words', 'look_reader', 'look_reader_python', 'decider_model', 'behavior_trace', 'identity_gallery', 'identity_trace', 'er_trace',
                'hud_calibration', 'hud_fibo_harness', 'diarization_python', 'diarization_model',
                'voice_gallery', 'voice_python', 'voice_model',
                'pointer_trace', 'coordination_research_pricing'} else value)
    if args.mode == 'simulator':
        # Saved network coordinates belong to the physical profile.
        args.host = '127.0.0.1'
    args.coordination_promote = [key for key in ('interaction', 'cognition', 'memory', 'autonomy') if settings.get(key)]
    args.no_motion = not settings['motion']
    args.no_camera = not settings['camera']
    args.no_face_tracking = not settings['face_tracking']
    args.wake_model = Path(settings['wake_model']) if settings.get('wake_model') and settings['wake'] != 'off' else None
    args.wake_manifest = Path(settings['wake_manifest']) if settings.get('wake_manifest') and settings['wake'] != 'off' else None
    args.wake_trial = settings['wake'] == 'trial'
    return args


def app_arguments(settings: dict, control: Path, coordination: Path, traces: Path) -> list[str]:
    args = namespace(settings)
    args.run = True
    args.socket, args.coordination_socket = control, coordination
    if (args.er != 'off' or args.er_only) and args.er_trace is None:
        args.er_trace = traces / 'er.jsonl'
    output = []
    for action in parser()._actions:
        if not action.option_strings or action.dest == 'help':
            continue
        value = getattr(args, action.dest)
        if value is None or value is False:
            continue
        flag = action.option_strings[0]
        if isinstance(action, argparse._StoreTrueAction):
            output.append(flag)
        elif isinstance(action, argparse._AppendAction):
            for item in value:
                output.extend((flag, str(item)))
        else:
            output.extend((flag, str(value)))
    return output


def imported_settings(arguments: list[str]) -> dict:
    args = parser().parse_args(arguments)
    result = defaults()
    for key, value in vars(args).items():
        if key not in SPECIAL:
            result[key] = str(value) if isinstance(value, Path) else value
    result.update(motion=not args.no_motion, camera=not args.no_camera,
                  face_tracking=not args.no_face_tracking,
                  wake='trial' if args.wake_trial else 'configured' if args.wake_model else 'off',
                  wake_model=str(args.wake_model) if args.wake_model else None,
                  wake_manifest=str(args.wake_manifest) if args.wake_manifest else None)
    for key in ('interaction', 'cognition', 'memory', 'autonomy'):
        result[key] = key in args.coordination_promote
    if str(result['coordination_research_pricing']).endswith('coordinator/config/research-pricing-2026-09-28.json'):
        result['coordination_research_pricing'] = defaults()['coordination_research_pricing']
    return result


def credentials() -> dict[str, bool]:
    from dotenv import dotenv_values
    env = dotenv_values(ROOT / '.env')
    return {key: bool(os.environ.get(key) or env.get(key)) for key in
            ('GEMINI_API_KEY', 'GOOGLE_API_KEY', 'OPENAI_API_KEY', 'CELERIS_API_KEY', 'PERCEPTRON_API_KEY', 'OPENROUTER_API_KEY')}


def body_installed() -> bool:
    """Whether the Python of the body worker has its packages, and a scikit-learn that opens the checkpoint's wave reader. 1.10 does not."""
    python = Path(os.environ.get('LOOPY_BODY_PYTHON') or Path.home() / 'loopy-body-gym/env/bin/python')
    found = [p.name.split('-')[1].split('.') for p in python.parent.parent.glob('lib/python3.*/site-packages/scikit_learn-*.dist-info')]
    return python.is_file() and any((int(major), int(minor)) < (1, 10) for major, minor, *_ in found)


def readiness(settings: dict) -> dict[str, dict]:
    """Local, no paid requests; failing optional features do not veto the host."""
    ready = {}
    keys = credentials()
    def block(key, reason, remedy):
        ready[key] = {'reason': reason, 'remedy': remedy}
    from loopy.runtime.arguments import GPT_LIVE_MODEL, LIVE1_MODEL, asks_openai
    live1, decides = settings.get('live_model') == LIVE1_MODEL, settings.get('decide') in ('shadow', 'on')
    if live1 and not keys['OPENAI_API_KEY'] and (asks := asks_openai(namespace(settings))):
        block('session', 'credentials_missing', f'With Gemini Live 1 these still ask OpenAI: {", ".join(asks)}. Set OPENAI_API_KEY in the project .env as well, or switch them off')
    if settings.get('live_model') == GPT_LIVE_MODEL:
        if not keys['OPENAI_API_KEY']:
            block('session', 'credentials_missing', 'Set OPENAI_API_KEY in the project .env for GPT-Live')
        try:
            live_voice.chosen(settings.get('voice', 'marin'))
        except ValueError as why:
            block('session', 'voice_missing', f'{why}. Put that right, or choose another voice with loopy apply --revision N --set voice=marin')
        if settings['er'] != 'off' and not (keys['GEMINI_API_KEY'] or keys['GOOGLE_API_KEY']):
            block('er', 'credentials_missing', 'Set GEMINI_API_KEY or GOOGLE_API_KEY for Robotics ER')
        if decides and settings.get('decider') != 'own' and not (keys['GEMINI_API_KEY'] or keys['GOOGLE_API_KEY']):
            block('decide', 'credentials_missing', 'Set GEMINI_API_KEY or GOOGLE_API_KEY for the quick decision, or set decide=off. Until then the rules judge alone')
    elif not (keys['GEMINI_API_KEY'] or keys['GOOGLE_API_KEY']):
        block('session', 'credentials_missing', 'Set GEMINI_API_KEY or GOOGLE_API_KEY in the project .env')
    if settings.get('decide') == 'auto':
        block('decide', 'not_chosen', 'This profile says auto, and that is off until somebody chooses it, because the last lines of the talk go to Google with it. Ask the people around Loopy, '
              'and then set decide=on. Or set decide=off, and feel and inner with it. Until then the rules judge alone')
    if decides and settings.get('decider') == 'own':
        from loopy.providers.decide_own import lacking
        if lacks := lacking(settings.get('decider_model'), settings.get('line_reader_python')):
            block('decide', 'model_missing', f'Her small model for decider=own is not supplied, and this is missing: {", ".join(lacks)}. Put one there, or set decider=gemini or decide=off. Until then the rules judge alone')
    if settings.get('body_controller') == 'gemma':
        checkpoint = Path(settings.get('body_checkpoint') or '')
        if settings['mode'] == 'network' and not all(
                (checkpoint / name).is_file() for name in ('head.pt', 'adapter/adapter_config.json')):
            block('session', 'checkpoint_missing', 'Install the selected Gemma body checkpoint')
        elif settings['mode'] == 'network' and not body_installed():
            block('session', 'body_environment_missing', 'Run scripts/loopy-sim setup-body-policy e4b-speech')
        for key in ('body_mirror_policy', 'speech_director', 'motion_bank'):
            file = settings.get(key)
            if file and not Path(file).expanduser().is_file():
                block(key, 'model_missing', 'Select a local NPZ model or clear the optional file')
        for key in ('line_reader', 'look_reader'):
            if settings.get(key) and not (Path(settings[key]).expanduser() / 'reader.json').is_file():
                block(key, 'model_missing', f'Select the folder of a trained {key.replace("_", " ")} or clear it')
        if settings.get('decider_model') and not (Path(settings['decider_model']).expanduser() / 'about.json').is_file():
            block('decider_model', 'model_missing', 'Select the folder of the quick decision model or clear it')
        if settings.get('quick_words') and not Path(settings['quick_words']).expanduser().is_file():
            block('quick_words', 'model_missing', 'Select the Python that runs the quick recogniser or clear it')
    if settings.get('body_sounds', 'off') != 'off':
        from loopy.sound.body_sounds import Shelf
        if lacks := (shelf := Shelf.of('Kore' if live1 else settings.get('voice', 'marin'))).lacks:
            block('body_sounds', 'recordings_missing', f'The noises of her body are not supplied, and this is missing from {shelf.folder}: {lacks}. Make them with tools/dev/body_sounds.py, or set body_sounds=off. Until then she moves in silence')
    if settings.get('identity_gallery'):
        try:
            from loopy.perception.identity import Gallery
            Gallery.load(Path(settings['identity_gallery']), repo=ROOT)
        except (OSError, ValueError, KeyError, TypeError):
            block('identity_gallery', 'gallery_invalid', 'Select a reviewed face gallery')
    if settings['wake'] != 'off':
        try:
            from loopy.behavior.wake import LivekitDetector
            LivekitDetector(settings['wake_model'] or '', settings['wake_manifest'] or '',
                            evaluation=settings['wake'] == 'trial')
        except Exception as exc:
            block('wake', 'wake_assets_invalid', f'Select matching installed model and manifest ({type(exc).__name__})')
    if settings['face_tracking'] and not (ROOT / '.venv-face/bin/python').is_file() and not os.environ.get('REACHY_FACE_PYTHON'):
        block('face_tracking', 'face_environment_missing', 'Prepare the face worker environment from deploy/README.md')
    if settings.get('diarization', 'off') != 'off':
        if (not Path(settings['diarization_python']).is_file() or not all(
                (Path(settings['diarization_model']) / name).is_file()
                for name in ('config.json', 'processor_config.json', 'model.safetensors', 'source.json'))):
            block('diarization', 'diarization_assets_missing', 'Install the isolated Nemotron worker and pinned model; see research/speech-diarization.md')
    if settings.get('voice_gallery'):
        try:
            from loopy.perception.voice import MODEL_FILE, VoiceGallery
            VoiceGallery.load(settings['voice_gallery'])
            if not Path(settings['voice_python']).is_file() or not (Path(settings['voice_model']) / MODEL_FILE).is_file():
                raise ValueError('Missing voice worker/model')
        except (OSError, ValueError, KeyError, TypeError):
            block('voice_gallery', 'voice_assets_invalid', 'Prepare the local voice worker and reviewed profiles; see research/voice-recognition.md')
    if settings.get('behavior_provider', 'local') == 'openai' and settings['behavior'] != 'off' and not keys['OPENAI_API_KEY']:
        block('behavior', 'credentials_missing', 'Set OPENAI_API_KEY for OpenAI Decisions')
    if settings.get('behavior_provider', 'local') == 'celeris' and settings['behavior'] != 'off' and not keys['CELERIS_API_KEY']:
        block('behavior', 'credentials_missing', 'Set CELERIS_API_KEY for Celeris Decisions')
    if settings.get('identity_provider', 'local') == 'celeris' and settings.get('identity_gallery') and not keys['CELERIS_API_KEY']:
        block('identity_gallery', 'credentials_missing', 'Set CELERIS_API_KEY for Celeris face comparisons')
    if settings['cognition'] or settings['autonomy']:
        if not keys['OPENAI_API_KEY']:
            block('cognition', 'credentials_missing', 'Set OPENAI_API_KEY in the project .env')
        else:
            from datetime import datetime, timezone
            try:
                card = json.loads(Path(settings['coordination_research_pricing']).read_text())
                multipliers = card.get('speedMultipliers', {})
                if not isinstance(multipliers, dict) or any(
                    speed not in ('default', 'fast', 'ultrafast') or type(value) is not int
                    or not 1 <= value <= 100 or (speed == 'default' and value != 1)
                    for speed, value in multipliers.items()
                ):
                    raise ValueError('Invalid speed pricing')
                now = datetime.now(timezone.utc)
                valid = datetime.fromisoformat(card['verifiedAt'].replace('Z', '+00:00')) <= now < datetime.fromisoformat(card['validUntil'].replace('Z', '+00:00'))
                if not valid:
                    block('cognition', 'pricing_expired', 'Import a currently verified pricing card in Setup; dates are never extended automatically')
                elif card['model'] != settings['worker_model'] or card.get('ratesAreCeilings') is not True or any(
                    type(card.get(k)) is not int or card[k] <= 0 for k in ('inputMicrosPerMillion', 'outputMicrosPerMillion', 'searchCallMicros')):
                    raise ValueError('Invalid card')
                elif settings.get('worker_speed', 'default') != 'default':
                    multiplier = multipliers.get(settings['worker_speed'])
                    if type(multiplier) is not int or not 1 <= multiplier <= 100:
                        block('cognition', 'pricing_speed_unverified', 'Select a pricing card that verifies the chosen research speed, or use default speed')
            except (OSError, ValueError, KeyError, TypeError):
                block('cognition', 'pricing_invalid', 'Select a valid pricing card for the configured worker model')
    if settings['pointer'] != 'off' and not (keys['PERCEPTRON_API_KEY'] or keys['OPENROUTER_API_KEY']):
        block('pointer', 'credentials_missing', 'Set PERCEPTRON_API_KEY or OPENROUTER_API_KEY in the project .env')
    if settings['coordination'] != 'off' and not (ROOT / 'coordinator/dist/main.js').is_file():
        block('session', 'coordinator_build_missing', 'Run cd coordinator && pnpm build')
    if settings['live_history_mode'] != 'native' and settings['coordination'] != 'chord':
        block('live_history_mode', 'coordinator_unavailable', 'Enable Chord coordination in Setup to persist conversation history; native compression remains available')
    return ready


def effective(settings: dict, blocked: dict) -> dict:
    result = copy.deepcopy(settings)
    for key in blocked:
        if key == 'wake':
            result['wake'] = 'off'
        elif key == 'live_history_mode':
            result[key] = 'native'
        elif key == 'face_tracking':
            result.update(face_tracking=False, er_track='off', body_face_follow=False,
                          body_mirror_distance=False, body_mirror_tilt=None, body_mirror_policy=None,
                          body_idle_motion=False, body_assist='off', identity_gallery=None)
        elif key == 'cognition':
            # Keep memory and interaction, but never advertise unusable paid work.
            result['cognition'] = result['autonomy'] = False
        elif key == 'er':
            result.update(er='off', er_track='off', er_calibration='sdk', pointer='off')
        elif key in ('pointer', 'diarization', 'decide'):
            result[key] = 'off'
            if key == 'diarization':
                result['voice_gallery'] = None
            elif key == 'decide':  # both hang on it, and the app would not start with them alone
                result['feel'] = result['inner'] = 'off'
        elif key == 'voice_gallery':
            result['voice_gallery'] = None
        elif key == 'behavior':
            result['behavior'] = 'off'
        elif key in ('identity_gallery', 'body_mirror_policy', 'speech_director', 'motion_bank', 'line_reader', 'quick_words', 'look_reader', 'decider_model'):
            result[key] = None
    return result


def _auto_is_on(key: str, settings: dict) -> bool:
    """Whether the app makes an "on" of this switch's "auto" (``arguments.validate_args``). With the old body it mostly doesn't, and then the list must not call it on."""
    from loopy.runtime.arguments import PLAY_MODELS
    stream = settings.get('body_motion') == 'stream'
    return {'held': stream and bool(settings.get('camera')), 'keeps_looking': stream, 'decide': False, 'web': stream and settings.get('live_model') in PLAY_MODELS,
            'quick_ears': stream and settings.get('mode') == 'network'}.get(key, True)


def feature_rows(requested: dict, applied: dict | None, runtime: dict | None,
                 blocked: dict | None = None) -> list[dict]:
    blocked = blocked or {}
    rows = []
    awake = runtime and runtime.get('state') == 'engaged'
    for definition in catalog():
        key = definition['key']
        want = requested.get(key)
        have = applied.get(key) if applied is not None else None
        state, reason, remedy = 'Unknown', 'runtime_unavailable', 'Start Loopy or reconnect'
        if definition.get('available') is False:
            state, reason, remedy = 'Blocked', 'not_implemented', definition['description']
        elif key in blocked:
            state, reason, remedy = 'Blocked', blocked[key]['reason'], blocked[key]['remedy']
        elif key == 'autonomy' and active(want) and 'cognition' in blocked:
            state, reason, remedy = 'Blocked', blocked['cognition']['reason'], blocked['cognition']['remedy']
        elif runtime is not None and applied is not None:
            on = active(have) and (have != 'auto' or _auto_is_on(key, applied))
            state, reason, remedy = ('Ready' if on else 'Off'), '', ''
            if awake and on:
                state = 'Active'
            if key == 'wake' and active(have):
                wake = runtime.get('wake') or {}
                state = 'Ready' if wake.get('ready') else 'Starting' if wake.get('listening') else 'Paused'
                reason = str(wake.get('paused') or wake.get('model_status') or '')
                if awake and not wake.get('listening'):
                    reason = 'already_awake'
                if wake.get('error'):
                    state, reason = 'Fault', str(wake['error'])
            if key == 'live_history_mode':
                history = runtime.get('live_history') or {}
                if have == 'native':
                    state, reason = 'Ready', 'native_compression'
                elif not awake:
                    state, reason = 'Ready', 'prepares_when_awake'
                elif not history.get('ready'):
                    state, reason = 'Blocked', history.get('reason') or 'history_not_ready'
                else:
                    state, reason = 'Active', 'shadow_preparation' if have == 'shadow' else ''
                if history.get('image_selector') == 'authentication_failed':
                    reason = reason or 'image_selection_authentication_failed'
                    remedy = ('Visual history selection paused. Check the configured OpenAI key before the next '
                              'Play session. Original history is retained.')
            if key in ('motion', 'face_tracking', 'camera'):
                cap = {'face_tracking': 'tracking'}.get(key, key)
                if awake and active(have) and not (runtime.get('capabilities') or {}).get(cap):
                    state, reason = 'Blocked', 'runtime_capability_unavailable'
            if key == 'hud' and active(have):
                perception = runtime.get('perception') or {}
                if not perception:
                    state, reason = 'Starting', 'perception_unavailable'
                elif perception.get('faults'):
                    state, reason = 'Ready', 'partial: ' + ', '.join(sorted(perception['faults']))
                elif have == 'preview':
                    state, reason = 'Ready', 'local_preview'
                if not perception.get('calibrated'):
                    remedy = 'Calibrate timing and audio alignment before enabling projected sound sectors'
            if key == 'diarization' and active(have):
                diarization = runtime.get('diarization') or {}
                if diarization.get('fault'):
                    state, reason = 'Fault', diarization['fault']
                elif diarization.get('state') == 'loading':
                    state, reason = 'Starting', 'loading_local_model'
                elif not diarization:
                    state, reason = 'Starting', 'diarization_unavailable'
                elif have == 'preview':
                    state, reason = 'Ready', 'local_preview'
            if key == 'motion' and runtime.get('motion_fault'):
                state, reason = 'Fault', str(runtime['motion_fault'])
            if key == 'face_tracking' and (runtime.get('attention') or {}).get('fault'):
                state, reason = 'Fault', str(runtime['attention']['fault'])
            if key == 'autonomy' and active(have):
                coord = runtime.get('coordination') or {}
                cognition = coord.get('cognition') or {}
                if 'autonomy' not in coord.get('promoted', []):
                    state, reason = 'Blocked', 'not_promoted'
                elif not cognition.get('autonomy_enabled'):
                    state, reason = 'Paused', 'operator_paused'
            if key in ('cognition', 'memory', 'interaction') and active(have):
                coord = runtime.get('coordination') or {}
                if not coord.get('healthy'):
                    state, reason = 'Blocked', 'coordinator_unavailable'
                elif key == 'cognition' and any(t.get('status') == 'running' for t in (coord.get('cognition') or {}).get('tasks', [])):
                    state = 'Active'
        rows.append(definition | {'requested': want, 'applied': have, 'state': state,
                                  'reason': reason, 'remedy': remedy,
                                  'pending': applied is not None and want != have})
    return rows


def disk_check(path: Path) -> dict:
    parent = path
    while not parent.exists():
        parent = parent.parent
    return {'path': str(path), 'writable': os.access(parent, os.W_OK),
            'free_bytes': shutil.disk_usage(parent).free}
