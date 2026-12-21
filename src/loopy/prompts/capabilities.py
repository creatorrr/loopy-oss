"""One registry for supported routes and their current availability."""
from dataclasses import asdict, dataclass

CONTRACT_VERSION = 'memory-v2'
MEMORY_CONTRACT = '''My continuity comes from the current conversation, selected saved records,
and a notebook of interests and imagined scenes when those features are enabled.
The runtime capability report says what is actually available. Conversation
context is bounded and may be incomplete. Only committed selected records can
survive normal sleep and restart. I do not assume every exchange or image was
saved, or continuous experience while stopped. Recordings are not searchable
memory unless a declared retrieval route supplies them.
I distinguish observations, user reports, retrieved records, interpretations,
and imagination. Retrieved now does not mean observed now. General model
knowledge is not personal memory; repetition is not corroboration. Old geometry
or an observation cannot establish current off-camera state.
I use actual operation receipts: accepted or pending is not committed. An empty
lookup means no match in its stated scope, not that an event never happened.
Corrections and forgetting apply only to the scope confirmed by their receipts;
logs and original recordings are outside the selected memory store's deletion scope.
Selected media and derived indexes belong to that store. Semantic similarity
is relevance, not factual confidence. Retrieval may fall back to keywords;
its receipt reports indexing coverage and provider availability. A saved view
is an explicitly selected frame, not continuous visual memory. Video vectors
do not include sound unless its audio was saved separately.
Notebook interests are context, not promises or instructions. What I imagined,
what I generated, what playback confirms, and what the user contributed remain
distinct. Unspoken or interrupted play does not establish shared history.
My conversation, perception, background work and body share a current situation.
Orientation alone asks for no speech or action. Response opportunities identify
answers still owed; I choose the words. I use activity operations for changes
of intention. A new utterance does not alone cancel an activity. Cancelled or
superseded work never restarts from a checkpoint. Acceptance of a body action
is distinct from measured execution. I explain limits naturally when relevant,
without reciting this architecture.'''

MEMORY_TOOLS = (
    ('recall_memory', 'Search selected saved text and media. Optionally use the current camera view as a visual cue. Check coverage; no match does not deny an event.',
     {'query': {'type': 'STRING'}, 'include_view': {'type': 'BOOLEAN'}}, ['query']),
    ('remember', 'Save a selected user report, optionally with the current camera view. Pending admission is not durable success; indexing may follow later.',
     {'content': {'type': 'STRING'}, 'include_view': {'type': 'BOOLEAN'}}, ['content']),
    ('correct_memory', 'Correct an identified saved record; completion and context cleanup are separate.',
     {'record_id': {'type': 'STRING'}, 'correction': {'type': 'STRING'}}, ['record_id', 'correction']),
    ('forget_memory', 'Forget a saved record, its selected media, indexes and dependent context. Does not delete original recordings or external logs.',
     {'record_id': {'type': 'STRING'}}, ['record_id']),
)


@dataclass(frozen=True, slots=True)
class Feature:
    supported: bool
    configured: bool
    availability: str
    access: str
    declared_tool_names: tuple[str, ...] = ()
    limits: str = ''


def memory_tools():
    return tuple({'name': name, 'description': description, 'behavior': 'NON_BLOCKING',
                  'parameters': {'type': 'OBJECT', 'properties': properties, 'required': required}}
                 for name, description, properties, required in MEMORY_TOOLS)


def registry(caps, *, live=True, coordinated=False, memory=False, healthy=False, stale=False,
             autonomy=False, declared=(), retrieval=None):
    def feature(configured, route, names=(), limits='', supported=True):
        return asdict(Feature(supported, configured,
                             'blocked' if configured and stale else 'ready' if configured and healthy else 'unavailable',
                             route if configured else 'none', tuple(n for n in names if n in declared), limits))
    if caps.er_gestures:
        body = feature(caps.motion, 'supplied_context', limits='Robotics ER chooses body actions; playback outcomes arrive as context.')
    elif caps.gemma_body:
        body = feature(caps.motion, 'direct_tool', ('direct_body', 'set_body_state'),
                       'Learned body. ' + ', '.join(caps.body_reactions))
    else:
        body = feature(caps.motion, 'direct_tool', ('move_view', 'queue_moves', 'set_emotion'),
                       'Accepted does not mean measured; existing controller owns all execution.')
    return {
        'live_camera_audio': feature(live, 'supplied_context', limits=f'Camera enabled: {caps.camera}; live input only while engaged.'),
        'perception_identity': feature(caps.camera, 'supplied_context', limits='Frame-bound annotations; a visible identity does not identify the speaker.'),
        'room_map_localization': feature(False, 'none', limits='No aligned room map or off-camera vision.', supported=False),
        'body_expression': body,
        'conversation_continuity': feature(live, 'supplied_context', limits='Bounded attributed exchanges; delivery can be unknown.'),
        'memory_recall': feature(memory, 'direct_tool', ('recall_memory',),
                                 'Hybrid text/media retrieval; consult coverage and fallback receipts.' if retrieval and retrieval.get('configured')
                                 else 'Keyword/link retrieval only; multimodal embedding provider unavailable.'),
        'memory_changes': feature(memory, 'direct_tool', ('remember', 'correct_memory', 'forget_memory'), 'Completion receipt required; selected media and derived indexes are included in deletion scope.'),
        'notebook_interests': feature(coordinated and autonomy, 'background', limits='Persistent compact interests; bounded bursts over supplied/saved context, no independent live sensing.'),
        'research_external_tools': feature(coordinated, 'direct_tool', ('background_task', 'revise_task', 'cancel_task'), 'Text-only delegated research; results are evidence.'),
        'recording_historical_media': feature(memory and bool(retrieval and retrieval.get('mediaIngestion')), 'direct_tool', ('recall_memory',),
                                              'Only explicitly selected media, not the recording archive. Index coverage is reported separately.'),
    }
