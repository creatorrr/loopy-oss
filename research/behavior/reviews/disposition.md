# Review disposition

Both reviews were requested at high effort with the implementation and approved
plan. They were read-only. Credentials, real transcripts and images were excluded.

Applied: distinguish accepted/started/SDK-emitted; retry transient busy/listening
inside the original deadline; coalesce user transcript prefixes under one ID;
finalize user evidence once; anchor assistant end opportunities to drained PCM
and estimated audible completion; lengthen bounded final evidence retention;
stop an active sound permanently when speech returns; throttle quiet bid retries;
reject transcript overflow; retry failed context enqueue and include scope in its
host cache key; invalidate face results on ambiguous spatial continuity; only
consume matching frame sequences; handle identity read errors as unavailable;
check gesture trigger acceptance; correct multi-image token accounting.
Follow-up integration checks also covered correction after queue admission,
duplicate pending work across appended evidence, bounded face image dimensions,
sleep cancellation of in-flight reads and the complete synthetic host path.

Kept deliberately: accompaniment may use the head during speech. The production
runner has sway disabled and the new mode disables legacy automatic authors;
PRIMARY deliberate head effects remain protected. A blanket speaking gate would
prevent the approved accompaniment use case. Physical size/timing is unaccepted.

Qualified: `_claim` never stores a None effect, so the reported None dereference
is unreachable through public paths. Entropy concentration stays in an unclear
identity result for evaluation, not as a correctness probability. Identity uses
its own conservative track version and cannot alter AtEase or greetings. Gemini
cloud video does not compete for local GPU inference; opt-in controls local
image/text contention, not ordinary camera capture. Camera capture stays single.

The original reviews describe their submitted snapshot, not the final tree.
Tests/reports and the implementation note record subsequent verification.
