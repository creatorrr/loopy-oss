# Expressive Celeris trial — 2026-10-18

The user requested looser guards and bodily reactions to both incoming and
outgoing speech after rejecting v3's live behavior. This is an attended trial,
not a general calibration or physical acceptance claim.

- Act concentration floor: 0.65 -> **0.45**.
- Incoming addressed probability: 0.80 -> **0.65**.
- A confirmed outgoing reply uses its known provider origin. It does not need
  to establish that Loopy is talking *to itself*. Its act still must pass the
  concentration floor. Provisional/holding replies remain ineligible.
- Appreciation and explicit agreement use a clearer acknowledgment nod;
  disagreement uses a small shake. Surprise adds a bounded lift/antenna perk.
- Repetition cooldown is four seconds for curiosity, acknowledgment, surprise
  and disagreement. One reaction per utterance and interruption still apply.
- Six-turn/45-second context bounds are unchanged. Named third-party speech
  overrides conversational continuity in the prompt.

The live v3 trace did produce three performances: one appreciation and two
curiosity gestures. However, the head was held near the upward clearance limit
(pitch -15.23 degrees). The first curiosity command moved roll only 0.32 degrees;
the next moved roll effectively zero. Measured roll spans were about 0.31 and
0.05 degrees. Passing model checks and command admission did not establish
visible movement.

Active behavior now reserves room when following a face: it softens the pitch
toward level until the existing clearance model admits the actual tilt/accent
extrema. Deliberate gaze, final shell clamps, torque and gains are unchanged.
A regression reproduces the recorded upward posture and verifies a greater
than 4.5-degree commanded tilt and return with low familiarity. This is an
offline trajectory check, not measured hardware acceptance.

The latest 54-case model check produced 13/14 strictly appropriate reactions,
plus an acknowledgment where a joke reaction was labelled, and two extra
reactions to truncated fragments in the 30 no-evidence cases. Both incoming
and outgoing surprise cases fired; confirmed outgoing agreement/disagreement
also fired. Median request time was 0.298 seconds. A prior prompt pass wrongly
admitted the named third-party case; the revised prompt rejected it. These are
development passes, not independent validation or a false-positive estimate.

`cases.jsonl`, `profile.json` and `report.json` preserve the final fixtures,
contract and measurements. Raw captures, including the first pass, stay in
`~/loopy-data/calibration/celeris-expressive-20261018/`. The user explicitly chose
the increased responsiveness; the observed extra reactions are retained in
the report rather than hidden by changing fixture labels.
