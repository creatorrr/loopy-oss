# Celeris face calibration and a second enrollment — 2026-10-18

The user requested Celeris face-matching calibration and subsequent enrollment
of a second person, confirmed their consent, and attended the capture prompts. Face media
and detailed responses remain outside Git. No occupation was added to the
recognition gallery; identity remains an observation, never authorization.

## Capture and findings

Using the existing session recorder (no additional SDK/camera owner), captured
12 Diwank query crops and 10 query crops of the second person. Selection: nine per person.
Held out from cutoff selection: three Diwank and one crop of the second person. Six separate
enrollment candidates were captured afterward; three visually reviewed
views were used as references, and none was reused as a query. The farther
pose frequently missed the local face detector, before any Celeris request;
closer subjects worked. Camera softness and correlated nearby frames limit
these measurements.

Original gallery: `154fc2947bb1486b`, three Diwank references. The original
OpenAI-compatible image path accepted all 12 Diwank crops but incorrectly
accepted 8 of 10 crops of the second person as Diwank at concentration >=0.70. Scores overlapped,
so no threshold in the declared grid retained positives with zero false matches.

Celeris documents that its `/decisions` compatibility route flattens text and
renames images `image_1`, `image_2`, etc.; adjacent text does not attach custom
names. Our identity prompt relied on named references and QUERY. The corrected
image path uses `/systemone`, `x_celeris.images` keyed by the original names,
and explicit `max_soft_tokens=560`. Text-only requests still use `/decisions`.
The change includes both explicit names and resolution; the experiment does
not isolate their individual contributions.

Same 22 query images, corrected image path: all 12 Diwank crops accepted,
zero false known matches on ten unenrolled crops of the second person (seven abstentions,
three explicit unknowns). The predeclared cutoff grid selected the existing
0.70; no threshold was loosened. The four held-out crops were all correct or
appropriately rejected. Two held-out examples were inspected during protocol
diagnosis, so this is a small development check, not untouched benchmark proof.

## Two-person gallery

New private gallery: `~/loopy-data/identity/two-people-20261018/gallery.json`,
version `3f4e588edecd3144`, six references (three per person), seven images per
request including QUERY, within Celeris's eight-image limit.

Replayed the same 22 query crops with their actual person labels against the
new gallery: 21 correct, one abstention, zero swaps of the two at 0.70. All
four withheld-from-selection crops matched. This final gallery has no third
unenrolled person test; do not claim general stranger rejection or calibrated
probabilities of correctness. False acceptance should be checked with another
consenting person before treating the matcher as broadly reliable.

Artifacts:
- `~/loopy-data/calibration/celeris-faces-20261018/` — original requests/results
- `~/loopy-data/calibration/celeris-faces-20261018-named/` — corrected path
- `~/loopy-data/calibration/celeris-faces-20261018-two-person/` — final gallery check
- `~/loopy-data/identity/second-20261018/enrollment-candidates/` — separate enrollment captures

Source: https://docs.celeris.ai/decisions (image naming, named System One images,
resolution control and eight-image limit, read 2026-10-18).

Implementation checks: 98 focused Python tests passed, including explicit image
names, preserved distributions, recomputed entropy concentration, eight-image
bound, calibration split exclusion and unchanged text behavior. Ruff passed.

Activation: Apply `3faf34c5-489d-4333-88a1-633555a8f8b3` saved revision 27 and
confirmed tuck before stopping. Its replacement hit a transient media readiness
failure (Opus decoder not yet present). Start `1e450798-2d5c-4843-9213-d59ba6af336e`
completed with the new gallery and Celeris client. Explicit final Sleep returned
`already_asleep`; resources closed, no runtime fault, tucked startup baseline.
Final recording: `~/loopy-data/sessions/20261018T122047Z-managed/`.
No additional attended wake was performed after deployment.
