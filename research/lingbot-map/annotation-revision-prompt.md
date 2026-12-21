You are revising your own annotation proposal, using feedback from the independent
operator/reviewer. Preserve your role and source-photo restrictions from the
original task. Do not modify other workers' proposals or run correction yourself.

The operator supplies:
- your workspace and the exact region/object IDs needing review;
- the support report/overlays, if the problem is unsupported fit anchors;
- validator errors or the reviewer's evidence and observations;
- a clear distinction between a syntax failure, missing depth support, visible
  surface-boundary error, and uncertain physical geometry.

First back up annotations.json and objects.json. Reopen the relevant original
photos and your own numbered overlays. Fix syntax and crossed boundaries, but
do not assume a lower residual or a higher confidence score means the physical
selection is correct. In particular, the table's flat wooden border belongs to
the tabletop; the stone inset is not the measured outer edge.

For an unsupported anchor, look for visible, noncollinear support on the same
face or another source view of that face. If that is unavailable, retain the
skip or disable the proposal with a reason. Do not move points onto a different
object, relax confidence thresholds, infer hidden faces, or widen polygons to
force a correction. For boxes, remove background admitted through openings when
source photos allow a more precise visible-component polygon.

Run both validators, render every changed frame, and inspect the resulting
overlays. Finish with the IDs changed, IDs deliberately retained/skipped, the
specific evidence used, and remaining uncertainty. You are returning revised
proposals; the independent reviewer decides whether the result is acceptable.
