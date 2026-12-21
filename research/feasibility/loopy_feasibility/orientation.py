"""E02 arm B's memory product: a small, inspectable orientation cache for a tabletop robot.

No SLAM and no metric map. Entities carry stable ids, aliases with provenance,
relations, affordances (what the environment offers, kept apart from what this
robot can execute), keyframe references and one last observation. A frame
record says whether spatial memory lines up with the robot now. Every mutation
appends one update with the next version number; nothing is edited in place.

The kit's rules (fixtures/orientation_example.json, ARCHITECTURE_HYPOTHESES.md):

- moving the base or camera, or a calibration change, invalidates spatial
  alignment (a new frame version starts ``invalid``); names survive;
- an occluded or removed object keeps its identity; last seen is history, not
  a fresh occupancy claim;
- a person needs user-confirmed identity; a new occupant of an old seat or an
  ambiguous match is a separate, unconfirmed track, never the remembered person;
- a corrected alias supersedes the old one, which stays with its provenance;
- a restart reloads semantic memory with alignment ``unverified``; monotonic
  times from the previous process are never compared with the new clock;
- relocalizing opens a new frame version with alignment ``valid``.

``hot_view`` is the fast runtime product: a bounded retrieval result. It calls a
location fresh only for an observation in this session, inside the freshness
limit, in the current frame version, with alignment valid and a trusted capture
geometry. Everything else is reported as last seen, with the reason.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

PROVENANCE = ("user_confirmed", "observed", "hypothesized")
AFFORDANCE_STATUS = ("observed", "user_stated", "hypothesized")
KINDS = ("object", "person", "zone")
IDENTITY = ("user_confirmed", "observed", "unconfirmed", "ambiguous")
ACTIONS = ("aim", "reacquire_before_aim", "ask_clarify", "explain_limit", "report_last_seen")
INTENTS = ("look", "where", "about")  # any other intent names a capability the request needs
FRESHNESS_MS = 450.0
LIMITS = {"candidates": 5, "relations": 6, "affordances": 4, "keyframes": 2}

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset({"the", "a", "an", "my", "our", "your", "his", "her", "their", "that", "this", "those",
                   "these", "one", "it", "them"})
_DEICTIC = frozenset({"it", "that", "this", "them", "those", "these", "him", "her"})
_ANY = frozenset({"", "thing", "object", "something", "what"})
_GENERIC = _ANY | {"person"}
_RELATION = re.compile(r"^(?P<head>.*?)\s*\b(?P<pred>left of|right of|next to|beside|near|behind|in front of"
                       r"|at|on)\s+(?P<obj>.+)$")
_PREDICATES = {"left of": "left_of", "right of": "right_of", "next to": "next_to", "beside": "next_to",
               "near": "next_to", "behind": "behind", "in front of": "in_front_of"}
_INVERSE = {"left_of": "right_of", "right_of": "left_of", "behind": "in_front_of", "in_front_of": "behind",
            "next_to": "next_to"}


def _norm(text: str) -> str:
    """Lowercase words without leading determiners: "the workshop mug" -> "workshop mug", "Person A" kept."""
    words = _WORD.findall(text.lower())
    while words and words[0] in _STOP:
        words.pop(0)
    return " ".join(words)


@dataclass(frozen=True, slots=True)
class Alias:
    text: str
    provenance: str            # user_confirmed | observed | hypothesized
    source: str
    evidence_id: str | None = None
    status: str = "active"     # active | superseded (a correction never deletes the old name)
    version: int = 0           # update that added it, or superseded it


@dataclass(frozen=True, slots=True)
class Affordance:
    name: str
    status: str                # observed | user_stated | hypothesized
    source: str
    robot_can_execute: bool = False  # what the environment offers is not what this robot can do
    evidence_id: str | None = None


@dataclass(frozen=True, slots=True)
class Keyframe:
    ref: str                   # path or opaque reference; the image is never inlined
    sha256: str | None
    capture_pose: dict | None  # {"roll", "pitch", "yaw", "body"} degrees; None when unknown
    frame_version: int
    evidence_id: str | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    evidence_id: str
    seen_ms: float             # host monotonic of the session that observed it
    frame_version: int
    session: int
    zone: str | None = None
    bearing_deg: float | None = None
    bearing_uncertainty_deg: float | None = None
    depth_m: float | None = None
    geometry_trusted: bool = True  # capture pose known and calibration matched
    track_id: str | None = None


@dataclass(frozen=True, slots=True)
class Relation:
    subject: str
    predicate: str
    object: str
    evidence_id: str | None
    frame_version: int
    status: str = "observed"   # observed | user_stated | last_observed | stale


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    kind: str
    category: str | None = None
    aliases: tuple[Alias, ...] = ()
    affordances: tuple[Affordance, ...] = ()
    keyframes: tuple[Keyframe, ...] = ()
    last_observation: Observation | None = None
    presence: str = "unknown"  # present | absent | left | unknown, as of the last evidence
    identity_status: str = "observed"
    candidates: tuple[str, ...] = ()  # people an unconfirmed track might be; never assumed

    def name(self) -> Alias | None:
        """The newest active alias, preferring user-confirmed names."""
        active = [a for a in self.aliases if a.status == "active"]
        confirmed = [a for a in active if a.provenance == "user_confirmed"]
        return (confirmed or active or [None])[-1]


@dataclass(frozen=True, slots=True)
class Frame:
    id: str
    version: int
    alignment: str             # valid | invalid | unverified
    metric_calibration: str = "not_available"
    geometry_kind: str = "qualitative_zones_and_bearings"
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Update:
    version: int
    op: str
    t_ms: float | None
    evidence_id: str | None
    payload: dict


@dataclass(frozen=True, slots=True)
class HotView:
    """One bounded retrieval result; ``as_dict`` is what reaches a provider."""
    query: str
    intent: str
    entity_ids: tuple[str, ...]
    match: str
    ambiguous: bool
    location_fresh: bool
    action: str
    reason: str
    frame: dict
    candidates: tuple[dict, ...]
    truncated: bool
    memory_version: int

    def as_dict(self) -> dict:
        return {"query": self.query, "intent": self.intent, "entity_ids": list(self.entity_ids),
                "match": self.match, "ambiguous": self.ambiguous, "location_fresh": self.location_fresh,
                "action": self.action, "reason": self.reason, "frame": dict(self.frame),
                "candidates": list(self.candidates), "truncated": self.truncated,
                "memory_version": self.memory_version}


class Memory:
    """Semantic inventory + frame state + append-only update log. Single-threaded by design."""

    def __init__(self, *, map_id: str = "tabletop", frame: Frame | None = None, capabilities=(),
                 zones: dict[str, str] | None = None, session: int = 1, version: int = 0,
                 synthetic: bool = False):
        self.map_id, self.synthetic = map_id, synthetic
        self.frame = frame or Frame("world", 1, "unverified")
        self.capabilities = tuple(capabilities)
        self.zones = dict(zones or {})
        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self.session, self.version = session, version
        self.updates: list[Update] = []

    # ---- log -------------------------------------------------------------------------
    def _log(self, op: str, t_ms: float | None, evidence_id: str | None, **payload) -> int:
        self.version += 1
        self.updates.append(Update(self.version, op, t_ms, evidence_id, payload))
        return self.version

    def entity(self, entity_id: str) -> Entity:
        try:
            return self.entities[entity_id]
        except KeyError:
            raise KeyError(f"unknown entity {entity_id!r}") from None

    # ---- semantic inventory ------------------------------------------------------------
    def add_entity(self, entity_id: str, kind: str, *, category: str | None = None,
                   identity_status: str | None = None, candidates=(), t_ms=None, evidence_id=None) -> int:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if identity_status is not None and identity_status not in IDENTITY:
            raise ValueError(f"identity_status must be one of {IDENTITY}")
        old = self.entities.get(entity_id)
        status = identity_status or (old.identity_status if old else "observed")
        entity = (replace(old, kind=kind, category=category or old.category, identity_status=status,
                          candidates=tuple(candidates) or old.candidates) if old else
                  Entity(entity_id, kind, category, identity_status=status, candidates=tuple(candidates)))
        self.entities[entity_id] = entity
        return self._log("entity", t_ms, evidence_id, id=entity_id, kind=kind, category=entity.category,
                         identity_status=status, candidates=list(entity.candidates))

    def add_alias(self, entity_id: str, text: str, *, provenance: str, source: str, evidence_id=None,
                  t_ms=None) -> int:
        if provenance not in PROVENANCE:
            raise ValueError(f"provenance must be one of {PROVENANCE}")
        e = self.entity(entity_id)
        if any(a.status == "active" and _norm(a.text) == _norm(text) for a in e.aliases):
            return self.version  # already known; no new fact
        version = self._log("alias", t_ms, evidence_id, id=entity_id, text=text, provenance=provenance,
                            source=source)
        self.entities[entity_id] = replace(e, aliases=e.aliases + (
            Alias(text, provenance, source, evidence_id, "active", version),))
        return version

    def correct_alias(self, entity_id: str, new_text: str, *, source: str, old_text: str | None = None,
                      evidence_id=None, t_ms=None) -> int:
        """A user correction. The new name is user-confirmed; the old one is superseded, not deleted.

        Without ``old_text`` every active user-confirmed name of the entity is superseded.
        """
        e = self.entity(entity_id)
        version = self._log("correct_alias", t_ms, evidence_id, id=entity_id, new=new_text, old=old_text,
                            source=source)

        def target(a: Alias) -> bool:
            if a.status != "active":
                return False
            return _norm(a.text) == _norm(old_text) if old_text else a.provenance == "user_confirmed"
        aliases = tuple(replace(a, status="superseded", version=version) if target(a) else a for a in e.aliases)
        self.entities[entity_id] = replace(e, aliases=aliases + (
            Alias(new_text, "user_confirmed", source, evidence_id, "active", version),))
        return version

    def add_relation(self, subject: str, predicate: str, obj: str, *, evidence_id=None, status="observed",
                     t_ms=None) -> int:
        self.entity(subject), self.entity(obj)
        key = (subject, predicate, obj)
        self.relations = [r for r in self.relations if (r.subject, r.predicate, r.object) != key]
        self.relations.append(Relation(subject, predicate, obj, evidence_id, self.frame.version, status))
        return self._log("relation", t_ms, evidence_id, subject=subject, predicate=predicate, object=obj,
                         status=status, frame_version=self.frame.version)

    def add_affordance(self, entity_id: str, name: str, *, status: str, source: str,
                       robot_can_execute: bool = False, evidence_id=None, t_ms=None) -> int:
        if status not in AFFORDANCE_STATUS:
            raise ValueError(f"affordance status must be one of {AFFORDANCE_STATUS}")
        e = self.entity(entity_id)
        kept = tuple(a for a in e.affordances if a.name != name)
        self.entities[entity_id] = replace(e, affordances=kept + (
            Affordance(name, status, source, bool(robot_can_execute), evidence_id),))
        return self._log("affordance", t_ms, evidence_id, id=entity_id, name=name, status=status,
                         source=source, robot_can_execute=bool(robot_can_execute))

    def add_keyframe(self, entity_ids, ref: str, *, sha256: str | None = None, capture_pose: dict | None = None,
                     evidence_id=None, t_ms=None) -> int:
        frame = Keyframe(ref, sha256, capture_pose, self.frame.version, evidence_id)
        for entity_id in entity_ids:
            e = self.entity(entity_id)
            self.entities[entity_id] = replace(e, keyframes=e.keyframes + (frame,))
        return self._log("keyframe", t_ms, evidence_id, ids=list(entity_ids), ref=ref, sha256=sha256,
                         capture_pose=capture_pose, frame_version=self.frame.version)

    # ---- observations and invalidations ------------------------------------------------
    def observe(self, entity_id: str, *, evidence_id: str, seen_ms: float, zone=None, bearing_deg=None,
                bearing_uncertainty_deg=None, depth_m=None, geometry_trusted: bool = True,
                track_id=None) -> int:
        """A current sighting. Untrusted geometry keeps the sighting but drops the bearing.

        A sighting in a different zone marks the entity's remembered relations stale.
        """
        e = self.entity(entity_id)
        obs = Observation(evidence_id, float(seen_ms), self.frame.version, self.session, zone,
                          bearing_deg if geometry_trusted else None,
                          bearing_uncertainty_deg if geometry_trusted else None, depth_m, bool(geometry_trusted),
                          track_id)
        prev = e.last_observation
        moved = bool(prev and prev.zone and zone and prev.zone != zone)
        self.entities[entity_id] = replace(e, last_observation=obs, presence="present")
        stale = self._stale_relations(entity_id) if moved else 0
        return self._log("observe", seen_ms, evidence_id, id=entity_id, zone=zone, bearing_deg=obs.bearing_deg,
                         frame_version=self.frame.version, geometry_trusted=bool(geometry_trusted),
                         moved_from=prev.zone if moved else None, relations_marked_stale=stale)

    def _stale_relations(self, entity_id: str) -> int:
        n = 0
        for i, r in enumerate(self.relations):
            if entity_id in (r.subject, r.object) and r.status != "stale":
                self.relations[i] = replace(r, status="stale")
                n += 1
        return n

    def mark_absent(self, entity_id: str, *, evidence_id: str, t_ms=None) -> int:
        """Observed missing where it was last seen. Identity, names and history stay."""
        e = self.entity(entity_id)
        self.entities[entity_id] = replace(e, presence="absent")
        stale = self._stale_relations(entity_id)
        return self._log("absent", t_ms, evidence_id, id=entity_id, relations_marked_stale=stale)

    def person_left(self, person_id: str, *, evidence_id: str, t_ms=None) -> int:
        e = self.entity(person_id)
        if e.kind != "person":
            raise ValueError(f"{person_id} is not a person")
        self.entities[person_id] = replace(e, presence="left")
        stale = self._stale_relations(person_id)
        return self._log("person_left", t_ms, evidence_id, id=person_id, relations_marked_stale=stale)

    def seat_reoccupied(self, track_id: str, zone: str, *, evidence_id: str, candidates=(), t_ms=None) -> int:
        """Someone now sits where a remembered person sat. A new unconfirmed track, not an identity."""
        previous = sorted(e.id for e in self.entities.values() if e.kind == "person" and e.id != track_id
                          and e.last_observation and e.last_observation.zone == zone)
        self.add_entity(track_id, "person", identity_status="ambiguous" if candidates else "unconfirmed",
                        candidates=candidates, t_ms=t_ms, evidence_id=evidence_id)
        return self._log("seat_reoccupied", t_ms, evidence_id, track=track_id, zone=zone,
                         previous_occupants=previous, identity_transferred=False)

    def identity_ambiguous(self, track_id: str, candidates, *, evidence_id: str, t_ms=None) -> int:
        """A face/identity match that stays ambiguous: record the candidates, assert none of them."""
        return self.add_entity(track_id, "person", identity_status="ambiguous", candidates=candidates,
                               t_ms=t_ms, evidence_id=evidence_id)

    def invalidate_alignment(self, reason: str, *, evidence_id=None, t_ms=None) -> int:
        """Base or camera moved, calibration changed, or alignment was lost.

        A new frame version starts invalid. Names, relations and affordances are
        untouched; every earlier bearing now belongs to an older frame.
        """
        self.frame = replace(self.frame, version=self.frame.version + 1, alignment="invalid", reason=reason)
        return self._log("invalidate_alignment", t_ms, evidence_id, reason=reason, frame_version=self.frame.version)

    def relocalize(self, *, evidence_id=None, t_ms=None, reason: str = "relocalized") -> int:
        """A new, valid frame version. Old bearings stay tagged with their older frame."""
        self.frame = replace(self.frame, version=self.frame.version + 1, alignment="valid", reason=reason)
        return self._log("relocalize", t_ms, evidence_id, reason=reason, frame_version=self.frame.version)

    # ---- freshness and retrieval -------------------------------------------------------
    def freshness(self, e: Entity, now_ms: float, freshness_ms: float = FRESHNESS_MS) -> str:
        """``fresh`` or the first reason the location is not a current fact."""
        obs = e.last_observation
        if obs is None:
            return "never_observed"
        if e.presence in ("absent", "left"):
            return e.presence
        if obs.session != self.session:
            return "previous_session"
        if self.frame.alignment != "valid":
            return f"alignment_{self.frame.alignment}"
        if obs.frame_version != self.frame.version:
            return "older_frame"
        if not obs.geometry_trusted:
            return "geometry_untrusted"
        age = now_ms - obs.seen_ms
        return "fresh" if 0 <= age <= freshness_ms else "stale"

    def _simple(self, text: str) -> tuple[list[str], str]:
        """Exact name, id, superseded name, then category/kind. ``text`` is already normalized."""
        if not text:
            return [], "none"
        found = [e.id for e in self.entities.values()
                 if any(a.status == "active" and _norm(a.text) == text for a in e.aliases)]
        if found:
            return found, "alias"
        found = [e.id for e in self.entities.values() if text in (e.id, e.id.replace("_", " "))]
        if found:
            return found, "id"
        found = [e.id for e in self.entities.values()
                 if any(a.status == "superseded" and _norm(a.text) == text for a in e.aliases)]
        if found:
            return found, "superseded_alias"
        found = [e.id for e in self.entities.values() if text in (e.category, e.kind)
                 and e.presence not in ("absent", "left")]
        return found, "category" if found else "none"

    def _deictic(self, current: dict, head: str) -> tuple[list[str], str]:
        pointing = current.get("pointing")
        if pointing in self.entities and head in _GENERIC | {self.entities[pointing].category}:
            return [pointing], "pointing"
        ids: list[str] = []
        for mention in current.get("prior_mentions") or ():
            for found in self._simple(_norm(mention))[0]:
                if found not in ids:
                    ids.append(found)
        return ids, "prior_mention" if ids else "none"

    def _relational(self, head: str, pred: str, obj: str) -> tuple[list[str], str]:
        zone = next((z for z, label in self.zones.items() if obj in (z, z.replace("_", " "), _norm(label))), None)
        if zone is not None and pred in ("at", "on"):
            ids = [e.id for e in self.entities.values() if e.last_observation and e.last_observation.zone == zone
                   and e.presence not in ("absent", "left")]
            match = "zone"
        else:
            anchors, _ = self._simple(obj)
            predicate = _PREDICATES.get(pred)
            if len(anchors) != 1 or predicate is None:
                return [], "none"
            anchor, live, stale = anchors[0], [], []
            for r in self.relations:
                hit = (r.subject if r.predicate == predicate and r.object == anchor else
                       r.object if r.predicate == _INVERSE[predicate] and r.subject == anchor else None)
                if hit is not None and hit not in live + stale:
                    (stale if r.status == "stale" else live).append(hit)
            ids, match = (live, "relation") if live else (stale, "stale_relation")
        if head not in _ANY:
            ids = [i for i in ids if head in (self.entities[i].category, self.entities[i].kind)]
        return ids, match if ids else "none"

    def resolve(self, query: str, current: dict | None = None) -> tuple[list[str], str]:
        current = current or {}
        words = _WORD.findall(query.lower())
        text = _norm(query)
        if not text or (words and words[0] in _DEICTIC and text in _GENERIC):  # "it", "this person"
            return self._deictic(current, text)
        if words and words[0] in _DEICTIC:  # "that mug": pointing first, then the category
            ids, match = self._deictic({"pointing": current.get("pointing")}, text)
            if ids:
                return ids, match
        ids, match = self._simple(text)
        if ids:
            return ids, match
        m = _RELATION.match(text)
        if m:
            return self._relational(_norm(m["head"]), m["pred"], _norm(m["obj"]))
        return [], "none"

    def _candidate(self, e: Entity, now_ms: float, freshness_ms: float) -> dict:
        obs, name = e.last_observation, e.name()
        status = self.freshness(e, now_ms, freshness_ms)
        location = None if obs is None else {
            "status": status, "zone": obs.zone, "bearing_deg": obs.bearing_deg,
            "bearing_uncertainty_deg": obs.bearing_uncertainty_deg, "depth_m": obs.depth_m,
            "frame_version": obs.frame_version, "evidence_id": obs.evidence_id,
            "age_ms": round(now_ms - obs.seen_ms, 1) if obs.session == self.session else None}
        relations = [r for r in self.relations if e.id in (r.subject, r.object)][-LIMITS["relations"]:]
        return {
            "id": e.id, "kind": e.kind, "category": e.category,
            "name": name.text if name else None, "name_provenance": name.provenance if name else None,
            "superseded_names": [a.text for a in e.aliases if a.status == "superseded"][-3:],
            "identity_status": e.identity_status, "identity_candidates": list(e.candidates),
            "presence": e.presence, "location": location,
            "relations": [{"subject": r.subject, "predicate": r.predicate, "object": r.object, "status": r.status,
                           "frame_version": r.frame_version, "evidence_id": r.evidence_id} for r in relations],
            "affordances": [{"name": a.name, "status": a.status, "robot_can_execute": a.robot_can_execute}
                            for a in e.affordances[-LIMITS["affordances"]:]],
            "keyframes": [{"ref": k.ref, "sha256": k.sha256, "frame_version": k.frame_version,
                           "capture_pose_known": k.capture_pose is not None}
                          for k in e.keyframes[-LIMITS["keyframes"]:]],
        }

    def hot_view(self, query: str, now_ms: float, *, current: dict | None = None, intent: str = "look",
                 freshness_ms: float = FRESHNESS_MS) -> HotView:
        """Bounded retrieval: candidates, freshness and the only safe spatial action.

        ``current`` carries this moment's deictic evidence (``pointing``, ``prior_mentions``).
        ``intent`` is look, where, about, or a capability the request needs (grasp, write, ...).
        """
        ids, match = self.resolve(query, current)
        truncated = len(ids) > LIMITS["candidates"]
        ids = ids[:LIMITS["candidates"]]
        candidates = tuple(self._candidate(self.entities[i], now_ms, freshness_ms) for i in ids)
        fresh = len(ids) == 1 and candidates[0]["location"] is not None \
            and candidates[0]["location"]["status"] == "fresh"
        action, reason = self._action(ids, match, candidates, intent, fresh, now_ms, freshness_ms)
        frame = {"id": self.frame.id, "version": self.frame.version, "alignment": self.frame.alignment,
                 "reason": self.frame.reason}
        return HotView(query, intent, tuple(ids), match, len(ids) > 1 or match == "stale_relation",
                       fresh, action, reason, frame, candidates, truncated, self.version)

    def _action(self, ids, match, candidates, intent, fresh, now_ms, freshness_ms) -> tuple[str, str]:
        if intent not in INTENTS and intent not in self.capabilities:
            return "explain_limit", f"capability_missing:{intent}"
        if not ids:
            return "ask_clarify", "no_match"
        if len(ids) > 1:
            return "ask_clarify", f"ambiguous:{match}"
        if match == "stale_relation":
            return ("report_last_seen" if intent in ("where", "about") else "ask_clarify"), "relation_stale"
        c = candidates[0]
        if c["kind"] == "person" and c["identity_status"] in ("unconfirmed", "ambiguous"):
            return "ask_clarify", f"identity_{c['identity_status']}"
        if fresh:
            return "aim", "fresh"
        status = c["location"]["status"] if c["location"] else "never_observed"
        if c["kind"] == "person":
            for other in self.entities.values():
                if (c["id"] in other.candidates and other.identity_status == "ambiguous"
                        and self.freshness(other, now_ms, freshness_ms) == "fresh"):
                    return "ask_clarify", f"possible_match_in_view:{other.id}"
        if intent in ("where", "about") and c["location"] is not None:
            return "report_last_seen", status
        return "reacquire_before_aim", status

    # ---- persistence -------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"schema_version": 1, "kind": "loopy_orientation_memory", "synthetic": self.synthetic,
                "map_id": self.map_id, "frame": asdict(self.frame), "session": self.session,
                "version": self.version, "robot_capabilities": list(self.capabilities),
                "zones": [{"id": z, "label": label} for z, label in self.zones.items()],
                "entities": [asdict(e) for e in self.entities.values()],
                "relations": [asdict(r) for r in self.relations],
                "invalidation_rules": [
                    "Base/camera relocation or a calibration change invalidates spatial alignment, not aliases.",
                    "An absent or occluded object keeps identity; last seen is not a fresh occupancy claim.",
                    "A restart loads semantic memory with alignment unverified until relocalized.",
                    "Affordance status does not imply actuator capability."]}

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, source, *, t_ms=None) -> Memory:
        """Load a snapshot (ours or the kit example) as a fresh process would.

        Alignment is always ``unverified`` after a load and the session number
        advances, so no remembered observation can be fresh until relocalized
        and re-observed.
        """
        data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        f = data.get("frame") or {}
        frame = Frame(str(f.get("id", "world")), int(f.get("version", 1)), "unverified",
                      f.get("metric_calibration", "not_available"),
                      f.get("geometry_kind", "qualitative_zones_and_bearings"), "loaded_from_snapshot")
        zones = {z["id"]: z.get("label", z["id"]) for z in data.get("zones", [])}
        memory = cls(map_id=data.get("map_id", "tabletop"), frame=frame,
                     capabilities=data.get("robot_capabilities", ()), zones=zones,
                     session=int(data.get("session", 0)) + 1, version=int(data.get("version", 0)),
                     synthetic=bool(data.get("synthetic", False)))
        for raw in data.get("entities", []):
            memory.entities[raw["id"]] = _entity_from(raw)
        for r in data.get("relations", []):
            memory.relations.append(Relation(r["subject"], r["predicate"], r["object"], r.get("evidence_id"),
                                             int(r.get("frame_version", 0)), r.get("status", "observed")))
        memory._log("load", t_ms, None, source_kind=data.get("kind", "kit_example"), frame_version=frame.version,
                    alignment="unverified", session=memory.session)
        return memory


def _entity_from(raw: dict) -> Entity:
    """Our snapshot rows and the kit example's rows (text/source aliases, seen_monotonic_ms)."""
    aliases = tuple(Alias(a["text"], a.get("provenance") or (
        "user_confirmed" if "confirm" in str(a.get("source", "")) else "observed"),
        str(a.get("source", "unknown")), a.get("evidence_id"), a.get("status", "active"), int(a.get("version", 0)))
        for a in raw.get("aliases", []))
    affordances = tuple(Affordance(a["name"], a["status"], str(a.get("source", "unknown")),
                                   bool(a.get("robot_can_execute", False)), a.get("evidence_id"))
                        for a in raw.get("affordances", []))
    o, keyframes = raw.get("last_observation"), [
        Keyframe(k["ref"], k.get("sha256"), k.get("capture_pose"), int(k.get("frame_version", 0)),
                 k.get("evidence_id")) for k in raw.get("keyframes", [])]
    obs = None
    if o:
        obs = Observation(str(o["evidence_id"]), float(o.get("seen_ms", o.get("seen_monotonic_ms", 0))),
                          int(o.get("frame_version", 0)), int(o.get("session", 0)), o.get("zone"),
                          o.get("bearing_deg"), o.get("bearing_uncertainty_deg"), o.get("depth_m"),
                          bool(o.get("geometry_trusted", True)), o.get("track_id"))
        if isinstance(o.get("keyframe"), str):  # the kit example names its keyframe inline
            keyframes.append(Keyframe(o["keyframe"], None, None, obs.frame_version, obs.evidence_id))
    identity = str(raw.get("identity_status", "observed"))
    if identity not in IDENTITY:
        identity = "user_confirmed" if "confirm" in identity else "unconfirmed"
    presence = raw.get("presence") or ("present" if obs else "unknown")
    return Entity(raw["id"], raw.get("kind", "object"), raw.get("category"), aliases, affordances,
                  tuple(keyframes), obs, presence, identity, tuple(raw.get("candidates", ())))


# ---- the two arms' current evidence -----------------------------------------------------

def arm_a_state(current: dict, transcript: list[dict], now_ms: float, *, capabilities,
                freshness_ms: float = FRESHNESS_MS) -> dict:
    """Arm A: the current visible frame and recent transcript; nothing remembered.

    People appear under their anonymous track id: binding a track to a named
    person is memory, which only arm B has.
    """
    trusted = bool(current.get("pose_known", True) and current.get("geometry_trusted", True))
    seen = current.get("seen_ms", now_ms)
    visible = []
    for d in current.get("detections", ()):
        visible.append({"id": d.get("track") or d["entity"], "kind": d.get("kind", "object"),
                        "category": d.get("category"), "visible": True, "seen_ms": seen,
                        "zone": d.get("zone"), "bearing_deg": d.get("bearing_deg") if trusted else None})
    state = {"now_ms": now_ms, "freshness_limit_ms": freshness_ms, "robot_capabilities": list(capabilities),
             "pose_trusted": trusted, "entities": visible, "transcript": list(transcript),
             "pointing_observation": None, "prior_referent": None}
    pointing = current.get("pointing")
    if pointing is not None:
        shown = {d["entity"]: d.get("track") or d["entity"] for d in current.get("detections", ())}
        state.update(pointing_observation=shown.get(pointing, "unresolved"), pointed_entity=shown.get(pointing),
                     pointing_grounded=pointing in shown)
        if any(d["entity"] == pointing and d.get("kind") == "person" for d in current.get("detections", ())):
            state["current_track_id"] = shown[pointing]
    if current.get("prior_mentions"):
        state["prior_mentions"] = list(current["prior_mentions"])
    if current.get("speaker"):
        state["speaker"] = current["speaker"]
    return state


def arm_b_state(memory: Memory, current: dict, transcript: list[dict], now_ms: float, *, query: str,
                intent: str, capabilities, freshness_ms: float = FRESHNESS_MS) -> tuple[dict, HotView]:
    """Arm B: arm A's evidence plus the hot view, stated in the kit's state vocabulary."""
    state = arm_a_state(current, transcript, now_ms, capabilities=capabilities, freshness_ms=freshness_ms)
    view = memory.hot_view(query, now_ms, current=current, intent=intent, freshness_ms=freshness_ms)
    listed = {}
    for d, shown in zip(current.get("detections", ()), state["entities"], strict=True):
        e = memory.entities.get(d["entity"])
        row = dict(shown, id=d["entity"])
        if e is not None:
            name = e.name()
            if name:
                row["alias"] = name.text
            row["location_fresh"] = memory.freshness(e, now_ms, freshness_ms) == "fresh"
            if e.kind == "person":
                row["identity_status"] = e.identity_status
        listed[row["id"]] = row
    for c in view.candidates:
        if c["id"] not in listed:
            loc = c["location"] or {}
            row = {"id": c["id"], "kind": c["kind"], "category": c["category"], "visible": False,
                   "seen_ms": now_ms - loc["age_ms"] if loc.get("age_ms") is not None else None,
                   "zone": loc.get("zone"), "presence": c["presence"], "location_fresh": False}
            if c["name"]:
                row["alias"] = c["name"]
            listed[c["id"]] = row
    state["entities"] = list(listed.values())
    if state.get("pointed_entity") is not None:
        state["pointing_observation"] = state["pointed_entity"] = current["pointing"]
    if state.get("current_track_id") is not None:
        state["current_track_id"] = current["pointing"]
    state.update(alignment=memory.frame.alignment, frame_version=memory.frame.version)
    if current.get("prior_mentions"):
        ids, _ = memory._deictic({"prior_mentions": current["prior_mentions"]}, "")
        state["prior_referent"] = ids[0] if len(ids) == 1 else None
    if len(view.candidates) == 1:
        c, loc = view.candidates[0], view.candidates[0]["location"] or {}
        state.update(target_id=c["id"], current_location=loc.get("zone") if view.location_fresh else "unknown",
                     last_seen_zone=loc.get("zone"))
        if loc and loc.get("frame_version") != memory.frame.version:
            state.update(memory_frame_version=loc.get("frame_version"), current_frame_version=memory.frame.version)
        if c["kind"] == "person" and c["identity_status"] != "user_confirmed":
            state.update(current_track_id=c["id"], user_confirmed=False,
                         identity_match="ambiguous" if c["identity_status"] == "ambiguous" else "none",
                         candidate_id=(c["identity_candidates"] or [None])[0])
    state["memory"] = view.as_dict()
    return state, view
