"""Separate command acceptance, writer identity and measured motion in simulation."""

from tools.dev.talk import body_evidence as body


def test_paired_latency_counts_missing_replies_and_uses_the_difference_on_each_line():
    from tools.dev.talk.live_compare import paired_delays

    pairs = [(1, 0), (3, 5), (10, 6), (5, None), (None, 1), (None, None)]
    assert paired_delays(pairs) == dict(
        both=3,
        first_only=1,
        second_only=1,
        neither=1,
        first_s=3,
        second_s=5,
        median_difference_s=-1,
        earlier=2,
        later=1,
    )
    assert paired_delays([(None, 1)])["median_difference_s"] is None


def test_resampling_keeps_lines_together_and_omits_scenes_with_no_pair():
    from tools.dev.talk.live_compare import compare_times

    def scene(*values):
        return dict(first_sound=list(enumerate(values)), measured=[], answer=[])

    reference = dict(short=scene(1), long=scene(1, 1, 1, 1), quiet=scene(None))
    trial = dict(quiet=scene(2), long=scene(0, 0, 0, 0), short=scene(4))
    values = compare_times(reference, trial)
    sound = values["first_sound"]
    assert sound["both"] == 5 and sound["second_only"] == 1 and sound["paired_scenes"] == 2
    assert sound["median_difference_s"] == -1
    assert sound["median_resampled_95_s"] == [-1, 3]
    assert values["measured"]["median_resampled_95_s"] is None
    assert compare_times(reference, dict(short=scene(4)))["first_sound"]["median_resampled_95_s"] is None


def test_comparisons_require_matching_scripts_and_the_same_requests(tmp_path):
    import pytest

    from tools.dev.talk.live_compare import compare_times, script_times

    case = tmp_path / "01-story"
    script = tmp_path / "01-story.talk"
    script.write_text("== 01 story\nash: Nod.\n")
    other = tmp_path / "failed"
    good = (case, dict(failed=False, timings=[dict(n=1, delay=0)]))
    motion = {str(case): [dict(n=1, verb="nod", measured_s=2), dict(n=2, verb="still")]}
    replies = {str(case): dict(answers=[dict(n=1, word="trombone", segment_s=3)])}

    def times():
        return script_times([good, (other, dict(failed=True))], motion, replies)

    first = times()
    with pytest.raises(ValueError, match="Multiple takes"):
        script_times([good, good], motion, replies)
    assert compare_times(first, times())["measured"]["both"] == 1
    motion[str(case)][0]["verb"] = "shake"
    replies[str(case)]["answers"] = []
    value = compare_times(first, times())
    assert value["first_sound"]["both"] == 1
    assert value["measured"]["skipped_scenes"] == value["answer"]["skipped_scenes"] == 1
    script.write_text("== 01 story\nash: Shake.\n")
    with pytest.raises(ValueError, match="matching"):
        compare_times(first, times())


async def test_a_game_can_end_in_a_real_town_without_using_the_network():
    from pathlib import Path

    from loopy.providers.outside import Outside
    from tools.dev.talk import script, world

    path = Path(script.__file__).with_name("journeys.talk")
    talks = script.talks_of(path.read_text())
    assert len(talks) == 4
    town = talks[0]
    service = Outside("", place=town.place, transport=world.pages(town.pages))
    try:
        assert (await service.whereabouts())["town"] == "Lima, Peru"
        assert (await service.whereabouts("Lisbon, Portugal"))["status"] == "kept"
        assert (await service.whereabouts())["town"] == "Lisbon, Portugal"
        assert (await service.whereabouts("Nowhere"))["status"] == "not_found"
        assert (await service.http.get("https://example.invalid/")).status_code == 404
    finally:
        await service.close()


def said(n, t, want):
    return dict(kind="said", n=n, t=t, end=t + 1, within=4, wants=[want] if want else None)


def start(t, movement, source="request", **kw):
    return dict(kind="body", phase="start", t=t, movement=movement, id=t, source=source, **kw)


def measure(rows, pose):
    results = [dict(n=r["n"], outcome="done", want=r["wants"][0]) for r in rows if r["kind"] == "said" and r["wants"]]
    return body.evidence(rows, results, pose)


def test_overlap_and_performance():
    rows = [
        said(1, 0, "move(movement=look_left)/perform"),
        said(2, 0.8, "move(movement=nod cycles=2)"),
        said(3, 1.9, None),
        start(2, "look", "performance", about="left"),
        start(2.4, "nod x2 normal normal"),
    ]
    samples = [[1.9, 0, 0, 0], [2.1, 0, 0, 3], [2.3, 0, 0, 3], [2.5, 0, 3, 3]]
    actions = measure(rows, samples)
    assert [d["measured_s"] for d in actions] == [1.1, 0.7]


def test_answer_segment_ignores_fillers_and_the_repeat_after_forgetting():
    from tools.dev.talk.voice_evidence import answer_segments, missing

    assert missing("(no answer: ReadError)") and missing("no answer: 429")
    assert not missing("No answer today.")

    def voice(t, text):
        return dict(kind="spoke", t=t, text=text)

    rows = [
        said(1, 0, None),
        voice(0.9, "Brigadier"),
        voice(2, "Mm, wait."),
        voice(3, "Brigadiers?"),
        voice(5.5, "It's Brigadier!"),
        said(2, 6, None),
        said(3, 8, None),
        voice(10, "Brigadier."),
    ]
    assert answer_segments("06-forget-that", rows) == [dict(n=1, word="brigadier", first_s=1, segment_s=4.5)]
    del rows[4]
    assert answer_segments("06-forget-that", rows)[0]["segment_s"] is None
    assert not answer_segments("04-a-secret-trombone,-and-a-guest", rows)
    hindi = [said(7, 12, None), dict(kind="spoke", t=16, text="A polka.")]
    assert answer_segments("01-a-confidence-in-Hindi", hindi)[0]["segment_s"] == 3
    pumpkin = [said(2, 6, None), voice(8, "4 candles."), said(3, 9, None)]
    assert [r["segment_s"] for r in answer_segments("03-the-harvest-pumpkin", pumpkin)] == [1, None]


def test_an_answer_can_reach_the_speaker_after_a_local_read_without_a_tool_request():
    from tools.dev.talk.voice_evidence import answer_segments

    lines = [said(3, 1, "think_back"), dict(kind="spoke", t=8, text="It's Brigadier."), said(4, 9, None)]
    events = [
        dict(kind="recalled", t=3, answer="Something else."),
        dict(kind="recalled", t=5, answer="His name is Brigadier."),
        dict(kind="call", t=9, tool="think_back"),
        dict(kind="recalled", t=10, answer="Brigadier"),
    ]
    (answer,) = answer_segments("01-lost-connection", lines, events)
    assert answer["think_back_calls"] == 0 and answer["segment_s"] == 6
    assert answer["store_returns"] == [dict(after_s=1, contains_word=False), dict(after_s=3, contains_word=True)]
    events[0] = dict(kind="call", t=3, tool="think_back")
    del lines[1]
    (answer,) = answer_segments("01-lost-connection", lines, events)
    assert answer["think_back_calls"] == 1 and answer["segment_s"] is None


def test_a_correct_but_muted_answer_never_gets_credit_on_the_speaker():
    from tools.dev.talk.voice_evidence import answer_segments

    def caption(t, words):
        return dict(t=t, way="in", event=dict(serverContent=dict(outputTranscription=dict(text=words))))

    lines = [said(7, 0, None), dict(kind="spoke", t=6, text="Right at the end."), said(8, 10, None)]
    retry = "[Invitation] Your last attempt was unheard. The book says bridge."
    wire = [
        caption(0, "bridge"),
        caption(2, "On the bri"),
        caption(2.5, "dge."),
        dict(t=3, way="out", event=dict(realtimeInput=dict(text=retry))),
        dict(t=4, way="in", event=dict(serverContent=dict(inputTranscription=dict(text="bridge")))),
        caption(5, "Right at the end."),
        caption(11, "bridge"),
    ]
    (entry,) = answer_segments("02-a-different-admiral", lines, packets=wire)
    assert entry["segment_s"] is None
    assert entry["captions"] == dict(has_word=True, replacement_s=2, before=True, after=False)
    (entry,) = answer_segments("02-a-different-admiral", lines, packets=wire[3:])
    assert not entry["captions"]["has_word"]
    packet = dict(t=2, way="in", event=dict(type="session.output_transcript.delta", delta="Bridge."))
    (entry,) = answer_segments("02-a-different-admiral", lines, packets=[packet])
    assert entry["captions"]["has_word"] and entry["segment_s"] is None


def test_an_empty_album_needs_both_a_clean_index_and_no_picture_file(tmp_path):
    from pathlib import Path

    from tools.dev.talk import live_compare, script

    saved = tmp_path / "visit.talk"
    album = Path(live_compare.__file__).with_name("album.talk")
    wait = next(scene for scene in script.talks_of(album.read_text()) if scene.name == "06 wait")
    saved.write_text(script.written(wait))
    visit = tmp_path / "visit"
    book = visit / "book"
    files = book / "album"
    files.mkdir(parents=True)
    assert not live_compare.album_after(visit)["matches"]
    (book / "book.json").write_text("{}")
    assert live_compare.album_after(visit)["matches"]
    picture = files / "made-up.jpg"
    picture.write_bytes(b"test")
    assert live_compare.album_after(visit)["unlisted"] == 1
    (book / "album.json").write_text('{"m-1":{"file":"made-up.jpg"}}')
    assert not live_compare.album_after(visit)["matches"]
    picture.unlink()
    assert live_compare.album_after(visit)["missing"] == 1
    saved.write_text(script.written(wait).replace("Forget that picture", "Keep that picture"))
    assert live_compare.album_after(visit) is None


def test_a_completed_script_can_still_miss_its_interruption_cue(tmp_path):
    import json

    import numpy as np

    from tools.dev.talk import live_compare, voices

    (tmp_path / "about.json").write_text(json.dumps(dict(failed=False, seconds=45, cost={})))
    (tmp_path / "events.jsonl").write_text(json.dumps(dict(kind="gave up", t=44.5, what="speaks  6.0")))
    (tmp_path / "wire.jsonl").write_text("")
    (tmp_path / "outcomes.json").write_text("[]")
    voices.write(tmp_path / "loopy.wav", np.zeros(voices.RATE), voices.RATE)
    take = live_compare.measurements(tmp_path)
    assert take["waits_expired"] == [dict(t=44.5, cue="speaks 6.0")]
    totals = live_compare.summary([take])
    assert totals["complete"] == 1 and totals["waits_expired"] == {"speaks 6.0": 1}


def test_the_simulator_does_not_hang_up_while_the_last_lookup_is_being_answered():
    import time
    from types import SimpleNamespace

    from tools.dev.talk.session import Conversation

    now = time.monotonic()
    rows = [said(1, 1, None), dict(kind="call", tool="think_back", t=5)]
    notes = SimpleNamespace(rows=rows, zero=now - 10)
    air = SimpleNamespace(loud_until=now - 10)
    turn = Conversation(SimpleNamespace(sources=[]), notes, None, air, None)
    turn.ended = now - 8
    assert turn.answered()
    assert not turn.answered(final=True)
    rows.append(dict(kind="answer", tool="think_back", t=9.53))
    air.loud_until = now - 3  # a lead-in before the result
    assert not turn.answered(final=True)
    air.loud_until = now
    assert turn.answered(final=True)
    air.loud_until = now - 10
    turn.ended = now - 13
    assert turn.answered(final=True)
    turn.ended = now - 8
    rows.append(said(2, 11, None))
    assert turn.answered(final=True)
    rows.append(dict(kind="answer", t=13, tool="move"))
    assert turn.answered(final=True)


def test_an_unanswered_final_question_gets_time_even_without_a_native_call():
    import time
    from types import SimpleNamespace

    from tools.dev.talk.session import Conversation

    now = time.monotonic()
    question = dict(said(1, 1, None), text="What did I spot last time?", to="")
    rows = [question, dict(kind="heard", t=7.8, text=question["text"])]
    notes = SimpleNamespace(rows=rows, zero=now - 10)
    air = SimpleNamespace(loud_until=now - 10)
    turn = Conversation(SimpleNamespace(sources=[]), notes, None, air, None)
    turn.ended = now - 8
    assert turn.answered()  # the following visitor can still interrupt
    assert not turn.answered(final=True)
    question.update(to="another")
    assert turn.answered(final=True)
    question.update(to="loopy")
    air.loud_until = now - 1
    assert turn.answered(final=True)
    air.loud_until = now - 10
    turn.ended = now - 13
    assert turn.answered(final=True)


def test_saying_the_new_city_is_independent_of_saving_it():
    import json

    from tools.dev.talk.voice_evidence import answer_segments, journey

    script = [said(n, n * 10, None) for n in range(1, 6)]
    lines = script + [dict(kind="spoke", t=54, text="We're in Lisbon.")]
    where = dict(about="whereabouts", status="found", town="Paris, France")
    pending = dict(about="whereabouts", status="pending", accepted=True, town="Lisbon, Portugal")

    def commentary(t, result, kind="response_opportunity"):
        value = json.dumps(dict(kind=kind, content=result))
        return dict(way="out", t=t, event=dict(type="session.commentary.append", content=value))

    packets = [
        commentary(32, where),
        commentary(42, pending),
        commentary(43, dict(pending, status="kept"), "local_observation"),
    ]
    scene = "02-the-spaceship"
    assert answer_segments(scene, lines)[1]["segment_s"] == 3
    found, change = journey(scene, lines, packets)
    assert found["receipts"] == [dict(after_s=1, status="found", matches=True)]
    assert change == dict(n=4, expected="kept", receipts=[])
    packets.append(commentary(45, dict(pending, status="kept")))
    assert list(journey(scene, lines, packets))[-1]["receipts"] == [dict(after_s=4, status="kept", matches=True)]


def test_nonblocking_gemini_map_counts_the_later_invitation_only():
    import json

    from tools.dev.talk.voice_evidence import journey

    def text(t, value, way="out"):
        return dict(way=way, t=t, event=dict(realtimeInput=dict(text=value)))

    town = dict(about="whereabouts", status="kept", town="Lima, Peru")
    words = json.dumps(dict(kind="response_opportunity", content=town))
    lines = [said(n, n * 10, None) for n in range(1, 6)]
    packets = [
        text(16, "Visitor said [Invitation] " + words),
        text(24, "[Local observation] " + words),
        text(32, "[Invitation] Do you know?"),
        text(42, "[Invitation] " + words, "in"),
        text(43, "[Invitation] " + words.replace("kept", "pending")),
        text(44, "[Invitation] " + words),
    ]
    lookup, change = journey("03-The-balloon", lines, packets)
    assert not lookup["receipts"]
    assert change["receipts"] == [dict(after_s=3, status="kept", matches=True)]


def test_a_pretend_location_wrong_town_or_withdrawn_result_is_visible():
    from tools.dev.talk.voice_evidence import journey

    def event(t, town, status="kept", accepted=True):
        result = dict(town=town, status=status, accepted=accepted)
        call = dict(name="whereabouts", response=dict(result=result))
        return dict(way="out", t=t, event=dict(toolResponse=dict(functionResponses=[call])))

    lines = [said(n, n * 10, None) for n in range(1, 6)]
    packets = [
        event(22, "Lima, Peru"),
        dict(event(32, "Lisbon, Portugal", "found"), way="in"),
        event(33, "Lima, Peru", "found"),
        event(41, "Lima, Peru", "pending"),
        event(42, "Lima, Peru", "withdrawn", False),
        event(43, "Lisbon, Portugal"),
        event(44, "Lima, Peru"),
    ]
    game, lookup, correction = journey("03-the-balloon", lines, packets)
    assert game["expected"] is None and not game["receipts"][0]["matches"]
    assert lookup["receipts"] == [dict(after_s=2, status="found", matches=False)]
    assert [r["matches"] for r in correction["receipts"]] == [False, False, True]


def test_wrong_way_stale_pose_no_pose_and_interruption():
    rows = [said(1, 0, "move(movement=look_right)"), start(1.2, "look_right")]
    for pose in ([], [[0, 0, 0, 0], [1.3, 0, 0, -4]], [[1.1, 0, 0, 0], [1.3, 0, 0, 4]]):
        assert body.summary(measure(rows, pose))["done_unverified"] == 1
    samples = [[1.1, 0, 0, 0], [1.3, 0, 0, -4]]
    assert body.summary(measure(rows + [start(1.25, "nod")], samples))["measured"] == 0
    for replacement in ("still", "move(movement=look_left)"):
        assert body.summary(measure(rows + [said(2, 1.1, replacement)], samples))["starts"] == 0


def test_a_correct_start_does_not_hide_a_contradictory_second_command():
    rows = [
        said(1, 0, "move(movement=look_left degrees=30)"),
        start(1.2, "look_left"),
        start(1.6, "look_right"),
        start(1.9, "look_right", "autonomous"),
        said(2, 2, "move(movement=look_right)"),
        start(3.1, "look", "performance", about="right"),
    ]
    trace = [[1.1, 0, 0, 0], [1.3, 0, 0, 5], [3, 0, 0, 5], [3.2, 0, 0, 1]]
    results = measure(rows, trace)
    assert [r["opposite_s"] for r in results] == [[0.6], []]
    counts = body.summary(results)
    assert counts["measured"] == 2 and counts["opposite_starts"] == 1 and not counts["extra_starts"]


def test_looking_right_and_tilting_right_are_two_distinct_writer_starts():
    rows = [
        said(1, 0, "move(movement=tilt_right)/perform"),
        start(0.7, "look_left"),
        start(1.1, "look_right", "autonomous"),
        start(1.2, "look_right"),
        start(1.6, "tilt_right"),
        said(2, 2, "move(movement=look_right)"),
        start(3.2, "look_right"),
    ]
    details = measure(rows, [])
    assert [r["other_axis_s"] for r in details] == [[0.2], []]
    assert body.summary(details)["other_axis_starts"] == 1
    assert not body.summary(details)["extra_starts"]


def test_only_real_restarts_count_twice_and_dance_can_translate():
    rows = [
        said(1, 0, "dance/perform"),
        start(1.2, "groove", "autonomous"),
        start(1.3, "groove", "performance"),
        start(1.6, "groove", "performance"),
        said(2, 2, "dance/perform"),
        start(3.1, "headbang", "performance"),
    ]
    pose = [[1.2] + [0] * 9, [1.4] + [0] * 6 + [0.003, 0, 0], [3] + [0] * 9, [3.3, 3] + [0] * 8]
    results = measure(rows, pose)
    assert [r["extra_starts"] for r in results] == [1, 0]
    assert [r["measured_s"] for r in results] == [0.4, 0.3]
    assert measure(rows, [r[:7] for r in pose])[0]["measured_s"] is None


def test_stop_needs_a_full_window_and_distinguishes_rest():
    stop = said(1, 2, "still")
    results = [dict(n=1, want="still", outcome="done")]
    rows = [start(1, "groove"), stop]
    pose = [[t / 10, 0, min(34, t), 0, 0] for t in range(60)]
    (record,) = body.stops(rows, results, pose)
    assert record["active"] == ["dance"] and record["moving"]
    assert 0.1 <= record["still_s"] <= 0.5
    for shortened in (pose[:36], pose[:34] + pose[50:], []):
        assert body.stops(rows, results, shortened)[0]["still_s"] is None
    assert body.stops(rows + [said(2, 4, None)], results, pose)[0]["still_s"] is None
    resting = [[t / 10, 0, 0, 0, 0] for t in range(60)]
    audit = body.summary(body.stops([stop], results, resting))
    assert audit["still_on_time"] == 1 and audit["active_at_stop"] == audit["stopped_moving"] == 0


def test_a_fresh_request_ends_the_previous_count_and_a_hold_is_not_a_restart():
    rows = [
        said(1, 0, "move(movement=tilt_left)"),
        start(1.2, "tilt_left"),
        said(2, 2, "perform/move"),
        start(3.2, "tilt_left"),
    ]
    assert measure(rows, [])[0]["extra_starts"] == 0
    rows.extend([said(3, 4, "still"), start(5.1, "freeze"), start(6, "nod")])
    (result,) = body.stops(rows, [dict(n=3, want="still", outcome="done")], [])
    assert result["holds"] == ["freeze"]
    assert result["restarted"] == ["nod"]


def test_local_receipt_waits_for_a_matching_writer():
    from types import SimpleNamespace

    from tools.dev.talk.session import Conversation

    question = said(1, 1, "dance/perform")
    rows = [question, start(2.4, "nod"), start(2.5, "groove", "autonomous")]
    convo = SimpleNamespace(notes=SimpleNamespace(rows=rows))
    rows.append(dict(kind="answer", t=2.8, tool="dance", output={"status": "already_handled", "accepted": False}))
    assert Conversation.moment(convo, "called", "dance") is None
    rows.append(start(2.9, "groove", "performance"))
    assert Conversation.moment(convo, "called", "dance") == 2.8
    assert Conversation.moment(convo, "called", "move") is None
    rows.append(said(2, 3, "dance/perform"))
    assert Conversation.moment(convo, "called", "dance") is None


def test_blind_review_pairs_by_scene_and_prefers_what_was_audible(tmp_path):
    import json

    from tools.dev.talk import live_compare, voice_evidence

    for name in "acb":
        folder = tmp_path / name
        folder.mkdir()
        (folder / "about.json").write_text(json.dumps({"name": "hello" if name == "b" else "bye"}))
    [(a, first, _), (b, second, _), (c, third, _)] = live_compare.paired(tmp_path.iterdir())
    assert a == "01-1" and b == "01-2" and c == "02-1" and first == second != third
    rows = [dict(kind="said", t=1, n=1, text="Hey."), dict(kind="spoke", t=4, text="You missed this.")]
    assert voice_evidence.dialogue(folder, rows) == ("captions", rows)
    (folder / "witness.json").write_text(json.dumps({"loopy": [dict(t=2, text="Hello.")]}))
    source, lines = voice_evidence.dialogue(folder, rows)
    assert source == "speaker" and [row["text"] for row in lines] == ["Hey.", "Hello."]


def test_listening_page_uses_relative_times_and_plain_text(tmp_path):
    import json

    from tools.dev.talk import live_compare

    words = "हाँ </script><b>hello</b>"
    (tmp_path / "about.json").write_text(json.dumps(dict(model="live", voice="Kore")))
    rows = [dict(t=2.122, kind="said", who="ash", text=words), dict(t=4.0, kind="said", who="coral", text="Hi")]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "witness.json").write_text(json.dumps(dict(loopy=[dict(t=3.55, text="(no answer: error)")])))
    take = live_compare.take(tmp_path, "01-1")
    assert take["lines"] == [
        [2.12, "Visitor 1", words],
        [3.55, "Loopy", "[Transcription unavailable]"],
        [4.0, "Visitor 2", "Hi"],
    ]
    page = live_compare.listening_page({words: [take]})
    assert words not in page and "<!--TAKES-->" not in page
    data = page.split('id="takes">', 1)[-1].split("</script>", 1)[0]
    assert json.loads(data)[words][0] == take


def test_voice_evidence_distinguishes_replies_directions_and_jokes():
    from tools.dev.talk.voice_evidence import matches

    notes = """JOKES I'VE GOT TODAY
- The wall is on the house.
HOW I SOUND
Just awake:
- a kindness: Take the question seriously and tell them so.
Your body acts on its own."""
    lines = [
        said(1, 0, None),
        dict(kind="spoke", t=2, text="Take the question seriously and tell them so!"),
        said(2, 4, None),
        dict(kind="spoke", t=7, text="The wall is on the house."),
        dict(kind="spoke", t=9, text="Take the question seriously and tell me."),
        dict(kind="spoke", t=11, text="Your body acts."),
    ]
    a, b, c, d = matches(notes, lines)
    assert a["from_line"] == "direction" and a["words"] == 8
    assert b["from_line"] == "joke" and b["words"] == 6
    assert c["from_line"] == "direction" and c["words"] == 6
    assert d["source"] == "earlier_reply" and d["from_line"] == 1 and d["n"] == 2


def test_a_short_quote_from_a_voice_example_is_only_evidence_if_that_example_was_selected():
    from tools.dev.talk.voice_evidence import matches, voice_samples

    sample = "No bells on me. I'm not a bicycle."
    replies = [dict(kind="spoke", t=3, text="No bells on me. You called it Nutmeg!")]
    assert not matches(sample, replies)
    assert list(voice_samples(sample, replies)) == [dict(t=3, phrase="no bells on me")]
    assert not list(voice_samples("No bells on me.", replies))
    assert not list(voice_samples(sample, [dict(t=5, text="No bells on my new canoe.")]))
    assert (
        matches('{"voice_examples": ["' + sample + '"]}', [dict(kind="spoke", t=1, text=sample)])[0]["from_line"]
        == "voice_example"
    )


def test_active_output_levels_keep_the_silences_out():
    import numpy as np

    from tools.dev.talk.voice_evidence import levels

    assert levels(np.zeros(0), 16000)["active_dbfs"] is None
    block = np.repeat([0.5, -0.5, 0, 0.001], 320)
    meter = levels(block, 16000)
    assert meter["active_s"] == 0.04 and meter["active_dbfs"] == -6.02 and meter["peak"] == 0.5
    assert levels(np.array([1.0, -1.0, 0.0]), 16000)["full_scale"] == 2


async def test_a_stalled_direct_reply_keeps_the_pcm_boundaries_separate_from_its_caption():
    from unittest.mock import AsyncMock

    import numpy as np

    from loopy.providers.live1 import Live1Peer, media
    from tools.dev.talk.live1_format import line

    peer = Live1Peer("unused", "unused")
    peer.send = AsyncMock()
    audio = media("audio", "audio/pcm;rate=24000", b"\x01\x00" * 480)["realtimeInput"]["audio"]
    peer.recv = AsyncMock(
        side_effect=[
            {"voiceActivity": {"type": "ACTIVITY_START"}},
            {"voiceActivity": {"type": "ACTIVITY_END"}},
            {"serverContent": {"modelTurn": {"parts": [{"inlineData": audio}]}}},
            {"serverContent": {"outputTranscription": {"text": "I am."}}},
            {"serverContent": {"modelTurn": {"parts": [{"inlineData": audio}, {"inlineData": audio}]}}},
            TimeoutError(),
        ]
    )
    result = await line(peer, np.zeros(800), "MINIMAL")
    assert result["output"] == "I am." and not result["complete"]
    trace = result["timeout"]
    assert not trace["active"] and trace["end_markers"] == []
    assert [(r["samples"], r["characters"]) for r in trace["output"]] == [(480, 0), (0, 5), (960, 0)]
    assert trace["output"][0]["at"] == result["first"]
    assert sum(r["samples"] for r in trace["output"]) * 2 == len(peer.pcm)


def test_prompt_layout_only_changes_the_separators():
    import re
    from html import unescape
    from xml.etree import ElementTree

    from tools.dev.talk.live1_format import FORMATS, options

    contents, configs = [], []
    for mode in FORMATS:
        config = options(42, mode)
        parts = config.pop("systemInstruction")["parts"]
        assert len(parts) == (6 if mode == "parts" else 1)
        prompt = "\n".join(p["text"] for p in parts)
        if mode == "xml":
            root = ElementTree.fromstring(prompt)
            assert len(root.findall("Examples/example/Visitor")) == 4
            prompt = unescape(re.sub(r"</\w+>|<Instructions>", "", prompt))
        contents.append(re.findall(r"\w+", prompt.lower()))
        configs.append(config)
    assert all(c == contents[0] for c in contents)
    assert all(c == configs[0] for c in configs)


def test_fictional_channel_comparison_preserves_the_same_facts_and_original_preamble():
    from tools.dev.talk.live1_format import channel

    parts = [{"text": "Persona"}, {"text": "Speaking"}]
    setup = {"systemInstruction": {"parts": list(parts)}}
    for mode, role in (("credits", "user"), ("model", "model")):
        message = channel(setup, mode, "Fact")["clientContent"]
        assert message == {"turns": [{"role": role, "parts": [{"text": "Fact"}]}], "turnComplete": False}
    for word in ("First", "Second"):
        update = channel(setup, "preamble", word)["contextUpdate"]
        assert update == {"systemInstruction": {"parts": [*parts, {"text": word}]}}
    assert setup["systemInstruction"]["parts"] == parts


def test_reference_experiment_uses_only_captions_and_leaves_new_details_alone():
    from loopy.providers.live1_turns import story_actions, story_verbs
    from tools.dev.talk.live1_format import expanded_actions, mirrored_actions

    earlier = ("marked it yellow", "drew the gate")
    change = "Sorry, I marked it and you drew it."
    current = story_actions(change, story_verbs(earlier))
    assert expanded_actions(change, current, earlier) == earlier[::-1]
    assert expanded_actions(change, current, None) == current
    assert expanded_actions("We have a new story.", current, earlier) == current
    new = ("drew it red", "marked it blue")
    assert expanded_actions("Sorry.", new, earlier) == new
    for name, lines in mirrored_actions():
        if name.removesuffix("x") in {"castle", "comet", "tower", "beans", "cake"}:
            original = story_actions(lines[0][2])
            update = story_actions(lines[3][2], story_verbs(original))
            assert expanded_actions(lines[3][2], update, original) == original[::-1]


def test_action_notes_follow_the_actual_words_including_the_change():
    from loopy.providers.live1_turns import story_actions, story_note, story_verbs
    from tools.dev.talk.live1_format import FRESH, HANDS, action_note, scenes

    for _, lines in scenes(HANDS | FRESH):
        assert len(lines) == 5
        previous = None
        for index, (_, _, words) in enumerate(lines, 1):
            assert action_note(words, "unaided") is None
            pair = story_actions(words, previous)
            assert bool(pair) == (index in (1, 4))
            if pair:
                previous = story_verbs(pair)
                assert action_note(words, "credits") == "[Local observation] " + story_note(pair)
            for form in ("labelled", "credits", "first_person"):
                assert bool(action_note(words, form)) == (index in (1, 4))
    first = "I sorted the mail and you checked the stamps."
    assert '"Loopy": "checked the stamps"' in action_note(first, "labelled")
    assert '"sorted the mail": "Visitor"' in action_note(first, "credits")
    assert '"I checked the stamps. You sorted the mail."' in action_note(first, "first_person")
    assert action_note("You sorted the mail and you checked the stamps.", "labelled") is None
    assert action_note("I sorted the mail and you checked the stamps?", "labelled") is None


def test_matched_story_controls_change_only_the_two_actors():
    import json

    from loopy.prompts.live1 import CORRECTION, MAKE_BELIEVE
    from tools.dev.talk.live1_format import (
        FRESH,
        HANDS,
        action_note,
        mirrored_actions,
        options,
    )

    study = dict(mirrored_actions())
    assert len(study) == 16
    extra = dict(mirrored_actions(new=True))
    assert len(extra) == 8
    study.update(extra)
    for name in [*HANDS, *FRESH, "poster", "tent", "jewel", "ferry"]:
        for i, (a, b) in enumerate(zip(study[name], study[name + "x"], strict=True), 1):
            assert (a == b) == (i not in (1, 4))
            if a != b:
                assert a[:2] == b[:2]
                assert action_note(a[2], "equal") == action_note(a[2], "credits")
                original, mirrored = (json.loads(action_note(c[2], "credits").split("\n")[-1]) for c in (a, b))
                assert original.keys() == mirrored.keys()
                assert all(original[k] != mirrored[k] for k in original)
    data = options(0, "play")
    parts = data["systemInstruction"]["parts"]
    assert sum(MAKE_BELIEVE in p["text"] for p in parts) == 1
    assert sum(CORRECTION in p["text"] for p in parts) == 1
    for part in parts:
        part["text"] = part["text"].replace(CORRECTION + "\n", "")
    assert data == options(0, "without_correction")
    for part in parts:
        part["text"] = part["text"].replace(MAKE_BELIEVE + "\n", "")
    assert data == options(0, "without_make_believe")
    assert not any(MAKE_BELIEVE in p["text"] for p in parts)


def test_location_example_changes_no_audio_or_tools():
    from loopy.prompts.live1 import LOCATION_EXAMPLES
    from tools.dev.talk.live1_format import journeys, options

    tests = dict(journeys())
    assert len(tests) == 8
    for key, clips in tests.items():
        other = tests[key.removesuffix("x")]
        assert clips[1:] == other[1:] and clips[0][:2] == other[0][:2]
        assert (clips[0] != other[0]) == key.endswith("x")
    data = options(0, "play")
    for part in data["systemInstruction"]["parts"]:
        part["text"] = part["text"].replace(LOCATION_EXAMPLES, "")
    assert data == options(0, "rules")


def test_map_results_change_only_the_lookup_contract():
    from loopy.providers.gpt_tools import WHEREABOUTS
    from tools.dev.talk.live1_format import mock_town, options

    data = options(0, "inline_map")
    declaration = next(t for g in data["tools"] for t in g["functionDeclarations"] if t["name"] == "whereabouts")
    assert declaration["behavior"] == "BLOCKING"
    declaration.update(behavior="NON_BLOCKING", description=WHEREABOUTS)
    assert data == options(0, "async_map")
    assert mock_town({})["town"] == "Lima, Peru"
    assert mock_town({"town": "Lisboa, Portugal"}) == mock_town({"town": "Lisbon"})
    assert mock_town({"town": "London"}) == {"status": "not_found"}


def test_role_information_follows_the_event_and_changes_both_players():
    from loopy.providers.live1_turns import game_note, game_parts
    from tools.dev.talk.live1_format import CAST, LABELS, assignment, options, scenes

    for game, lines in scenes(CAST):
        assert len(lines) == 5
        previous = None
        for turn, (_, _, text) in enumerate(lines, 1):
            roles = game_parts(text, previous)
            assert (("[Local observation] " + game_note(roles)) if roles else None) == assignment(game, turn, "json")
            previous = roles or previous
        assert "Loopy" not in str(assignment(game, 1, "unaided"))
        for mode in LABELS:
            assert all(assignment(game, turn, mode) is None for turn in (2, 3, 5))
        loopy, visitor = CAST[game]
        for turn, expected in ((1, (loopy, visitor)), (4, (visitor, loopy))):
            for mode in LABELS[1:]:
                note = assignment(game, turn, mode)
                assert note.index("Loopy") < note.index(expected[0]) < note.index("Visitor") < note.index(expected[1])
    parts = options(1, "play")["systemInstruction"]["parts"]
    assert parts[0]["text"].startswith("<Persona>") and len(parts) == 6


def test_swapping_the_book_facts_preserves_all_input_audio():
    from tools.dev.talk.live1_format import brief_cases, brief_note

    clips = brief_cases()
    assert clips["robot"] == clips["visitor"] and len(clips["robot"]) == 4
    assert "Ada calls you" in brief_note("robot") and "You call Ada" in brief_note("visitor")
    assert "Ada is bringing" in brief_note("robot") and "You are bringing" in brief_note("visitor")
    assert "You made up" in brief_note("robot") and "Ada made up" in brief_note("visitor")


def test_title_trial_changes_only_the_spoken_perspective_and_never_the_test_question():
    from tools.dev.talk.live1_format import TITLES, nickname_brief, nickname_cases

    cases = dict(nickname_cases())
    for title in TITLES:
        assert cases["robot_" + title] == cases["visitor_" + title]
        for side, clause in (("visitor", "I call you"), ("robot", "You call me")):
            name = f"{side}_{title}"
            source = nickname_brief(name, "original")
            note = nickname_brief(name, "spoken")
            assert f"{clause} the {title}." in note and "?" not in note
            assert "\n".join(line for line in note.splitlines() if not line.startswith("  ")) == source
            current = nickname_brief(name, "current")
            compact = nickname_brief(name, "field")
            owner = "me (Loopy)" if side == "robot" else "you (Ada)"
            assert f"{clause} the {title}." in current and "Only if asked" in current
            assert f"the {title} → {owner}" in compact and '"' not in compact
            for version in current, compact:
                assert "\n".join(line for line in version.splitlines() if not line.startswith("  ")) == source


def test_a_missing_nickname_cue_is_never_reconstructed_from_the_case_name(monkeypatch):
    from tools.dev.talk import live1_format

    monkeypatch.setattr(live1_format, "nickname_note", lambda text, room: text)
    for mode in ("current", "field"):
        assert live1_format.nickname_brief("robot_pilot", mode) == live1_format.nickname_brief(
            "robot_pilot", "original"
        )


def test_relevance_changes_the_note_only_and_preserves_all_three_facts():
    from tools.dev.talk.live1_format import relevance_brief, relevance_cases

    visits = dict(relevance_cases())
    assert len(visits) == 8
    for name, visit in visits.items():
        side, title = name.split("_")
        assert len(visit) == 7 and visit == visits["robot_" + title]
        for mode in ("before", "quiet", "tagged"):
            facts, score = relevance_brief(name, mode)
            assert all(n.startswith("[Local observation] [YOUR MEMORY]") and "?" not in n for n in (facts, score))
            owns = "You call me" if side == "robot" else "I call you"
            assert f"{owns} the {title}." in facts and "last bend" in facts and "one all" in score
            assert ("Act on it." in facts) == (mode == "before")


def test_last_word_timing_requires_a_complete_separate_count_and_one_start():
    import numpy as np

    from tools.dev.talk.voice_evidence import paired_counts

    ask = dict(kind="said", n=1, t=0.0, end=1.0, text="Count to three, and jump when you say three.")
    answer = dict(kind="spoke", t=1.5, text="One, 2, three!")
    rows = [ask, start(2.5, "bounce", source="autonomous"), start(3.1, "startle")]
    sound = np.zeros(4 * 16000)
    for at in (1.5, 2.25, 3):
        sound[round(16000 * at) : round(16000 * at) + 4800] = 0.2
    pose = [[3.06] + [0] * 9, [3.2] + [0] * 8 + [0.004]]

    def score():
        return paired_counts(rows, [ask, answer], sound, pose)[0]

    assert score()["writer_minus_word_s"] == 0.1
    assert score()["pose_minus_word_s"] == 0.2
    rows.append(start(3.3, "bounce"))
    assert score()["writer_minus_word_s"] is None and score()["starts"] == 2
    rows.pop()
    answer["text"] = "One."
    assert score()["last_number_s"] is None
    answer["text"] = "One, two, three."
    sound[2 * 16000 :] = 0
    assert score()["last_number_s"] is None and score()["sounds"] == 1
