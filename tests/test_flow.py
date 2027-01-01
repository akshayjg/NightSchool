"""The whole loop with stand-in models, so it runs without Gemini or Ollama:
the teacher always gives the true answer; the student is right only on `extract`
until it is 'trained', after which it is also right on `intent`.
"""

import json

import pytest

from src import config, desk, llm, log, night_school
from src.main import cmd_week


@pytest.fixture
def good_jobs():
    """Which jobs each stand-in student answers correctly. Tests may change it mid-run."""
    return {config.SMALL_MODEL: {"extract"}, "night-school-round1": {"extract", "intent"}}


@pytest.fixture
def conn(tmp_path, monkeypatch, good_jobs):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "night_school.db")
    monkeypatch.setattr(config, "TRAIN_PATH", tmp_path / "train.jsonl")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir()
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-not-used")   # the stand-in teacher never calls Gemini

    truth = {(t.job, t.message): t for w in range(4) for t in desk.generate_week(w)}

    def fake_ask(model, job, message):
        gold = dict(truth[(job, message)].gold)
        if job == "leave":
            gold["reason"] = "policy"
        if llm.is_gemini(model) or job in good_jobs.get(model, set()):
            return gold, json.dumps(gold)
        wrong = {"intent": {"intent": "other"}, "priority": {"priority": "low"},
                 "leave": {"decision": "reject", "reason": "x"},
                 "extract": {"register_no": "", "course_code": "", "transaction_id": ""}}[job]
        return wrong, json.dumps(wrong)

    monkeypatch.setattr(llm, "ask", fake_ask)
    c = log.connect()
    yield c
    c.close()


def local_share(c, week):
    rows = [r for r in log.week_rows(c) if r["week"] == week]
    return sum(not llm.is_gemini(r["model"]) for r in rows) / len(rows)


def test_three_weeks(conn, monkeypatch, capsys):
    # Week 0: everything goes to Gemini.
    cmd_week(conn, 0, again=False)
    assert local_share(conn, 0) == 0

    # Quiet spell: the untrained model passes only extract.
    night_school.run_round(conn)
    assert log.routing(conn) == {"extract": config.SMALL_MODEL, "intent": config.BIG_MODEL,
                                 "priority": config.BIG_MODEL, "leave": config.BIG_MODEL}

    # Held-out rows never reach the training file.
    prompt_job = {p: j for j, p in desk.SYSTEM_PROMPTS.items()}
    exam_msgs = {(j, m) for j in desk.JOBS for m, _, _ in log.held_out_rows(conn, j)}
    train = [json.loads(l) for l in config.TRAIN_PATH.read_text(encoding="utf-8").splitlines()]
    train_msgs = {(prompt_job[ex["messages"][0]["content"]], ex["messages"][1]["content"]) for ex in train}
    assert len(exam_msgs) >= 4 * config.MIN_EXAM_SIZE
    assert train and not (exam_msgs & train_msgs)
    assert all(ex["messages"][0]["content"] in desk.SYSTEM_PROMPTS.values() for ex in train)

    # Week 1: extract runs locally, about a quarter of traffic.
    cmd_week(conn, 1, again=False)
    assert local_share(conn, 1) == 0.25

    # A trained model arrives from Kaggle; registering it with Ollama is stood in for here.
    (config.MODELS_DIR / "round1.gguf").write_bytes(b"")
    monkeypatch.setattr(night_school.subprocess, "run", lambda *a, **k: None)
    night_school.run_round(conn)
    assert log.routing(conn)["intent"] == "night-school-round1"
    assert log.routing(conn)["extract"] == config.SMALL_MODEL   # both are perfect at it, and a tie keeps the owner
    assert log.routing(conn)["leave"] == config.BIG_MODEL
    modelfile = (config.MODELS_DIR / "round1.Modelfile").read_text(encoding="utf-8")
    assert "FROM ./round1.gguf" in modelfile and "RENDERER qwen3.5" in modelfile

    # Week 2: intent + extract are local, half the traffic.
    cmd_week(conn, 2, again=False)
    assert local_share(conn, 2) == 0.5

    # The same week cannot be sent twice by accident.
    with pytest.raises(SystemExit):
        cmd_week(conn, 2, again=False)

    out = capsys.readouterr().out
    assert "PASSED, takes this job from gemini-3.5-flash-lite" in out
    assert f"PASSED, but {config.SMALL_MODEL} got" in out


def test_new_model_must_beat_a_local_owner(conn, good_jobs, capsys):
    cmd_week(conn, 0, again=False)
    night_school.run_round(conn)
    assert log.owner(conn, "extract") == config.SMALL_MODEL
    log.register_model(conn, "night-school-round1", "test")

    # The owner is now worse than the new model on the same questions, so the job moves.
    good_jobs[config.SMALL_MODEL] = set()
    night_school.run_round(conn)
    assert log.owner(conn, "extract") == "night-school-round1"
    assert f"PASSED, takes this job from {config.SMALL_MODEL}, which got 0/" in capsys.readouterr().out


def test_exam_never_asks_what_an_earlier_training_file_taught(conn):
    # The generator repeats messages across weeks, so a later held-out copy of a trained message would leak.
    cmd_week(conn, 0, again=False)
    night_school.write_training_file(conn)
    prompt_job = {p: j for j, p in desk.SYSTEM_PROMPTS.items()}
    trained = {(prompt_job[ex["messages"][0]["content"]], ex["messages"][1]["content"])
               for ex in map(json.loads, config.TRAIN_PATH.read_text(encoding="utf-8").splitlines())}
    for week in (1, 2, 3):
        cmd_week(conn, week, again=False)
    late = {(r["job"], r["message"]) for r in conn.execute("SELECT job, message FROM requests WHERE held_out = 1")}
    assert late & trained, "no repeat landed in the exam set, so this test checks nothing"
    assert not {(j, m) for j in desk.JOBS for m, _, _ in log.held_out_rows(conn, j)} & trained


def test_first_copy_decides_between_training_and_exam(conn):
    # Every 3rd good teacher answer is held out, so rows 3 and 6 are exam copies.
    for message in ["taught", "x", "taught", "y", "z", "asked", "asked"]:
        log.log_request(conn, week=None, job="priority", message=message, model=config.BIG_MODEL,
                        answer={"priority": "low"}, raw="", valid=True, problem="", gold=None, latency_ms=0)
    assert [r[0] for r in conn.execute("SELECT id FROM requests WHERE held_out = 1")] == [3, 6]
    assert [m for _, m, _ in log.training_rows(conn)] == ["taught", "x", "y", "z"]   # a later exam copy removes nothing
    assert [m for m, _, _ in log.held_out_rows(conn, "priority")] == ["asked"]


def test_slipping_job_goes_back_to_the_teacher(conn, good_jobs, capsys):
    cmd_week(conn, 0, again=False)
    night_school.run_round(conn)
    assert log.owner(conn, "extract") == config.SMALL_MODEL

    # The local model starts getting extract wrong on live traffic.
    good_jobs[config.SMALL_MODEL] = set()
    cmd_week(conn, 1, again=False)
    n, agree = log.spot_check_stats(conn, "extract", config.SMALL_MODEL, 0)
    assert n == 40 // config.SPOT_CHECK_EVERY and agree == 0
    assert local_share(conn, 1) == 0.25   # spot-check teacher calls are not counted as traffic

    night_school.run_round(conn)
    assert log.owner(conn, "extract") == config.BIG_MODEL
    out = capsys.readouterr().out
    assert f"SLIPPED, {config.SMALL_MODEL} hands this job back to {config.BIG_MODEL}" in out
    assert "handed back after spot checks; waits for a newer model" in out

    # Spot checks keep the teacher's answers flowing into the exam pool for that job.
    assert len(log.held_out_rows(conn, "extract")) > 13


def test_quiet_detection(conn, monkeypatch):
    rounds = []
    monkeypatch.setattr(night_school, "run_round", lambda c: rounds.append(1))
    monkeypatch.setattr(config, "IDLE_SECONDS", 0)

    sleeps = iter([None, None, KeyboardInterrupt()])

    def fake_sleep(_):
        v = next(sleeps)
        if v:
            raise v

    monkeypatch.setattr(night_school.time, "sleep", fake_sleep)
    log.touch(conn)
    night_school.watch(conn)
    assert rounds == [1]   # one round per quiet spell, not one per poll
