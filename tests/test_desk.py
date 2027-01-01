from collections import Counter
from types import SimpleNamespace

from src import desk, llm
from src.main import cmd_sweep


def test_week_is_160_messages_40_per_job_and_repeatable():
    week = desk.generate_week(0)
    assert len(week) == 160
    assert Counter(t.job for t in week) == {j: 40 for j in desk.JOBS}
    assert [t.message for t in desk.generate_week(0)] == [t.message for t in week]
    assert [t.message for t in desk.generate_week(1)] != [t.message for t in week]


def test_every_true_answer_passes_the_checks():
    for week in range(5):
        for t in desk.generate_week(week):
            gold = dict(t.gold, reason="policy") if t.job == "leave" else t.gold
            ok, problem = desk.validate(t.job, t.message, gold)
            assert ok, (t, problem)


def test_priority_sweep_covers_every_dated_message(monkeypatch, capsys):
    sweep = {t.message: t.gold for t in desk.priority_sweep()}
    assert len(sweep) == 72
    weekly = {t.message: t.gold for w in range(60) for t in desk.generate_week(w) if t.job == "priority"}
    dated = {m: g for m, g in weekly.items() if "hall ticket" in m.lower() or "last date" in m.lower()}
    assert dated and all(sweep[m] == g for m, g in dated.items())

    # A model that always says high is right on 15 hall ticket and 6 fee messages, and each wrong one is listed.
    monkeypatch.setattr(llm, "ask", lambda *a: ({"priority": "high"}, ""))
    cmd_sweep(["stand-in"])
    out = capsys.readouterr().out
    assert "stand-in: 21/72 right" in out and out.count("wrong:") == 51


def test_teacher_note_goes_to_gemini_only(monkeypatch):
    sent = {}
    def gemini(**kw):
        sent["gemini"] = kw["config"].system_instruction
        return SimpleNamespace(text="{}")
    def local(**kw):
        sent["local"] = kw["messages"][0]["content"]
        return SimpleNamespace(message=SimpleNamespace(content="{}"))
    monkeypatch.setattr(llm, "_gemini", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=gemini)))
    monkeypatch.setattr(llm, "_throttle", lambda: None)
    monkeypatch.setattr("ollama.chat", local)
    for job in desk.JOBS:
        llm.ask("gemini-test", job, "hello")
        llm.ask("student-test", job, "hello")
        assert sent["local"] == desk.SYSTEM_PROMPTS[job]
        assert sent["gemini"] == desk.SYSTEM_PROMPTS[job] + desk.TEACHER_NOTES.get(job, "")
    assert "priority" in desk.TEACHER_NOTES


def test_all_labels_show_up():
    tickets = [t for w in range(3) for t in desk.generate_week(w)]
    assert {t.gold["intent"] for t in tickets if t.job == "intent"} == set(desk.INTENTS)
    assert {t.gold["priority"] for t in tickets if t.job == "priority"} == set(desk.PRIORITIES)
    assert {t.gold["decision"] for t in tickets if t.job == "leave"} == set(desk.DECISIONS)


MSG = "Sir, reg no 23BCA017, CS301 ka paper, UTR 512345678901, phone 9876543210."


def test_extract_checks():
    good = {"register_no": "23BCA017", "course_code": "CS301", "transaction_id": "512345678901"}
    assert desk.validate("extract", MSG, good) == (True, "")
    assert desk.validate("extract", MSG, dict(good, register_no="23BCA018"))[0] is False   # not in message
    assert desk.validate("extract", MSG, dict(good, course_code="BCA017"))[0] is False     # part of the register no
    assert desk.validate("extract", MSG, dict(good, transaction_id="9876543210"))[0] is False  # phone, not 12 digits
    assert desk.validate("extract", MSG, {"register_no": "", "course_code": "", "transaction_id": ""})[0] is True


def test_shape_checks():
    assert desk.validate("intent", "x", None)[0] is False
    assert desk.validate("intent", "x", {"intent": "library"})[0] is False
    assert desk.validate("intent", "x", {"intent": "fees", "extra": "y"})[0] is False
    assert desk.validate("leave", "x", {"decision": "approve", "reason": " "})[0] is False
    assert desk.validate("priority", "x", {"priority": "urgent"})[0] is True


def test_same_answer():
    a = {"register_no": "23bca017", "course_code": "CS301", "transaction_id": "512345678901"}
    b = {"register_no": " 23BCA017", "course_code": "CS301", "transaction_id": "512345678901"}
    assert desk.same_answer("extract", a, b)
    assert desk.same_answer("leave", {"decision": "reject", "reason": "a"}, {"decision": "reject", "reason": "b"})
    assert not desk.same_answer("intent", {"intent": "fees"}, {"intent": "exams"})
    assert not desk.same_answer("intent", None, {"intent": "exams"})


def test_policies():
    assert desk.priority_rule("safety") == "urgent"
    assert desk.priority_rule("hall_ticket", days=2) == "urgent"
    assert desk.priority_rule("hall_ticket", days=3) == "high"
    assert desk.priority_rule("fee_stuck", days=3) == "high"
    assert desk.priority_rule("fee_stuck", days=4) == "medium"
    assert desk.priority_rule("attendance_short") == "high"
    assert desk.priority_rule("certificate") == "medium"
    assert desk.priority_rule("info") == "low"
    assert desk.leave_rule("medical_cert", 3) == "approve"
    assert desk.leave_rule("medical_cert", 11) == "escalate"
    assert desk.leave_rule("od_letter", 2, during_exams=True) == "escalate"
    assert desk.leave_rule("od_letter", 10) == "approve"
    assert desk.leave_rule("od_noletter", 2) == "reject"
    assert desk.leave_rule("family_function", 3) == "reject"
