"""The router: one model per job. Look up who owns the job, ask that model, check the answer, log it.

Spot checks: when a local model owns the job, every SPOT_CHECK_EVERY-th answer it gives is also
asked of the teacher. The two are compared and recorded; at the next quiet spell night school hands
the job back to the teacher if they agree less than PASS_MARK of the time. The teacher's answer is
logged too (with no week number, so it is not counted as traffic) and joins the exam and training
pools, so a job that moved to the local model keeps producing fresh teacher examples.
The person who wrote in still gets the local model's answer: a spot check is an audit, not a second opinion.
"""

import time
from dataclasses import dataclass

from src import config, desk, llm, log


@dataclass
class Result:
    job: str
    model: str
    answer: dict | None
    valid: bool
    problem: str
    latency_ms: int
    spot_checked: bool = False
    teacher_agrees: bool | None = None


def _ask_and_log(conn, model, job, message, week, gold):
    started = time.perf_counter()
    answer, raw = llm.ask(model, job, message)
    latency_ms = int((time.perf_counter() - started) * 1000)
    valid, problem = desk.validate(job, message, answer)
    log.log_request(conn, week=week, job=job, message=message, model=model, answer=answer, raw=raw,
                    valid=valid, problem=problem, gold=gold, latency_ms=latency_ms)
    return answer, valid, problem, latency_ms


def handle(conn, job: str, message: str, *, week: int | None = None, gold: dict | None = None) -> Result:
    model = log.owner(conn, job)
    log.touch(conn)   # busy from the moment a request arrives, so a slow request never looks like a quiet desk
    answer, valid, problem, latency_ms = _ask_and_log(conn, model, job, message, week, gold)
    result = Result(job, model, answer, valid, problem, latency_ms)

    if model != config.BIG_MODEL and log.local_answer_count(conn, job, model) % config.SPOT_CHECK_EVERY == 0:
        teacher_answer, teacher_valid, _, _ = _ask_and_log(conn, config.BIG_MODEL, job, message, None, gold)
        if teacher_valid:   # an invalid teacher answer can't judge anyone
            agree = desk.same_answer(job, answer, teacher_answer)
            log.log_spot_check(conn, job=job, model=model, agree=agree,
                               student_right=desk.same_answer(job, answer, gold) if gold else None,
                               teacher_right=desk.same_answer(job, teacher_answer, gold) if gold else None)
            result.spot_checked, result.teacher_agrees = True, agree
    log.touch(conn)
    return result
