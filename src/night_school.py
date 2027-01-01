"""Night school: when the desk goes quiet, examine the newest local model on every job, hand over
the jobs it passes, and write train.jsonl from the rest of the log.
"""

import json
import re
import subprocess
import time
from dataclasses import dataclass

from src import config, desk, llm, log

# Trained students use Ollama's built-in Qwen3.5 chat format, the same one the base model
# (qwen3.5:2b) uses, so think=False and the chat markers match what the notebook trained on.
# A student from another model family would need its own RENDERER/PARSER (or a TEMPLATE).
MODELFILE = '''FROM ./{gguf}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0
'''


@dataclass
class ExamResult:
    job: str
    n: int
    agree: int
    gold_n: int
    student_gold: int
    teacher_gold: int

    @property
    def score(self) -> float:
        return self.agree / self.n if self.n else 0.0

    @property
    def passed(self) -> bool:
        return self.n >= config.MIN_EXAM_SIZE and self.score >= config.PASS_MARK

    def truth(self) -> str:
        if not self.gold_n:
            return ""
        return (f"[vs true answers: this model {self.student_gold / self.gold_n:.0%}, "
                f"{config.BIG_MODEL} {self.teacher_gold / self.gold_n:.0%}]")


# --- New models from Kaggle ----------------------------------------------------------
def model_name_for(gguf_stem: str) -> str:
    return config.TRAINED_PREFIX + re.sub(r"[^a-z0-9._-]+", "-", gguf_stem.lower()).strip("-")


def register_new_models(conn) -> list[str]:
    """Give every new .gguf in models/ to Ollama under the name night-school-<file name>."""
    known = set(log.registered_models(conn))
    added = []
    for gguf in sorted(config.MODELS_DIR.glob("*.gguf")):
        name = model_name_for(gguf.stem)
        if name in known:
            continue
        modelfile = gguf.with_suffix(".Modelfile")
        modelfile.write_text(MODELFILE.format(gguf=gguf.name), encoding="utf-8")
        print(f"registering {gguf.name} with Ollama as {name} ...")
        subprocess.run(["ollama", "create", name, "-f", str(modelfile)], check=True, cwd=config.MODELS_DIR)
        log.register_model(conn, name, str(gguf))
        added.append(name)
    return added


def newest_model(conn) -> str:
    return log.registered_models(conn)[-1]


# --- The exam ------------------------------------------------------------------------
def examine(conn, model: str, job: str) -> ExamResult:
    rows = log.held_out_rows(conn, job)
    result = ExamResult(job, len(rows), 0, 0, 0, 0)
    if len(rows) < config.MIN_EXAM_SIZE:
        return result
    for message, teacher_answer, gold in rows:
        answer, _ = llm.ask(model, job, message)
        result.agree += desk.same_answer(job, answer, teacher_answer)
        if gold:
            result.gold_n += 1
            result.student_gold += desk.same_answer(job, answer, gold)
            result.teacher_gold += desk.same_answer(job, teacher_answer, gold)
    return result


def _line(r: ExamResult, verdict: str) -> str:
    if r.n < config.MIN_EXAM_SIZE:
        return f"  {r.job:<9}  --   only {r.n} held-out answers, needs {config.MIN_EXAM_SIZE}; {verdict}"
    return f"  {r.job:<9}{r.score:>4.0%} ({r.agree}/{r.n})  {verdict}  {r.truth()}"


def exam(conn, model: str, hand_over: bool) -> list[ExamResult]:
    """Examine `model` on every job. With hand_over, it takes each job it passes,
    unless a local owner does as well or better on the same questions."""
    print(f"exam for {model}, pass mark {config.PASS_MARK:.0%}:")
    owners = log.routing(conn)
    results = []
    for job in desk.JOBS:
        current = owners[job]
        if hand_over and current == model:
            print(f"  {job:<9}  already owns this job")
            continue
        if hand_over and log.was_handed_back(conn, job, model):
            print(f"  {job:<9}  handed back after spot checks; waits for a newer model")
            continue
        r = examine(conn, model, job)
        results.append(r)
        if r.n >= config.MIN_EXAM_SIZE:
            log.log_exam(conn, model=model, job=job, n=r.n, score=r.score,
                         gold_score=r.student_gold / r.gold_n if r.gold_n else None, passed=r.passed)
        if r.passed and hand_over:
            # The exam is scored against the teacher, so only a local owner can be compared.
            owner = examine(conn, current, job) if current != config.BIG_MODEL else None
            if owner and owner.agree >= r.agree:
                verdict = f"PASSED, but {current} got {owner.agree}/{owner.n} and keeps this job"
            else:
                log.set_owner(conn, job, model, r.score)
                verdict = f"PASSED, takes this job from {current}" + (f", which got {owner.agree}/{owner.n}" if owner else "")
        elif r.passed:
            verdict = "PASSED"
        else:
            verdict = f"stays with {current}"
        print(_line(r, verdict))
    return results


# --- The training file --------------------------------------------------------------
def write_training_file(conn) -> int:
    rows = log.training_rows(conn)
    config.TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.TRAIN_PATH, "w", encoding="utf-8") as f:
        for job, message, answer in rows:
            example = {"messages": [
                {"role": "system", "content": desk.SYSTEM_PROMPTS[job]},
                {"role": "user", "content": message},
                {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
            ]}
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(rows)


# --- Spot checks: give back jobs that slipped ---------------------------------------
def review_spot_checks(conn):
    """Hand a job back to the teacher when its local owner agrees with the teacher on fewer
    than PASS_MARK of the spot checks since it took the job."""
    local = {job: model for job, model in log.routing(conn).items() if model != config.BIG_MODEL}
    if not local:
        return
    print(f"spot checks on local jobs, pass mark {config.PASS_MARK:.0%}:")
    for job, model in local.items():
        n, agree = log.spot_check_stats(conn, job, model, log.owner_since(conn, job))
        if n < config.MIN_SPOT_CHECKS:
            print(f"  {job:<9}  {agree}/{n} agree so far, needs {config.MIN_SPOT_CHECKS} checks before judging")
        elif agree / n < config.PASS_MARK:
            log.set_owner(conn, job, config.BIG_MODEL, None)
            log.log_handback(conn, job, model)
            print(f"  {job:<9}{agree / n:>4.0%} ({agree}/{n})  SLIPPED, {model} hands this job back to {config.BIG_MODEL}")
        else:
            print(f"  {job:<9}{agree / n:>4.0%} ({agree}/{n})  {model} keeps this job")


# --- One round, and the watcher ----------------------------------------------------
def run_round(conn):
    print("desk is quiet, night school starts")
    review_spot_checks(conn)
    for name in register_new_models(conn):
        print(f"new model: {name}")
    exam(conn, newest_model(conn), hand_over=True)
    n = write_training_file(conn)
    print(f"wrote {n} examples to {config.TRAIN_PATH.name}")
    print("night school done, watching again")


def watch(conn):
    print(f"watching the desk: night school starts after {config.IDLE_SECONDS:.0f}s with no request "
          f"(Ctrl+C to stop)")
    try:
        while True:
            last = log.last_activity(conn)
            handled = float(log.get_meta(conn, "last_round_for_activity", 0))
            if last > handled and time.time() - last >= config.IDLE_SECONDS:
                run_round(conn)
                log.set_meta(conn, "last_round_for_activity", last)
            time.sleep(config.WATCH_POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nstopped watching")
