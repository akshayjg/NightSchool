"""The commands. Run from the project folder:

    uv run python -m src.main watch        terminal A: night school runs whenever the desk goes quiet
    uv run python -m src.main week 0       terminal B: send week 0's 160 messages through the router
    uv run python -m src.main chat         type your own messages
    uv run python -m src.main status       who owns each job, which models exist
    uv run python -m src.main round        run night school now, without waiting for quiet
    uv run python -m src.main exam MODEL   examine a model without handing it any jobs
    uv run python -m src.main sweep MODEL  test a model on every fixed priority message, at every day count
    uv run python -m src.main report       local share per week, as a table and a chart
"""

import argparse
import json
from collections import defaultdict

from src import config, desk, llm, log, night_school, router


def cmd_week(conn, week: int, again: bool):
    if log.week_exists(conn, week) and not again:
        raise SystemExit(f"week {week} is already in the log. Use another number, or add --again.")
    tickets = desk.generate_week(week)
    owners = log.routing(conn)
    if any(llm.is_gemini(m) for m in owners.values()):
        config.gemini_api_key()   # stop before any traffic if the key is missing
    local_jobs = [j for j, m in owners.items() if not llm.is_gemini(m)]
    print(f"week {week}: {len(tickets)} messages. Local jobs: {', '.join(local_jobs) or 'none yet'}")
    stats = defaultdict(lambda: [0, 0])   # model kind -> [handled, right]
    spots = defaultdict(lambda: [0, 0])   # job -> [spot checks, agreements]
    invalid = 0
    for i, t in enumerate(tickets, 1):
        r = router.handle(conn, t.job, t.message, week=week, gold=t.gold)
        kind = "gemini" if llm.is_gemini(r.model) else "local"
        stats[kind][0] += 1
        stats[kind][1] += desk.same_answer(t.job, r.answer, t.gold)
        invalid += not r.valid
        if r.spot_checked:
            spots[t.job][0] += 1
            spots[t.job][1] += r.teacher_agrees
        if i % 20 == 0 or i == len(tickets):
            print(f"  {i}/{len(tickets)} done")
    local, gem = stats["local"], stats["gemini"]
    print(f"\nweek {week} results:")
    print(f"  local model handled {local[0]} of {len(tickets)} ({local[0] / len(tickets):.0%}), "
          f"{local[1]} of {local[0]} right")
    print(f"  {config.BIG_MODEL} handled {gem[0]}, {gem[1]} of {gem[0]} right")
    print(f"  answers that failed the checks: {invalid}")
    for job, (n, agree) in spots.items():
        print(f"  spot checks on {job}: local model agreed with {config.BIG_MODEL} on {agree} of {n}")
    print(f"\nleave the desk quiet for {config.IDLE_SECONDS:.0f}s and night school starts in the watch terminal")


def cmd_chat(conn):
    print("type a student message (empty line to quit). Every job runs on it.")
    while True:
        message = input("\nmessage> ").strip()
        if not message:
            return
        for job in desk.JOBS:
            r = router.handle(conn, job, message)
            flag = "" if r.valid else f"  (failed check: {r.problem})"
            print(f"  {job:<9} {r.model:<28} {json.dumps(r.answer, ensure_ascii=False)}{flag}")


def cmd_status(conn):
    print("who owns each job:")
    for job, model in log.routing(conn).items():
        note = ""
        if model != config.BIG_MODEL:
            n, agree = log.spot_check_stats(conn, job, model, log.owner_since(conn, job))
            note = f"   spot checks since it took the job: {agree}/{n} agree"
        print(f"  {job:<9} {model}{note}")
    print("local models:", ", ".join(log.registered_models(conn)))
    n = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    print(f"requests logged: {n}")


def cmd_sweep(models: list[str]):
    tickets = desk.priority_sweep()
    for model in models:
        right = 0
        for t in tickets:
            answer, _ = llm.ask(model, t.job, t.message)
            ok = desk.same_answer(t.job, answer, t.gold)
            right += ok
            if not ok:
                print(f"  wrong: {t.message}  got {json.dumps(answer)}, should be {t.gold['priority']}")
        print(f"{model}: {right}/{len(tickets)} right")


def cmd_report(conn):
    per_week = defaultdict(lambda: {"total": 0, "local": 0, "local_right": 0})
    for row in log.week_rows(conn):
        w = per_week[row["week"]]
        w["total"] += 1
        if not llm.is_gemini(row["model"]):
            w["local"] += 1
            if row["gold_json"] and row["answer_json"]:
                w["local_right"] += desk.same_answer(row["job"], json.loads(row["answer_json"]),
                                                     json.loads(row["gold_json"]))
    if not per_week:
        raise SystemExit("no weeks in the log yet. Run: uv run python -m src.main week 0")
    print("requests handled by the local model:")
    for week, w in sorted(per_week.items()):
        print(f"  week {week}: {w['local'] / w['total']:>4.0%}  ({w['local_right']} of {w['local']} right)")

    history = log.exam_history(conn)
    if history:
        print("\nexams:")
        for e in history:
            print(f"  {e['model']:<28} {e['job']:<9} {e['score']:>4.0%} of {e['n']}  "
                  f"{'PASSED' if e['passed'] else ''}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    weeks = sorted(per_week)
    shares = [100 * per_week[w]["local"] / per_week[w]["total"] for w in weeks]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([str(w) for w in weeks], shares, color="#2a7ab0")
    for x, s in enumerate(shares):
        ax.text(x, s + 1.5, f"{s:.0f}%", ha="center", fontsize=8)
    ax.set_ylim(0, 108)   # room for the 100% labels
    ax.set_xlabel("week")
    ax.set_ylabel("% of requests")
    ax.set_title("Requests handled by the local model")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.REPORT_PATH, dpi=150)
    print(f"\nchart saved to {config.REPORT_PATH}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="night-school", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("watch", help="run night school whenever the desk goes quiet")
    p_week = sub.add_parser("week", help="send one simulated week of traffic")
    p_week.add_argument("n", type=int)
    p_week.add_argument("--again", action="store_true", help="allow a week number that is already logged")
    sub.add_parser("chat", help="type your own messages")
    sub.add_parser("status", help="who owns each job")
    sub.add_parser("round", help="run night school now")
    p_exam = sub.add_parser("exam", help="examine a model without handing it jobs")
    p_exam.add_argument("model")
    p_sweep = sub.add_parser("sweep", help="test models on every fixed priority message, logging nothing")
    p_sweep.add_argument("models", nargs="+", metavar="MODEL")
    sub.add_parser("report", help="local share per week, table and chart")
    args = parser.parse_args(argv)

    conn = log.connect()
    match args.cmd:
        case "watch":
            night_school.watch(conn)
        case "week":
            cmd_week(conn, args.n, args.again)
        case "chat":
            cmd_chat(conn)
        case "status":
            cmd_status(conn)
        case "round":
            night_school.run_round(conn)
        case "exam":
            night_school.exam(conn, args.model, hand_over=False)
        case "sweep":
            cmd_sweep(args.models)
        case "report":
            cmd_report(conn)


if __name__ == "__main__":
    main()
