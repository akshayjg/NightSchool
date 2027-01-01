<p align="center"><img src=".github/banner.jpg" alt="I trained my own AI. It took Gemini's job. Night School: Qwen3.5-2B, fine-tuned over 7 rounds to take over a support desk." width="100%"></p>

<p align="center"><sub>The core is drawn from the model's own weights. Each ring is one training round, and brighter marks are the parts <a href="docs/FINDINGS.md#what-training-changed-inside-the-model">training changed most</a>.</sub></p>

<p align="center">
<img alt="Student: Qwen3.5-2B" src="https://img.shields.io/badge/student-Qwen3.5--2B-f59e0b?style=flat-square">
<img alt="Teacher: Gemini" src="https://img.shields.io/badge/teacher-Gemini-6366f1?style=flat-square">
<img alt="Runs on Ollama" src="https://img.shields.io/badge/runs_on-Ollama-334155?style=flat-square">
<img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-334155?style=flat-square">
<a href="LICENSE"><img alt="Licence: PolyForm Noncommercial" src="https://img.shields.io/badge/licence-PolyForm_Noncommercial-334155?style=flat-square"></a>
</p>

<p align="center">
<a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
<a href="#what-i-learned"><b>Lessons</b></a> &nbsp;·&nbsp;
<a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
<a href="#try-it"><b>Try it</b></a> &nbsp;·&nbsp;
<a href="#using-this-in-your-own-support-system"><b>Use it in your system</b></a> &nbsp;·&nbsp;
<a href="docs/FINDINGS.md"><b>Full findings</b></a>
</p>

# Night School

**I fine-tuned a 2-billion-parameter model to take over a support desk from Gemini. It earns each job by passing an exam, and it runs on a desktop CPU.**

<table align="center">
<tr>
<td align="center" valign="top" width="25%"><h3>4 of 4</h3>jobs now handled by local models</td>
<td align="center" valign="top" width="25%"><h3>98.7%</h3>right once trained, on simulated messages</td>
<td align="center" valign="top" width="25%"><h3>7</h3>training rounds over 12 simulated weeks</td>
<td align="center" valign="top" width="25%"><h3>~2 seconds</h3>per answer on a desktop PC, no graphics card</td>
</tr>
</table>

## In simple terms

1. **Gemini teaches.** It handles the student messages first, and its answers are used to fine-tune a small model (Qwen3.5-2B, run with Ollama) for this desk's ticket work.
2. **The small model sits an exam** on messages it wasn't trained on, and takes over each job it passes.
3. **Gemini keeps an eye on it** by checking every 4th answer. If the quality slips, the job goes back.

The small model sorts tickets, sets their priority, pulls out details and decides leave requests. It doesn't write replies to students.

I built this to find out whether a small model can learn a support desk's work from a bigger one without quality dropping unnoticed. The short answer is yes on simulated messages, as long as you don't rely on the exam alone.

> [!NOTE]
> The messages and policies are made up. Nothing here comes from a real university or a real student.

## Results

I ran 12 simulated weeks of 160 messages each, with 7 rounds of training.

| Weeks | Who answered | Local answers that were right |
|---|---|---|
| 0 | Gemini only | none yet (Gemini: 158 of 160) |
| 1 to 3 | Untrained local model on 1 or 2 jobs, Gemini on the rest | 182 of 200 (91%) |
| 4 to 11 | Trained local models on all 4 jobs | 1,263 of 1,280 (98.7%) |
| 10 and 11 only | The current models | 320 of 320 |

"Right" means matching the known correct answer, not just agreeing with Gemini.

> [!IMPORTANT]
> **Read the last row with care.** The simulated weeks reuse the same message templates, and more than a third of the messages in weeks 10 and 11 were also in the training file. Counting only messages the desk had never seen before, weeks 4 to 11 come to 581 of 587 (99%). Those still follow the same templates, so none of this shows how the model would handle real students' wording.

## What I learned

1. **Passing the exam isn't enough.** One model scored 25/25 on the priority exam, then got 36/40 in the next week's messages.
2. **A newer model can be worse.** Each round fixed some gaps and sometimes opened others. A new model now has to beat the current one on the same questions.
3. **The teacher makes mistakes too.** Gemini got only 3 of 24 fee questions that mention a date right, until I gave it one extra instruction.
4. **Gaps in the training data explained most mistakes.** Adding a few examples of the missing case worked better than simply running more rounds.
5. **Different jobs can belong to different models.** The best setup uses round 4 for two jobs and round 7 for the other two.

The evidence, the mistakes and the full scores are in **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## How it works

```mermaid
flowchart TD
    M[Student message] --> R{Who owns this job?}
    R -->|Not earned yet| G[Gemini]
    R -->|Earned| L[Local model in Ollama]
    L -.->|Every 4th answer| S[Spot check: ask Gemini too]
    G --> D[(Log)]
    L --> D
    S --> D
    D -->|Desk is quiet| N[Night school]
    N --> E[Exam on held-out answers]
    E -->|Passes, and beats any local owner| H[Takes over the job]
    N --> T[Training file]
    T --> K[Train on Kaggle]
    K -->|New model| N

    classDef gemini fill:#6366f1,stroke:#4338ca,color:#ffffff
    classDef local fill:#fbbf24,stroke:#b45309,color:#1f2937
    classDef night fill:#1e2547,stroke:#818cf8,color:#ffffff
    class G,S gemini
    class L,H local
    class N,E,T,K night
```

Purple is Gemini, yellow is the local model, and dark blue is what happens while the desk is quiet.

- **Exam:** every 3rd good Gemini answer for a job is kept aside and never used for training. A model needs at least 90% on at least 10 of them. If another local model already owns the job, the new one must also get more of them right.
- **Spot checks:** once a job is local, every 4th answer is also asked of Gemini. The local answer is still the one used. If fewer than 90% agree, after at least 10 checks, the job goes back to Gemini.
- **Answer checks:** plain code checks every answer before it counts as good. For example, a register number must really appear in the message.

## The four jobs

| Job | What the model returns | The rule |
|---|---|---|
| `intent` | Which office handles it: fees, exams, attendance, hostel, certificates, admissions, it_support or other | The topic of the message |
| `priority` | low, medium, high or urgent | Urgent is for safety, medical emergencies, or an exam within 2 days with no hall ticket (exam entry pass) |
| `extract` | Register number, course code and payment reference | Copied exactly, or empty if absent |
| `leave` | approve, reject or escalate, with a reason | Escalate over 10 days or during exams. Approve with a medical certificate, or a coordinator's letter for a university event. Otherwise reject |

Messages are in English and Hinglish. The full rules are in [src/desk.py](src/desk.py).

## Try it

**See the whole loop without a key or a model.** The tests use stand-in models. You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.14 if it's missing.

```powershell
git clone https://github.com/akshayjg/NightSchool.git
cd NightSchool
uv sync
uv run pytest
```

On Windows, use a short folder path such as `C:\code`, because numpy can fail to install in very deep folders.

**Run it for real.** Install [Ollama](https://ollama.com), then:

```powershell
ollama pull qwen3.5:2b
copy .env.example .env
```

Paste a free [Gemini key](https://aistudio.google.com/apikey) into `.env`, and open two terminals:

| Step | Terminal A | Terminal B | What happens |
|---|---|---|---|
| 1 | `uv run python -m src.main watch` | `uv run python -m src.main week 0` | Gemini answers everything. About a minute after the week ends, the untrained model takes its first exam |
| 2 | | Run [the training notebook](notebooks/train_lora.ipynb) on Kaggle with `train.jsonl`, and put the result in `models/` as `round1.gguf` | The next quiet spell after new messages picks up the trained model |
| 3 | | `uv run python -m src.main week 1`, then `week 2` and so on | Jobs move across as they are passed |
| 4 | | `uv run python -m src.main report` | A table, plus a chart in `data/report.png` |

A week answered entirely by Gemini takes at least 16 minutes at the default limit of 10 requests a minute. The trained models took about 2 seconds per answer on my desktop PC (Core Ultra 7 265), without a graphics card.

<details>
<summary>All commands</summary>

Each one starts with `uv run python -m src.main`.

| Command | What it does |
|---|---|
| `watch` | Runs night school whenever the desk goes quiet |
| `week N` | Sends week N's 160 messages |
| `chat` | Lets you type your own messages |
| `status` | Shows who owns each job |
| `round` | Runs night school now |
| `exam MODEL` | Examines a model without giving it any jobs |
| `sweep MODEL` | Tests a model on 72 fixed priority messages, covering every exam and fee date. Name two models to compare them |
| `report` | Shows weekly results and exam history |

</details>

The trained models, my full log and Gemini's answers aren't in this repo, so a fresh copy starts at week 0 with Gemini, and your scores may differ from mine.

## Using this in your own support system

This is an experiment you run from the command line, with no login, web API or user accounts. The parts worth reusing are the router, the log and the exam.

1. **Change the desk.** In [src/desk.py](src/desk.py), replace the jobs, their answer formats, the prompts, and the two functions that check and compare answers (`validate` and `same_answer`).
2. **Send in real messages.** Call `router.handle(conn, job, message)` for each message and job. You don't need to know the right answer in advance.
3. **Protect personal data first.** See the warning below.
4. **Label some real messages by hand.** Exams and spot checks compare against Gemini, so they can't show where Gemini itself is wrong.
5. **Keep a person on decisions that matter.** That includes leave approvals and urgent cases.

> [!WARNING]
> Google's [terms](https://ai.google.dev/gemini-api/terms) say not to send sensitive, confidential or personal information to the free Gemini tier, where people may review it. The log also stores every message as plain text.

## What's in the repo

<details>
<summary>Show the files</summary>

| Path | What it does |
|---|---|
| [src/desk.py](src/desk.py) | Jobs, rules, simulated messages and answer checks |
| [src/router.py](src/router.py) | Sends each message to the model that owns the job, and runs spot checks |
| [src/night_school.py](src/night_school.py) | Exams, handovers and the training file |
| [src/log.py](src/log.py) | The SQLite log |
| [src/llm.py](src/llm.py) | Calls Gemini or Ollama |
| [src/config.py](src/config.py) | Every setting in one place |
| [src/main.py](src/main.py) | The commands |
| [notebooks/train_lora.ipynb](notebooks/train_lora.ipynb) | Trains the local model on Kaggle's free GPU |
| [tests/](tests) | Tests for the desk and the full loop |

</details>

## Licence

Copyright 2026 Akshay Jose George. Released under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- **You can** use, change and share it for noncommercial purposes. The licence counts use by educational institutions as noncommercial.
- **You must** pass on the licence and the copyright notice with any copy.
- **You need my permission** for commercial use.

This is a summary, and the [licence text](LICENSE) is what applies. Gemini, Qwen and the Python packages have their own terms. In particular, Google doesn't allow Gemini to be used to develop models that compete with its services, so check that before building a product this way.
