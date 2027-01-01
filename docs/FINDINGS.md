# Findings

What happened over 12 simulated weeks and 7 training rounds, from 21 to 31 December 2026. For what the project is and how it works, start with the [README](../README.md).

**Terms used here**
- **Exam:** questions taken from Gemini's own answers and never used for training. The score is agreement with Gemini.
- **Weekly accuracy:** how often the local model matched the known correct answer.
- **Round:** one training run. "Round 4" is the model that run produced.

## The main result

A 2-billion-parameter model on a desktop PC, with no graphics card, took over all four jobs by week 4. Once trained, it got 1,263 of 1,280 answers right (98.7%).

| Week | Local share | Local answers right | Who did the local work |
|---|---|---|---|
| 0 | 0% | none | |
| 1 | 50% | 71/80 | Untrained: `intent`, `priority` |
| 2 | 50% | 73/80 | Untrained: `intent`, `priority` |
| 3 | 25% | 38/40 | Untrained: `intent` |
| 4 | 100% | 156/160 | Round 1: all 4 |
| 5 | 100% | 153/160 | Round 3: all 4 |
| 6 | 100% | 156/160 | Round 4: all 4 |
| 7 | 100% | 159/160 | Round 3: `priority`. Round 4: the rest |
| 8 | 100% | 160/160 | Round 5: `priority`. Round 4: the rest |
| 9 | 100% | 159/160 | Round 6: `priority`, `leave`. Round 4: the rest |
| 10 | 100% | 160/160 | Round 7: `priority`, `leave`. Round 4: the rest |
| 11 | 100% | 160/160 | Round 7: `priority`, `leave`. Round 4: the rest |

Round 2 passed its exams, but round 3 replaced it before it handled a week.

## Lessons

### 1. A good exam score can hide a gap

| Model | Job | Exam | Next week |
|---|---|---|---|
| Untrained | `priority` | 13/13 | 34/40 |
| Round 3 | `intent` | 15/15 | 36/40 |
| Round 4 | `priority` | 25/25 | 36/40 |
| Round 6 | `leave` | 66/66 | 39/40 |

An exam only covers the messages that happen to land in it. Round 6 had a perfect `leave` score, yet it approved 11-day event requests that should go to a person.

**What helped:** tests written for the edges of each rule, such as leave of exactly 10 and 11 days. For `priority`, the `sweep` command checks 72 fixed messages at every exam and fee date.

### 2. A newer model isn't always a better one

Round 4 fixed round 3's mistakes on `intent` and `leave`, but got worse at `priority`: 36/40, where round 3 got 40/40 on the same messages. At the time, passing the exam was enough to take a job, so round 4 had taken it.

**What changed:** a new model must now get more exam questions right than the current local owner. A tie keeps the owner.

**The limit:** this is only as good as the exam. Round 6 won `leave` by one question, 66 to 65, and was worse on 11-day requests. I moved some jobs by hand on the strength of the wider tests, so not every handover was automatic.

### 3. The teacher can be wrong

An ordinary question such as "The fee deadline is tomorrow. Do I also need to submit a form?" is low priority. Gemini treated most of these as stuck payments and got 3 of 24 right. Rounds 5 and 6, which learned from Gemini, got 3 of 12 right on a similar test.

**What fixed it:** one extra instruction that only Gemini sees (`TEACHER_NOTES` in [desk.py](../src/desk.py)). Gemini then got the remaining 21 right, and round 7, trained on the corrected answers, scored 12/12.

Agreement with Gemini would never have shown this. It only appeared because the simulated messages come with known correct answers.

### 4. Most mistakes came from missing examples

- **`intent`, week 5:** 4 mistakes, on hostel Wi-Fi, the canteen and a bus pass. The training file had no `it_support` examples at all.
- **`leave`, week 5:** 3 requests for exactly 10 days were escalated as "longer than 10 days". Training had no rejected 10-day request.
- **`priority`, rounds 1 and 2:** both stuck at 19/21. One fee question had landed only in the exam, so training never saw it. Adding 8 reworded versions fixed it.

**What helped:** when a score stops improving, look for the missing case and add a few rewordings of it. Another round on similar data doesn't help.

### 5. Keeping exam and training data apart is harder than it looks

Messages repeat, so the same one can land in both sets. My first fix removed any repeated message from training, which quietly deleted useful examples and caused part of round 4's drop.

**What works:** the first copy decides. If a message was first an exam question, it stays out of training. If it was first a training example, later copies are skipped in the exam. I checked the final data: none of the 232 different exam questions is among the 447 different training messages.

### 6. Spot checks catch big drops, not small ones

They worked once: the untrained model agreed with Gemini on only 7 of 10 `priority` checks, and the job went back to Gemini. But they didn't catch round 4's drop on `priority` or round 6's leave mistake. Both scored 9/10, exactly the pass mark.

## Exam scores by round

| Job | Untrained | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Round 6 | Round 7 |
|---|---|---|---|---|---|---|---|---|
| Training examples | 0 | 200 | 285 | 290 | 327 | 440 | 482 | 538 |
| `intent` | 12/13 | 13/13 | 15/15 | 15/15 | 25/25 | 26/27 | 27/28 | 30/30 |
| `priority` | 13/13 | 19/21 | 19/21 | 24/24 | 25/25 | 37/37 | 45/45 | 57/57 |
| `extract` | 11/13 | 52/53 | 55/56 | 55/56 | 60/60 | 63/66 | 70/70 | 73/73 |
| `leave` | 9/13 | 46/46 | 48/48 | 48/48 | 54/54 | 59/60 | 66/66 | 74/74 |

The exams grew over time, so scores from different rounds aren't directly comparable. The untrained scores are from its first exam, after week 0.

**Round 7 against the current owner, on the same questions:**

| Job | Owner at the time | Round 7 | Result |
|---|---|---|---|
| `intent` | Round 4: 30/30 | 30/30 | Tie, round 4 keeps it |
| `priority` | Round 6: 51/57 | 57/57 | Round 7 takes it |
| `extract` | Round 4: 73/73 | 73/73 | Tie, round 4 keeps it |
| `leave` | Round 4: 73/74 | 74/74 | Round 7 takes it |

**Tests outside the exam:**

| Test | Owner at the time | Round 7 |
|---|---|---|
| `priority`: fee questions that mention a date | Round 6: 3/12 | 12/12 |
| `priority`: the 72-message `sweep` | Round 6: 72/72 | 71/72 |
| `leave`: exactly 10 days | Round 4: 16/16 | 16/16 |
| `leave`: exactly 11 days | Round 4: 16/16 | 16/16 |
| `leave`: Hinglish event request with a letter, 11 to 14 days | Round 4: 14/15 | 15/15 |

## What training changed inside the model

I compared each round's weights with the original Qwen3.5-2B. The figures are the size of the change relative to the original weights, averaged over the 96 weight matrices I trained.

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Average change | 0.87% | 0.87% | 0.94% | 0.94% | 1.00% | 0.99% | 1.03% |

Moving the trained parts by about 1% was enough to take `leave` from 9/13 on the untrained model's first exam to 74/74. As a check, I also compared 18 matrices that training should have left alone, and none had changed.

The README banner is drawn from round 7's weights. Each line is one layer, showing how much one of its weight matrices (`ffn_down`) changed from one end to the other. The peaks are smoothed and exaggerated so they are easy to see. Both sets of weights are stored in 8-bit form, so small rounding differences are included.

## Limits

- **The messages are simulated.** They come from templates, and real students will write in ways these don't cover.
- **Later weeks are partly familiar.** In week 10, 61 of the 160 messages were also in the training file, and in week 11 it was 57. On messages the desk had never logged before, weeks 4 to 11 come to 581 of 587.
- **There is a known mistake.** Round 7 rates "Admission form submit ho gaya, document verification kab hai?" (when is document verification?) as medium instead of low. It didn't come up as a `priority` message in weeks 10 or 11.
- **The exams are small.** With 30 to 74 questions per job, one or two answers can decide a handover.
- **It hasn't been used by real people** or tested with many messages at once.

## What I would do next

1. Test it on real or hand-written messages, labelled by a person. This matters more than another training round.
2. Train a round 8 only if that test shows a gap.
3. Run night school on a schedule, such as nightly, instead of after 60 quiet seconds.
