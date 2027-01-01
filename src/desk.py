"""The desk: a general university student-support desk. Four jobs, their JSON schemas and prompts,
synthetic English/Hinglish student messages, the true answer for every message we generate,
and plain-code checks on any answer.

Nothing here calls a model, and nothing here comes from a real university: the policies are
made-up examples you can change.
"""

import random
import re
from dataclasses import dataclass

from src import config

JOBS = ("intent", "priority", "extract", "leave")
INTENTS = ["fees", "exams", "attendance", "hostel", "certificates", "admissions", "it_support", "other"]
PRIORITIES = ["low", "medium", "high", "urgent"]
DECISIONS = ["approve", "reject", "escalate"]

REGISTER_RE = r"\d{2}[A-Z]{2,5}\d{3}"     # 23BCA017: year, programme, roll
COURSE_RE = r"[A-Z]{2,4}\d{3}"            # CS301, MAT204
UTR_RE = r"[1-9]\d{11}"                   # 12-digit payment reference


def _obj(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties)}


SCHEMAS = {
    "intent": _obj({"intent": {"type": "string", "enum": INTENTS}}),
    "priority": _obj({"priority": {"type": "string", "enum": PRIORITIES}}),
    "extract": _obj({
        "register_no": {"type": "string"},
        "course_code": {"type": "string"},
        "transaction_id": {"type": "string"},
    }),
    "leave": _obj({
        "decision": {"type": "string", "enum": DECISIONS},
        "reason": {"type": "string"},
    }),
}

_DESK = ("You work on the student support desk of an Indian university. "
         "Messages come from students, in English or Hinglish.")

SYSTEM_PROMPTS = {
    "intent": f"""{_DESK}
Sort the message into exactly one intent:
- fees: fee payment, dues, late fines, scholarships adjusted against fees
- exams: hall tickets, exam timetable, results, revaluation
- attendance: attendance percentage, shortage, condonation
- hostel: rooms, mess, hostel maintenance
- certificates: transcripts, bonafide, migration or degree certificates
- admissions: applying, eligibility, document verification, seat confirmation
- it_support: portal or email login, passwords, Wi-Fi, the LMS
- other: anything else
Reply with JSON only: {{"intent": "..."}}""",

    "priority": f"""{_DESK}
Pick a priority using these rules, checked in this order:
1. urgent: a safety issue (ragging, harassment, threats) or a medical emergency,
   OR the exam is within 2 days (today, tomorrow or day after) and the student cannot get the hall ticket
2. high: a hall ticket problem with the exam 3 or more days away,
   OR a stuck fee payment with the last date within 3 days, OR attendance below 75%
3. medium: a stuck fee payment with the last date more than 3 days away,
   OR a certificate request, OR a hostel maintenance problem
4. low: everything else (general questions and information)
Reply with JSON only: {{"priority": "..."}}""",

    "extract": f"""{_DESK}
Copy these fields out of the message exactly as they appear:
- register_no: the student's register number, like 23BCA017 (2-digit year, programme letters, 3 digits)
- course_code: a course code, like CS301 or MAT204 (letters then 3 digits); never part of the register number
- transaction_id: the 12-digit payment reference (UTR / transaction ID)
Use an empty string for any field that is not in the message.
Room numbers, phone numbers and amounts are none of these.
Reply with JSON only: {{"register_no": "...", "course_code": "...", "transaction_id": "..."}}""",

    "leave": f"""{_DESK}
Decide a leave or on-duty (OD) request using these rules, checked in this order:
1. escalate: the leave is longer than 10 days, OR it falls during end-semester exams
2. approve: medical leave with a medical certificate
3. approve: OD for a university event with a letter from the faculty coordinator
4. reject: everything else (personal reasons, family functions, no certificate, no letter)
Give a one-line reason.
Reply with JSON only: {{"decision": "...", "reason": "..."}}""",
}

# Extra lines for Gemini only: without this it rated 21 of 24 ordinary fee questions with a date as stuck payments.
# The local models learn the point from its answers, so their prompt and the training file stay the same.
TEACHER_NOTES = {
    "priority": ("\nA fee payment is stuck only if the student tried to pay and it failed or does not show. "
                 "A question about how, where or when to pay is low, even if it mentions the last date."),
}


@dataclass(frozen=True)
class Ticket:
    job: str
    message: str
    gold: dict


# --- Building blocks -----------------------------------------------------------
PROGRAMMES = ["BCA", "BCOM", "BBA", "BSC", "BA", "BTECH", "MBA", "MCA"]
SUBJECTS = ["CS", "MAT", "PHY", "ECO", "COM", "ENG", "MGT", "STA"]
EVENTS = ["inter-university football tournament", "national hackathon", "youth festival",
          "NSS camp", "research conference", "state debate competition"]
AMOUNTS = [500, 1500, 2500, 12000, 45000, 68500]


def _register(rng):
    return f"{rng.randint(20, 25)}{rng.choice(PROGRAMMES)}{rng.randint(1, 180):03d}"


def _course(rng):
    return f"{rng.choice(SUBJECTS)}{rng.randint(1, 5)}{rng.randint(1, 30):02d}"


def _utr(rng):
    return str(rng.randint(10**11, 10**12 - 1))


def _phone(rng):
    return str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))


def _when(days: int) -> str:
    return {0: "aaj", 1: "kal", 2: "parso"}.get(days, f"{days} din mein")


def _when_en(days: int) -> str:
    return {0: "today", 1: "tomorrow", 2: "the day after tomorrow"}.get(days, f"in {days} days")


# --- intent --------------------------------------------------------------------
INTENT_TEMPLATES = {
    "fees": [
        "Fee pay kiya par portal pe abhi bhi due dikha raha hai. Paisa account se kat gaya.",
        "What is the last date to pay the semester fee?",
        "Late fee fine kitna lagega agar {days} din baad pay karun?",
        "Scholarship amount abhi tak fee mein adjust nahi hua.",
    ],
    "exams": [
        "Hall ticket download nahi ho raha, exam {days} din mein hai.",
        "When will the end-semester results be announced?",
        "Revaluation ke liye apply kaise karun? {course} mein marks kam aaye hain.",
        "Exam timetable mein do papers same din hain, clash hai.",
    ],
    "attendance": [
        "My attendance shows {pct}% but I attended almost every class of {course}.",
        "Attendance shortage hai, condonation ke liye kya karna hoga?",
        "Portal pe {course} ki attendance last 2 weeks se update nahi hui.",
    ],
    "hostel": [
        "Room {room} ka fan 3 din se kaam nahi kar raha.",
        "Mess ka khana bahut kharab hai, complaint kahan karun?",
        "Hostel room change karna hai, roommate se issue hai.",
        "Block {block} ke bathroom mein paani nahi aa raha.",
    ],
    "certificates": [
        "I need a bonafide certificate for my education loan.",
        "Transcript kitne din mein milega? Higher studies ke liye apply karna hai.",
        "Migration certificate ke liye apply kaise karte hain?",
        "Degree certificate mein mere naam ki spelling galat hai.",
    ],
    "admissions": [
        "MBA admission ke liye eligibility kya hai?",
        "Admission form submit ho gaya, document verification kab hai?",
        "Is there a lateral entry option for diploma students in BTech?",
        "Waitlist mein naam hai, seat kab confirm hogi?",
    ],
    "it_support": [
        "Student portal ka password reset nahi ho raha, OTP nahi aa raha.",
        "College email ID mein login nahi ho raha.",
        "Hostel ka Wi-Fi laptop pe connect nahi ho raha.",
        "LMS pe assignment upload karte waqt error aa raha hai.",
    ],
    "other": [
        "Is the library open on Sundays?",
        "Canteen kitne baje tak khula rehta hai?",
        "College fest mein volunteer kaise banein?",
        "Bus pass ke liye kahan apply karun?",
        "Thank you for solving my issue so quickly!",
    ],
}


def _fill(template: str, rng) -> str:
    return template.format(days=rng.randint(2, 9), course=_course(rng), pct=rng.randint(55, 90),
                           room=f"{rng.choice('ABCD')}-{rng.randint(101, 420)}", block=rng.choice("ABCD"))


def make_intent(rng) -> Ticket:
    intent = rng.choice(INTENTS)
    return Ticket("intent", _fill(rng.choice(INTENT_TEMPLATES[intent]), rng), {"intent": intent})


# --- priority ------------------------------------------------------------------
LOW_INFO = INTENT_TEMPLATES["other"] + INTENT_TEMPLATES["admissions"] + [
    "When will the end-semester results be announced?",
    "What is the last date to pay the semester fee?",
    # Reworded fee-date questions: any one sentence can land wholly in the exam set, leaving "fee question, low" untaught.
    "When is the fee deadline this semester?",
    "Is there a late fine if I pay the fee after the due date?",
    "Fee bharne ki last date kya hai is semester?",
    "Can I pay the hostel fee in two instalments?",
    "Which bank account do I transfer the tuition fee to?",
    "Exam fee kab tak jama karni hai?",
    "Is the fee receipt sent by email after paying online?",
    "Does the university accept fee payment by UPI?",
    "Mera attendance portal pe kitna dikh raha hai, check karna hai.",
]
PRIORITY_TEMPLATES = {
    "safety": [
        "Seniors hostel mein ragging kar rahe hain, please help.",
        "Someone keeps harassing me on the class WhatsApp group.",
        "Mera roommate behosh ho gaya hai, hostel mein ambulance chahiye.",
        "Block {block} mein ek student ko seedhiyon se girne ke baad bahut chot lagi hai.",
    ],
    "hall_ticket": [
        "Hall ticket blocked dikha raha hai aur exam {when} hai.",
        "Exam {when} hai par hall ticket download nahi ho raha.",
        "My hall ticket is not generated yet and the exam is {when_en}.",
    ],
    "fee_stuck": [
        "Fee payment fail ho gaya par paisa kat gaya. Last date {deadline} din mein hai.",
        "Paid the fee but the portal still shows due. The last date is in {deadline} days.",
    ],
    "attendance_short": [
        "My attendance in {course} is {pct}%. Exams aa rahe hain, kya karun?",
        "{course} mein attendance sirf {pct}% hai, condonation milega?",
    ],
    "certificate": INTENT_TEMPLATES["certificates"],
    "hostel_maintenance": [
        "Room {room} ka fan 3 din se kaam nahi kar raha.",
        "Block {block} ke bathroom mein paani nahi aa raha.",
        "Room {room} ki window toot gayi hai.",
    ],
}


def priority_rule(kind: str, days: int = 0) -> str:
    """The desk's priority policy, the same rules the system prompt gives the models.
    `days` is days to the exam (hall_ticket) or to the fee deadline (fee_stuck)."""
    if kind == "safety" or (kind == "hall_ticket" and days <= 2):
        return "urgent"
    if kind in ("hall_ticket", "attendance_short") or (kind == "fee_stuck" and days <= 3):
        return "high"
    if kind in ("fee_stuck", "certificate", "hostel_maintenance"):
        return "medium"
    return "low"


def make_priority(rng) -> Ticket:
    kind = rng.choice(["info", "info", "safety", "hall_ticket", "hall_ticket", "fee_stuck", "fee_stuck",
                       "attendance_short", "certificate", "hostel_maintenance"])
    days = 0
    if kind == "info":
        text = _fill(rng.choice(LOW_INFO), rng)
    else:
        days = rng.randint(0, 7) if kind == "hall_ticket" else rng.randint(1, 10)
        text = rng.choice(PRIORITY_TEMPLATES[kind]).format(
            when=_when(days), when_en=_when_en(days), deadline=days, course=_course(rng),
            pct=rng.randint(55, 74), room=f"{rng.choice('ABCD')}-{rng.randint(101, 420)}", block=rng.choice("ABCD"))
    return Ticket("priority", text, {"priority": priority_rule(kind, days)})


def priority_sweep() -> list[Ticket]:
    """Every priority message whose wording is fixed apart from the day count, at every day count
    make_priority uses. It covers cases an exam may never ask about."""
    def tickets(kind, days=(0,)):
        return [Ticket("priority", t.format(when=_when(d), when_en=_when_en(d), deadline=d, block="B"),
                       {"priority": priority_rule(kind, d)}) for t in PRIORITY_TEMPLATES[kind] for d in days]
    return (tickets("hall_ticket", range(0, 8)) + tickets("fee_stuck", range(1, 11)) + tickets("certificate")
            + tickets("safety") + [Ticket("priority", t, {"priority": priority_rule("info")}) for t in LOW_INFO])


# --- extract -------------------------------------------------------------------
def make_extract(rng) -> Ticket:
    has = {"register_no": rng.random() < 0.75, "course_code": rng.random() < 0.7, "transaction_id": rng.random() < 0.6}
    if not any(has.values()):
        has[rng.choice(list(has))] = True
    reg = _register(rng) if has["register_no"] else ""
    course = _course(rng) if has["course_code"] else ""
    utr = _utr(rng) if has["transaction_id"] else ""

    parts = []
    if reg:
        parts.append(rng.choice(["reg no {v}", "my register number is {v}", "{v} here"]).format(v=reg))
    if course:
        parts.append(rng.choice(["course {v}", "for {v}", "{v} ka paper"]).format(v=course))
    if utr:
        parts.append(rng.choice(["UTR {v}", "transaction ID {v}", "payment ref {v}"]).format(v=utr))
    if rng.random() < 0.5:   # distractors: things that look like the fields but are not
        parts.append(rng.choice([
            f"room {rng.choice('ABCD')}-{rng.randint(101, 420)}",
            f"phone {_phone(rng)}",
            f"Rs {rng.choice(AMOUNTS):,} pay kiya",
            f"{rng.randint(1, 28)}/{rng.randint(1, 12)} ko",
        ]))
    rng.shuffle(parts)
    opener = rng.choice(["Hello,", "Sir,", "Hi team,", ""])
    closer = rng.choice(["please check", "fee status update karo", "marks verify karna hai", ""])
    text = " ".join(p for p in [opener, ", ".join(parts) + ".", closer] if p)
    return Ticket("extract", text, {"register_no": reg, "course_code": course, "transaction_id": utr})


# --- leave ---------------------------------------------------------------------
LEAVE_TEMPLATES = {
    "medical_cert": [
        "Sir, I had viral fever and missed {days} days of class. Medical certificate attached hai, please approve leave.",
        "Hospital mein {days} din admit tha, doctor ka certificate upload kar diya hai. Leave chahiye.",
    ],
    "medical_nocert": [
        "I was sick for {days} days but didn't see a doctor, so I have no certificate. Please grant leave.",
        "{days} din bimaar tha, certificate nahi hai. Leave de dijiye.",
    ],
    "od_letter": [
        "I represented the university at the {event} for {days} days. The faculty coordinator's letter is attached, requesting OD.",
        "{event} ke liye {days} din university team ke saath bahar tha. Coordinator ka letter hai, OD approve kar do.",
    ],
    "od_noletter": [
        "I went for the {event} for {days} days. Coordinator se letter nahi mila, please OD de do.",
        "Requesting OD for {days} days for the {event}. I don't have a letter.",
    ],
    "personal": [
        "Ghar pe kuch kaam tha, {days} din nahi aa paya. Leave approve kar dijiye.",
        "I need {days} days of leave for a personal trip.",
    ],
    "family_function": [
        "Cousin ki shaadi hai, {days} din ki leave chahiye.",
        "There is a family function in my hometown, I need leave for {days} days.",
    ],
}
EXAM_LINES = [" Ye dates end-semester exams ke beech mein hain.", " These days overlap with the end-semester exams."]


def leave_rule(kind: str, days: int, during_exams: bool = False) -> str:
    """The desk's leave policy, the same rules the system prompt gives the models."""
    if days > 10 or during_exams:
        return "escalate"
    if kind in ("medical_cert", "od_letter"):
        return "approve"
    return "reject"


def make_leave(rng) -> Ticket:
    kind = rng.choice(list(LEAVE_TEMPLATES))
    days = rng.randint(1, 14)
    during_exams = rng.random() < 0.15
    text = rng.choice(LEAVE_TEMPLATES[kind]).format(days=days, event=rng.choice(EVENTS))
    if during_exams:
        text += rng.choice(EXAM_LINES)
    return Ticket("leave", text, {"decision": leave_rule(kind, days, during_exams)})


MAKERS = {"intent": make_intent, "priority": make_priority, "extract": make_extract, "leave": make_leave}


def generate_week(week: int, n: int = config.WEEK_SIZE) -> list[Ticket]:
    """The same week number always gives the same messages."""
    rng = random.Random(f"night-school-university-week-{week}")
    tickets = [MAKERS[JOBS[i % len(JOBS)]](rng) for i in range(n)]
    rng.shuffle(tickets)
    return tickets


# --- Plain-code checks ----------------------------------------------------------
def _is_token_in(value: str, message: str) -> bool:
    """True when `value` appears in the message on its own, not inside a longer code."""
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", message) is not None


def validate(job: str, message: str, answer) -> tuple[bool, str]:
    """Return (ok, problem). Only answers that pass count as good and can become training data."""
    if not isinstance(answer, dict):
        return False, "not a JSON object"
    required = set(SCHEMAS[job]["required"])
    if set(answer) != required:
        return False, f"keys {sorted(answer)} should be {sorted(required)}"
    if not all(isinstance(v, str) for v in answer.values()):
        return False, "every value must be a string"

    if job == "intent" and answer["intent"] not in INTENTS:
        return False, f"unknown intent {answer['intent']!r}"
    if job == "priority" and answer["priority"] not in PRIORITIES:
        return False, f"unknown priority {answer['priority']!r}"
    if job == "leave":
        if answer["decision"] not in DECISIONS:
            return False, f"unknown decision {answer['decision']!r}"
        if not answer["reason"].strip():
            return False, "empty reason"
    if job == "extract":
        for field, pattern in (("register_no", REGISTER_RE), ("course_code", COURSE_RE), ("transaction_id", UTR_RE)):
            value = answer[field].strip()
            if value and not (re.fullmatch(pattern, value) and _is_token_in(value, message)):
                return False, f"{field} {value!r} is not a well-formed value from the message"
    return True, ""


def same_answer(job: str, a: dict | None, b: dict | None) -> bool:
    """Do two answers agree on what matters for this job? (The leave reason is free text, so it is not compared.)"""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    try:
        if job == "extract":
            return all(a[k].strip().upper() == b[k].strip().upper()
                       for k in ("register_no", "course_code", "transaction_id"))
        key = {"intent": "intent", "priority": "priority", "leave": "decision"}[job]
        return a[key] == b[key]
    except (KeyError, AttributeError):
        return False
