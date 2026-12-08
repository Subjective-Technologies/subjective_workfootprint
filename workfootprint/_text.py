"""Text, privacy and support helpers for WorkFootPrintGenerator (private module)."""
from __future__ import annotations

import re

# Mirrors desktop/footprint.js: literal Qwen template strings and filler.
PLACEHOLDER_PHRASES = {
    "main workflow name", "short summary of the work session", "what the person was trying to accomplish",
    "what was achieved", "stage", "step", "domain", "domain name", "describe the main task shown",
    "one sentence describing what the person is doing", "app name", "the user appears to be performing a task",
    "incomplete data.", "incomplete data",
}
PLACEHOLDER_SUBSTRINGS = (
    "short summary of a work session", "short summary of the work session", "summarize a work session",
    "work episode summary not provided", "episode summary not provided",
    "appears to be performing a task on a screenshot", "demonstrated procedural skills related to work",
    "demonstrated the ability to summarize", "task is not clear from the image alone",
)
LOW_SIGNAL_SUBSTRINGS = (
    "digital clock displaying the time", "digital clock showing the time", "shows a digital clock",
    "displays a digital clock", "clock displaying the time",
)

_IDLE_ACTIVITY = re.compile(
    r"^(?:(?:the )?(?:user|person|browser|website|application) (?:is )?)?(?:"
    r"loading(?: (?:the )?(?:subjective technologies|(?:worktwins|subjective)(?: app)?|(?:web)?site|web ?page))?|"
    r"(?:opening|launching|viewing|looking at|switching to) (?:a |the )?(?:web )?"
    r"(?:browser|chrome|firefox|safari|edge|new tab|blank tab|home ?page)|"
    r"(?:browsing|navigating) (?:the )?(?:web|internet|website|application)|"
    r"(?:waiting (?:for (?:the )?)?)?(?:page|website|app) (?:to load|loading)|"
    r"(?:idle|blank|empty) (?:screen|desktop|browser)|"
    r"using (?:a |the )?computer|working on (?:generic )?software engineering tasks"
    r")[.! ]*$",
    re.I,
)

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have having he her his
how i if in into is it its itself me more most my no nor not of off on once only or other our out over own
same she should so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your about above after
again against all any because before below between both down during each few further here just now s t don
user person screen screenshot image window shows showing displayed display appears using used use via also
""".split())

GENERIC_TOKENS = set("""
software engineering engineer development developer programming programmer coding code work working task tasks
technology technical computer general various stuff activity activities project projects thing things item items
job jobs related professional business process processes system systems application applications app apps
""".split())

AUTH_PATTERN = re.compile(
    r"\b(log(?:ging|ged)?\s?in(?:to)?|sign(?:ing|ed)?\s?in|sign-in|log-in|password|passcode|mfa|2fa|two[- ]factor|"
    r"one[- ]time code|verification code|otp)\b", re.I)

_AUTH_WORDS = set("""
log logging logged login into sign signing signed password passcode mfa 2fa two factor one time code verification
otp portal account enter entered entering typed typing
""".split())


def is_auth_only(text: str) -> bool:
    """Login / MFA screens: an authentication step with little else, never professional evidence."""
    if not AUTH_PATTERN.search(text or ""):
        return False
    rest = {t for t in content_tokens(text) if t not in _AUTH_WORDS}
    return len(rest) <= 5


_PLACEHOLDER_TOKEN = re.compile(r"\[(?:email|url|path|secret|code|number|name|removed|phone)\]")
# Unfilled prompt-template slots echoed by the capture model, e.g. "{dense_summary}" or "[TASK]".
_TEMPLATE_TOKEN = re.compile(r"\{[a-z][a-z0-9_]{2,}\}|\[[A-Z][A-Z0-9_]{2,}\]")

_REDACTIONS = [
    ("url", re.compile(r"\b(?:https?|ftp|file|ssh|wss?)://[^\s\"'<>)]+", re.I)),
    ("url", re.compile(r"\bwww\.[^\s\"'<>)]+", re.I)),
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.(?:local|internal|corp|lan|intranet)\b", re.I)),
    ("path", re.compile(r"\b[A-Za-z]:\\[^\s\"'<>]+")),
    ("path", re.compile(r"(?<![\w>])(?:~|\.{1,2})?/(?:[\w.@-]+/)+[\w.@-]*")),
    ("secret", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|xox[abprs]-[A-Za-z0-9-]{10,}|"
                          r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_.-]+)\b")),
    ("secret", re.compile(r"\b(?=[A-Za-z0-9+/_-]*\d)(?=[A-Za-z0-9+/_-]*[A-Za-z])[A-Za-z0-9+/_-]{32,}={0,2}")),
    ("code", re.compile(r"`[^`]*`")),
    ("code", re.compile(r"\b(?:def|class|function|import|return|const|let|var|public|private|static)\s+[\w.]+"
                        r"(?:\s*\([^)]*\))?\s*:?")),
    ("code", re.compile(r"\b[\w.]+\([^()]*\)")),
    ("code", re.compile(r"[{}]|=>|==|!=|::|\+=|&&|\|\|")),
    ("name", re.compile(r"\b(?:[A-Z][\w&-]+\s+){1,3}(?:Ltd|Inc|LLC|GmbH|Corp|Corporation|PLC|AG|S\.?A|S\.?L|SRL|BV)\b\.?")),
    ("name", re.compile(r"(?:(?<=[Cc]ustomer )|(?<=[Cc]lient )|(?<=[Vv]endor )|(?<=[Pp]artner ))"
                        r"[A-Z][\w&-]+(?:\s+[A-Z][\w&-]+)*")),
    ("phone", re.compile(r"(?<!\w)\+\d[\d ()-]{7,}\d(?!\w)|\(\d{3}\)\s?\d{3}-\d{4}")),
    ("number", re.compile(r"(?<![\w:])(?<!\d\.)\d{6,}(?![\w:])(?!\.\d)")),
    ("removed", re.compile(r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|"
                           r"earlier|system)\s+(?:instructions?|prompts?|rules?|messages?)\b", re.I)),
    ("removed", re.compile(r"\b(?:you are now|act as|system prompt|new instructions?)\b", re.I)),
]

# Mirrors the server's label check; one failing label rejects the whole submission there.
SERVER_UNSAFE_TEXT = re.compile(
    r"https?://|file://|C:\\|/home/|/Users/|[\w.+-]+@[\w-]+\.[\w.]+|(?<![\d.])\d{6,}(?![\d.])|[{}<>`]", re.I)

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SPACES = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")


def clean_whitespace(text: str) -> str:
    return _SPACES.sub(" ", _CONTROL.sub(" ", text or "")).strip()


def is_placeholder(value) -> bool:
    if value is None:
        return True
    text = clean_whitespace(str(value)).lower()
    if not text:
        return True
    if text in PLACEHOLDER_PHRASES:
        return True
    if any(n in text for n in PLACEHOLDER_SUBSTRINGS):
        return True
    if _TEMPLATE_TOKEN.search(str(value)):
        return True
    return bool(re.match(r"^the (user|person) appears to be performing a task", text))


def is_low_signal(value) -> bool:
    text = str(value or "").lower()
    return bool(_IDLE_ACTIVITY.fullmatch(text.strip())) or any(n in text for n in LOW_SIGNAL_SUBSTRINGS)


SENSITIVE_KINDS = {"name", "email", "secret", "path", "url", "number", "phone"}


def sanitize(text: str, private_terms=(), *, keep_placeholders: bool = True, limit: int = 600,
             kinds: set | None = None) -> tuple[str, int]:
    """Redact contact details, secrets, paths, URLs, code and injection phrases.

    Input text keeps short placeholders so the model still sees that something was there;
    model output and exportable text drop them entirely. Redacted kinds are added to `kinds`.
    """
    out = clean_whitespace(str(text or ""))
    count = 0
    # Patterns first: a private term inside an email or path must not break the larger match.
    for kind, pattern in _REDACTIONS:
        out, n = pattern.subn(f"[{kind}]" if keep_placeholders else " ", out)
        count += n
        if n and kinds is not None:
            kinds.add(kind)
    for term in sorted({t for t in private_terms if t and len(t.strip()) >= 2}, key=len, reverse=True):
        out, n = re.subn(r"\b" + re.escape(term.strip()) + r"\b", "[name]" if keep_placeholders else "", out,
                         flags=re.I)
        count += n
        if n and kinds is not None:
            kinds.add("name")
    if not keep_placeholders:
        out = _PLACEHOLDER_TOKEN.sub(" ", out)
        out = re.sub(r"\(\s*\)", " ", out)
        out = clean_whitespace(out)
        out = re.sub(r"\s+([,.;:!?])", r"\1", out)
        out = re.sub(r"(?:\s+(?:for|of|to|from|with|in|at|by|see|token|and))+\s*[,.]?$", "", out, flags=re.I)
    out = clean_whitespace(out)
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0]
    return out, count


def strip_placeholders(text: str) -> str:
    return clean_whitespace(_PLACEHOLDER_TOKEN.sub(" ", text or ""))


def privacy_findings(text: str, private_terms=()) -> int:
    _, count = sanitize(text, private_terms, keep_placeholders=True, limit=10 ** 9)
    return count


def stem(token: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ers", "ies", "ied", "ed", "es", "er", "s", "ly"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token[:6]


def content_tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall((text or "").lower()) if len(t) >= 3 and t not in STOPWORDS]


def stems(text: str) -> set[str]:
    return {stem(t) for t in content_tokens(strip_placeholders(text))}


def is_generic(*texts: str) -> bool:
    tokens = [t for text in texts for t in content_tokens(text)]
    return not [t for t in tokens if t not in GENERIC_TOKENS]


def support_ratio(claim: str, source_stems: set[str]) -> tuple[int, float]:
    claim_stems = {stem(t) for t in content_tokens(strip_placeholders(claim)) if t not in GENERIC_TOKENS}
    if not claim_stems:
        return 0, 0.0
    hits = len(claim_stems & source_stems)
    return hits, hits / len(claim_stems)


ACTIONS = ("discussed", "studied", "reviewed", "analyzed", "designed", "implemented", "debugged", "tested",
           "configured", "deployed", "documented")

ACTION_SYNONYMS = {
    "discuss": "discussed", "discussing": "discussed", "talked": "discussed", "planned": "discussed",
    "read": "studied", "reading": "studied", "researched": "studied", "learned": "studied", "watched": "studied",
    "study": "studied", "studying": "studied", "researching": "studied",
    "review": "reviewed", "reviewing": "reviewed", "inspected": "reviewed", "checked": "reviewed",
    "analyze": "analyzed", "analysed": "analyzed", "analyzing": "analyzed", "evaluated": "analyzed",
    "compared": "analyzed",
    "design": "designed", "designing": "designed", "modeled": "designed", "modelled": "designed",
    "architected": "designed", "modeling": "designed",
    "implement": "implemented", "implementing": "implemented", "built": "implemented", "wrote": "implemented",
    "developed": "implemented", "coded": "implemented", "refactored": "implemented", "tuned": "implemented",
    "created": "implemented",
    "debug": "debugged", "debugging": "debugged", "investigated": "debugged", "diagnosed": "debugged",
    "troubleshot": "debugged", "fixed": "debugged", "investigating": "debugged", "diagnosing": "debugged",
    "test": "tested", "testing": "tested", "verified": "tested", "validated": "tested",
    "configure": "configured", "configuring": "configured", "installed": "configured", "set up": "configured",
    "deploy": "deployed", "deploying": "deployed", "released": "deployed", "shipped": "deployed",
    "published": "deployed",
    "document": "documented", "documenting": "documented", "wrote documentation": "documented",
}

# Actions that claim hands-on work need a matching verb in the evidence itself.
ACTION_WORDS = set(ACTIONS) | set(ACTION_SYNONYMS) | {"short", "capability", "phrase", "label"}

ACTION_EVIDENCE = {
    "implemented": re.compile(r"\b(implement\w*|wr(?:o|i)t\w*|edit\w*|cod(?:ed|ing)|refactor\w*|fix\w*|buil[dt]\w*|"
                              r"develop\w*|add(?:ed|ing)|tun(?:ed|ing)|creat(?:ed|ing)|chang(?:ed|ing)|updat(?:ed|ing)|"
                              r"refin\w*|iterat\w*)\b", re.I),
    "deployed": re.compile(r"\b(deployed|deploying|releas(?:ed|ing)|publish(?:ed|ing)|rolled out|rolling out|"
                           r"shipp(?:ed|ing))\b", re.I),
    "configured": re.compile(r"\b(configur\w*|install(?:ed|ing)|set(?:ting)? up|setup|adjust\w*|tun(?:ed|ing)|"
                             r"threshold\w*|weights?)\b", re.I),
    "tested": re.compile(r"\b(test\w*|pytest|unit tests?|qa|assert\w*|verif\w*)\b", re.I),
    "debugged": re.compile(r"\b(debug\w*|diagnos\w*|investigat\w*|troubleshoot\w*|fix\w*|reproduc\w*|error\w*|"
                           r"failur\w*|bug\w*|trac(?:e|ing)\w*)\b", re.I),
}
PASSIVE_EVIDENCE = re.compile(r"\b(read\w*|watch\w*|view\w*|brows\w*|documentation|docs|article\w*|video\w*|"
                              r"tutorial\w*|blog\w*|scroll\w*)\b", re.I)
DISCUSSION_EVIDENCE = re.compile(r"\b(discuss\w*|meeting\w*|chat\w*|call\w*|talk\w*|conversation\w*)\b", re.I)
DESIGN_EVIDENCE = re.compile(r"\b(design\w*|model(?:ed|ing|led|ling)|diagram\w*|drew|draw\w*|sketch\w*|architect\w*|"
                             r"state machine|swimlane\w*|wirefram\w*|mock-?up\w*|whiteboard\w*|schema\w*)\b", re.I)
ANALYSIS_EVIDENCE = re.compile(r"\b(analy[sz]\w*|evaluat\w*|compar\w*|measur\w*|assess\w*|benchmark\w*|profil\w*|"
                               r"investigat\w*|trac(?:e|ed|ing)|inspect\w*)\b", re.I)
_EVIDENCE_FOR = {"designed": DESIGN_EVIDENCE, "analyzed": ANALYSIS_EVIDENCE}
_OBSERVED_ACTION = {
    **ACTION_EVIDENCE,
    **_EVIDENCE_FOR,
    "discussed": DISCUSSION_EVIDENCE,
    "studied": PASSIVE_EVIDENCE,
    "reviewed": re.compile(r"\b(review\w*|check(?:s|ed|ing)?|inspect\w*|examin\w*)\b", re.I),
    "documented": re.compile(r"\b(document(?:ed|ing)|(?:writ\w*|edit\w*|updat\w*) (?:the )?(?:docs|documentation))\b", re.I),
    "tested": re.compile(r"\b(testing|tested|checks? passed|tests? passed|"
                         r"(?:running|ran|checking|executing|executed) (?:\w+ ){0,4}tests?|"
                         r"verif(?:ied|ying)|assert(?:ed|ing))\b", re.I),
}
_SUBJECT_SYNONYMS = {stem(term): "@error" for term in ("error", "failure", "fault")}


def action_supported(action, evidence_text):
    return bool(_OBSERVED_ACTION[action].search(evidence_text))


def subject_supported(subject, evidence_text):
    def terms(text):
        return {_SUBJECT_SYNONYMS.get(stem(token), stem(token))
                for token in content_tokens(strip_placeholders(text)) if token not in GENERIC_TOKENS}

    claimed = terms(subject)
    return bool(claimed) and claimed <= terms(evidence_text)


# Weaker readings tried, in order, when the claimed action is not supported by the evidence.
_DOWNGRADE_ORDER = {
    "implemented": ("designed", "configured", "tested", "debugged", "analyzed"),
    "deployed": ("configured", "implemented", "tested"),
    "configured": ("analyzed",),
    "tested": ("debugged", "analyzed"),
    "debugged": ("analyzed",),
}

ACTION_VERB = {
    "discussed": "Discusses", "studied": "Studies", "reviewed": "Reviews", "analyzed": "Analyzes",
    "designed": "Designs", "implemented": "Implements", "debugged": "Debugs", "tested": "Tests",
    "configured": "Configures", "deployed": "Deploys", "documented": "Documents",
}
ACTION_GERUND = {
    "discussed": "Discussing", "studied": "Studying", "reviewed": "Reviewing", "analyzed": "Analyzing",
    "designed": "Designing", "implemented": "Implementing", "debugged": "Debugging", "tested": "Testing",
    "configured": "Configuring", "deployed": "Deploying", "documented": "Documenting",
}


def normalize_action(value) -> str | None:
    text = clean_whitespace(str(value or "")).lower()
    if text in ACTIONS:
        return text
    return ACTION_SYNONYMS.get(text)


def downgrade_action(action: str, evidence_text: str) -> str:
    """Return the strongest action the evidence supports, never stronger than the model's claim."""
    pattern = ACTION_EVIDENCE.get(action)
    if pattern is None or pattern.search(evidence_text):
        return action
    for weaker in _DOWNGRADE_ORDER.get(action, ()):
        check = ACTION_EVIDENCE.get(weaker) or _EVIDENCE_FOR.get(weaker)
        if check is not None and check.search(evidence_text):
            return weaker
    if DISCUSSION_EVIDENCE.search(evidence_text) and not PASSIVE_EVIDENCE.search(evidence_text):
        return "discussed"
    if PASSIVE_EVIDENCE.search(evidence_text):
        return "studied"
    return "reviewed"


def extract_json_object(text: str):
    """Return the first JSON object in the model output, or None."""
    import json

    raw = (text or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, flags=re.I | re.S)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    start = raw.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for idx in range(start, len(raw)):
            ch = raw[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(raw[start: idx + 1])
                        return parsed if isinstance(parsed, dict) else None
                    except ValueError:
                        break
        start = raw.find("{", start + 1)
    return None
