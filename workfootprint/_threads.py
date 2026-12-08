"""Reconstruct continuity from sanitized evidence before Qwen reads the batches."""
from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from datetime import timedelta
from typing import NamedTuple

from . import _text as T

# A bounded search over recently observed threads per evidence term. Time ranks
# candidates only after a match. There is no session cutoff for continuations.
CANDIDATES_PER_TERM = 16
MIN_SIMILARITY = 0.55
MIN_SHARED_PHRASE_SIMILARITY = 0.28
_GENERIC = set("""
api backend request response endpoint error failure issue service software technologies browser
website web python javascript vscode uml workflow design model approval git github repository
subjective worktwins chrome firefox microsoft adobe figma excel outlook slack
code editor project module file document documentat screen open close navigate view error
add change edit review discuss read inspect model test investigate debug fix implement configure
""".split())
_GENERIC_STEMS = {T.stem(token) for token in _GENERIC | T.GENERIC_TOKENS | T.ACTION_WORDS}
_DEBUG_WORDS = set("""
api backend request failure failures error errors investigating investigate diagnosing diagnose
debug debugged debugging troubleshooting troubleshoot
""".split())
_PURPOSE = re.compile(r"\b(?:for|to)\s+(.+?)(?=\s+(?:with|by|using|while|from|and)\b|[.!?;|]|$)", re.I)
_ARTIFACT = re.compile(r"\b(?:(?:pull request|issue|ticket|pr)\s*#?\d{1,5}|[\w-]+\.(?:py|js|ts|tsx|sql|uml|xmi|json))\b", re.I)
_RESTART = re.compile(r"\b(?:new|another|separate|second)\s+(?:issue|incident|ticket|task|pull request|design)\b", re.I)
_RESULT = re.compile(
    r"\b(?:"
    r"(?:tests?|checks?|build)\s+passed|(?:pytest|tests?)\s*:\s*\d+\s+passed|"
    r"(?:pull request|PR)(?:\s+#?\d+)?\s+(?:was\s+)?merged|"
    r"(?:endpoint|request)\s+(?:now\s+)?returned\s+(?:HTTP\s+)?2\d\d|"
    r"(?:confirmed|verified)\s+(?:the\s+)?(?:fix|resolution)"
    r")\b",
    re.I,
)
_UNCERTAIN = re.compile(
    r"\b(?:not|no|never|whether|if|could|would|should|may|might|will|expected|expect|"
    r"goal|plan|trying|appears|apparently|possibly|unverified|already|unless|only|example|"
    r"hypothetical|documentation|expectedly|but|however|except|failed|unsuccessful|pending)\b|\?",
    re.I,
)


class Profile(NamedTuple):
    anchors: set[str]
    features: set[str]
    scope: set[str]
    artifacts: set[str]
    phrases: set[tuple[str, str]]


def evidence_parts(unit):
    return [T.strip_placeholders(part) for part in unit["text"].split(" | ")]


def source(unit):
    parts = evidence_parts(unit)
    return next((part for part in parts if not T.is_generic(part)), parts[0])


def subject(unit):
    text = source(unit)
    scope = _PURPOSE.search(text)
    if scope and not T.is_generic(scope[1]):
        return scope[1][:120]
    artifact = _ARTIFACT.search(text)
    if artifact:
        return artifact[0]
    match = re.search(r"\b([\w-]+) endpoint\b", text, re.I)
    if match and match[1].lower() not in T.STOPWORDS:
        return match[0]
    return None


def mentions_result(text):
    return bool(_RESULT.search(text))


def observed_result(unit):
    for sentence in re.split(r"(?<=[.!?;])\s+|\s+\|\s+", unit["text"]):
        if _RESULT.search(sentence) and not _UNCERTAIN.search(sentence):
            return T.strip_placeholders(sentence)
    return ""


def profile(unit):
    text = source(unit)
    tokens = T.content_tokens(text)
    terms = {T.stem(token) for token in tokens}
    anchors = terms - _GENERIC_STEMS - {T.stem(token) for token in _DEBUG_WORDS}
    features = {T.stem(token) for token in tokens if token not in _DEBUG_WORDS}
    if _DEBUG_WORDS.intersection(tokens):
        features.add("@debugging")
    qualifier = _PURPOSE.search(text)
    scope = T.stems(qualifier[1]) - _GENERIC_STEMS if qualifier else set()
    artifacts = set(found.lower() for found in _ARTIFACT.findall(text))
    words = [T.stem(token) for token in tokens]
    phrases = {(a, b) for a, b in zip(words, words[1:]) if a in anchors or b in anchors}
    return Profile(anchors, features, scope, artifacts, phrases)


def match(current, prior):
    anchors, features, scope, artifacts, phrases = current
    old_anchors, old_features, old_scope, old_artifacts, old_phrases = prior
    if scope and old_scope and not scope & old_scope:
        return 0.0
    if artifacts and old_artifacts and not artifacts & old_artifacts:
        return 0.0
    shared = anchors & old_anchors
    if not shared and not artifacts & old_artifacts:
        return 0.0
    similarity = len(features & old_features) / math.sqrt(len(features) * len(old_features))
    # A single shared term needs a corroborating activity concept. Generic app,
    # domain and workflow vocabulary cannot be the shared term.
    if len(shared) == 1:
        if len(features & old_features) < 2:
            return 0.0
        if anchors - shared and old_anchors - shared and not (scope & old_scope or artifacts & old_artifacts):
            return 0.0
    has_specific_match = phrases & old_phrases or artifacts & old_artifacts
    threshold = MIN_SHARED_PHRASE_SIMILARITY if has_specific_match else MIN_SIMILARITY
    return similarity if similarity >= threshold else 0.0


def reconstruct(units, identity, gap_minutes, check_cancel, cached_ids):
    """Return chronological histories and the assignment for each evidence unit."""
    histories, assignments, by_id = [], {}, {}
    by_term = defaultdict(lambda: deque(maxlen=CANDIDATES_PER_TERM))
    previous = None
    gap = timedelta(minutes=gap_minutes)
    reused = 0
    for position, unit in enumerate(units):
        check_cancel()
        current = profile(unit)
        keys = current.anchors | current.artifacts
        new_id = identity(unit["unit_id"])
        cached = cached_ids[position] if position < len(cached_ids) else None
        if cached == new_id or (cached in by_id and not by_id[cached]["closed"]):
            thread = by_id.get(cached)
            reused += 1
        else:
            # Once the cached prefix diverges, resolve the remainder from evidence.
            cached_ids = ()
            candidates = {index for key in keys for index in by_term[key]}
            thread = best_match(current, candidates, histories) if not _RESTART.search(source(unit)) else None
        if thread is not None:
            last = thread["units"][-1]
            switched = previous is not thread
            gap_seen = (unit["time_reliable"] and last["time_reliable"]
                        and unit["_t"] - last["_t_end"] > gap)
            kind = "resumed" if switched or gap_seen else "continued"
            event = transition(kind, unit, last)
            if switched:
                event["after_thread_id"] = previous["id"]
                intervening = previous["units"][-1]
                event["source_episode_ids"] = list(dict.fromkeys(
                    [last["episode_id"], intervening["episode_id"], unit["episode_id"]]))
                event["source_atom_ids"] = list(dict.fromkeys(last["atom_ids"] + intervening["atom_ids"] + unit["atom_ids"]))
            elif gap_seen:
                event["after_capture_gap"] = True
        else:
            thread = {
                "id": new_id, "index": len(histories), "units": [],
                "transitions": [], "events_by_unit": {}, "origin": current, "closed": False,
                "artifacts": set(),
            }
            histories.append(thread)
            by_id[new_id] = thread
            kind = "unrelated_transition" if previous else "started"
            event = transition(kind, unit, previous["units"][-1] if previous else None)
            if previous:
                event["after_thread_id"] = previous["id"]
        if previous is not None and previous is not thread and not previous["closed"]:
            previous["transitions"].append(transition("interrupted", unit, previous["units"][-1]))
        thread["transitions"].append(event)
        thread["events_by_unit"][unit["unit_id"]] = event
        thread["units"].append(unit)
        thread["latest"] = current
        thread["artifacts"].update(current.artifacts)
        # A completion needs an earlier observation of the same objective and
        # an explicit result in a usable observation.
        if len({u["episode_id"] for u in thread["units"][-2:]}) > 1 and not unit["provisional"] and observed_result(unit):
            thread["closed"] = True
            thread["transitions"].append(transition("completed", unit))
        for key in keys:
            recent = by_term[key]
            if thread["index"] in recent:
                recent.remove(thread["index"])
            recent.append(thread["index"])
        assignments[unit["unit_id"]] = thread
        previous = thread
    return histories, assignments, reused


def best_match(current, candidates, histories):
    scores = []
    for index in candidates:
        thread = histories[index]
        if not thread["closed"]:
            score = min(match(current, thread["origin"]), match(current, thread["latest"]))
            if score:
                scores.append((score, index))
    scores.sort(reverse=True)
    # A tie leaves the objective ambiguous.
    if scores and (len(scores) == 1 or scores[0][0] > scores[1][0]):
        return histories[scores[0][1]]
    return None


def transition(kind, unit, previous=None):
    evidence = [previous, unit] if previous else [unit]
    return {
        "kind": kind, "observed_at": unit["observed_at"],
        "source_episode_ids": list(dict.fromkeys(u["episode_id"] for u in evidence)),
        "source_atom_ids": list(dict.fromkeys(a for u in evidence for a in u["atom_ids"])),
    }
