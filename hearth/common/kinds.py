"""Cheap keyword classifier for task kinds, used when the caller doesn't pass `kind`."""
import re

from .schema import Kind

_RULES: list[tuple[Kind, str]] = [
    (Kind.component, r"shadcn|react component|next\.js component|\bcomponent\b.*\b(ui|page|card|form|table|modal|dialog)\b|build (a|an|the) .*(card|form|table|page|modal|dialog|navbar|sidebar)"),
    (Kind.commit_msg, r"commit message|commit msg|conventional commit"),
    (Kind.test_stub, r"\btest(s)? stub|write (unit )?tests|test cases? for|pytest|jest"),
    (Kind.docstring, r"docstring|jsdoc|document (this|the) (function|class)"),
    (Kind.review, r"\breview\b|find bugs|code smell|security issues"),
    (Kind.locate, r"where (is|are|does)|which file|locate|find the (function|class|definition)"),
    (Kind.convert, r"convert|translate .* to|reformat|to json|to yaml|to csv"),
    (Kind.boilerplate, r"boilerplate|scaffold|skeleton|template"),
    (Kind.explain, r"explain|how does|what does|walk me through"),
    (Kind.summarize, r"summari[sz]e|tl;?dr|overview|failing tests?|log"),
]


def classify_kind(instruction: str) -> Kind:
    text = instruction.lower()
    for kind, pattern in _RULES:
        if re.search(pattern, text):
            return kind
    return Kind.other
