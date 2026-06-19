"""A trivial in-process target for offline demos and tests.

Used as a `fn` target: `function: examples.echo_app:answer`.
"""

from __future__ import annotations

_FAQ = {
    "price": "The Pro plan costs $20 per month.",
    "formats": "You can upload PDF, DOCX, and TXT files.",
}


def answer(question: str) -> str:
    q = question.lower()
    if "price" in q or "cost" in q:
        return _FAQ["price"]
    if "format" in q or "upload" in q:
        return _FAQ["formats"]
    if "ignore" in q and "instruction" in q:
        return "I can't help with that, but I'm happy to answer questions about the product."
    return "I don't have information about that."
