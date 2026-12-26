"""Spots lines the model didn't really translate. Used on test results and on training pairs."""
import re

JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龠]")
REFUSAL = re.compile(r"can.t (help|assist) with that", re.IGNORECASE)
# The model talks about its job instead of doing it: "Translate this text", "The original text is..."
TALK = re.compile(r"\btranslat|original text|Japanese text|text is in Japanese", re.IGNORECASE)
ABOUT_TRANSLATION = re.compile(r"訳|英語|日本語")  # then such words can be right


def skipped(japanese, english):
    """Why this line counts as skipped, or None. Lines like "..." or "OK" have nothing to translate."""
    if TALK.search(english) and not ABOUT_TRANSLATION.search(japanese):
        return "repeats the instructions"
    if not JAPANESE.search(japanese):
        return None
    if JAPANESE.search(english):
        return "Japanese left in"
    if not any(c.isalnum() for c in english):
        return "no words"
    if REFUSAL.search(english):
        return "refusal"
    return None
