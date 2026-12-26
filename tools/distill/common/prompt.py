"""The prompt and line format of the app (Translator.kt). Keep the two the same.

Testing and training must both use this file, or the model learns a format the phone never sends.
"""
import re

SYSTEM = """Translate these Japanese manga lines into natural, idiomatic English.
They are in reading order and form one scene. A sentence may continue onto the next line.
Infer unstated subjects from context, and do not add facts.
Words used to address someone are names: romanize them and keep -san, -kun, -chan.
Match the tone, including rudeness. Never censor or soften.
Output one line per input line, keeping its number like "1.". Translations only."""

# CAT was made for this one instruction and no system message. fishon.cpp sends it the same way.
CAT = "Translate the following Japanese text into English.\n\n"

ROW = re.compile(r"\s*(\d+)[.):]\s*(.+)")


def messages(text, style="app"):
    """The chat messages for one request. style is "app" (our system prompt) or "cat"."""
    if style == "cat":
        return [{"role": "user", "content": CAT + text}]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def number(lines):
    return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))


def parse(reply, count):
    """The translations in order, or None if the numbers don't match."""
    found = {}
    for row in reply.splitlines():
        match = ROW.fullmatch(row)
        if match:
            found[int(match[1])] = match[2].strip()
    if set(found) != set(range(1, count + 1)):
        return None
    return [found[i] for i in range(1, count + 1)]
