"""Turning text into tokens for Verax's talker, with a learn/skip mask.

The talker only learns from its own words. It does not learn from:
  - the user's turns (it reads them, but isn't graded on them),
  - tiny's values inside <fact>...</fact> (those come from the bank, never
    from the talker; this is what keeps facts out of its weights).
Stories are learned in full.

Newlines are turned into spaces, so a chat in the model's eyes is:
  <|user|> how heavy is steel? <|verax|> [tiny: steel density]<fact>7850 kg/m3</fact> It is 7850 kg/m3.<|end|>
"""
import re

import numpy as np

USER, VERAX, END = "<|user|>", "<|verax|>", "<|end|>"
FACT_OPEN, FACT_CLOSE, ASK = "<fact>", "</fact>", "[tiny:"
SPECIALS = [USER, VERAX, END, FACT_OPEN, FACT_CLOSE, ASK]
_SPLIT = re.compile(r"(<\|user\|>|<\|verax\|>|<\|end\|>|<fact>.*?</fact>)")


def clean(text):
    return re.sub(r"\s*\n\s*", " ", text).strip()


def chat_segments(text):
    """Chat text -> [(piece, learn?)]."""
    segs, learn = [], False
    for piece in _SPLIT.split(clean(text)):
        if not piece:
            continue
        if piece == USER:
            segs.append((piece, False))
            learn = False
        elif piece == VERAX:
            segs.append((piece, False))
            learn = True
        elif piece.startswith(FACT_OPEN):
            segs.append((piece, False))
        elif piece == END:
            segs.append((piece, True))
            learn = False
        else:
            segs.append((piece, learn))
    return segs


def encode_chat(sp, text):
    ids, mask = [sp.bos_id()], [0]
    for piece, learn in chat_segments(text):
        t = sp.encode(piece)
        ids += t
        mask += [1 if learn else 0] * len(t)
    ids.append(sp.eos_id())
    mask.append(0)
    return ids, mask


def encode_chats(sp, texts):
    ids, mask = [], []
    for t in texts:
        a, b = encode_chat(sp, t)
        ids += a
        mask += b
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)


def encode_stories(sp, stories, chunk=20000):
    parts = []
    for i in range(0, len(stories), chunk):
        batch = [clean(s) for s in stories[i:i + chunk]]
        for t in sp.encode(batch, num_threads=8):
            parts.append(np.array([sp.bos_id()] + t + [sp.eos_id()], dtype=np.uint16))
    ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    return ids, np.ones(len(ids), dtype=np.uint8)


def prompt(history, question):
    """Text the host gives the talker before it answers.
    history: list of (user, verax_reply) pairs already said, replies with their facts."""
    s = "".join(f"{USER} {u} {VERAX} {r}{END} " for u, r in history)
    return f"{s}{USER} {question} {VERAX}"
