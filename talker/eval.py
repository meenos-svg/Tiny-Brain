"""Test Verax's talker the way the app would use it, with a pretend tiny.

For every test chat (things the talker never saw in training):
  - the talker answers; when it writes [tiny: thing kind] it stops,
  - the pretend tiny looks that up in the chat's own cards and puts
    <fact>value</fact> (or <fact>unknown</fact>) after it,
  - the talker carries on.
Scores:
  asked right    every needed fact was asked for with the right thing and kind
  copied exactly every value tiny gave shows up word for word in the reply
  made-up numbers numbers in the reply that neither the user nor tiny gave
Also writes sample replies to open questions and story starts, for reading.

Run:  python eval.py MODEL_DIR TEST.jsonl REPORT.txt [N]
"""
import json
import re
import sys

import sentencepiece as spm
import torch

from talk_format import ASK, END, FACT_CLOSE, FACT_OPEN, prompt

NUM = re.compile(r"\d+(?:[.,]\d+)*")
TAG = re.compile(r"\[tiny:\s*([^\]]*)\]")


def load(model_dir):
    from transformers import LlamaForCausalLM
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LlamaForCausalLM.from_pretrained(model_dir).to(dev).eval()
    sp = spm.SentencePieceProcessor(model_file=f"{model_dir}/tokenizer.model")
    return model, sp, dev


class Talker:
    def __init__(self, model, sp, dev):
        self.model, self.sp, self.dev = model, sp, dev
        self.end_id = sp.piece_to_id(END)

    @torch.no_grad()
    def run(self, text, bank, max_new=120, max_asks=3, temperature=0.0):
        """Answer with the host loop. bank: {(thing, kind): value or None}. Returns the raw reply."""
        ids = [self.sp.bos_id()] + self.sp.encode(text)
        reply, asks = "", 0
        out_ids = []
        for _ in range(max_new):
            # the whole line every step (no cache): slower, but the same on every transformers version
            x = torch.tensor([(ids + out_ids)[-self.model.config.max_position_embeddings:]], device=self.dev)
            logits = self.model(input_ids=x).logits[0, -1].float()
            if temperature > 0:
                nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            else:
                nxt = int(logits.argmax())
            if nxt in (self.end_id, self.sp.eos_id()):
                break
            out_ids.append(nxt)
            reply = self.sp.decode(out_ids)
            i = reply.rfind(ASK)
            if i >= 0 and reply.endswith("]") and FACT_OPEN not in reply[i:]:
                asks += 1
                words = reply[i + len(ASK):-1].strip().lower().split()
                thing, kind = (words[0], " ".join(words[1:])) if words else ("", "")
                v = bank.get((thing, kind))
                fact = f"{FACT_OPEN}{v if v else 'unknown'}{FACT_CLOSE}"
                if asks > max_asks:
                    break
                out_ids += self.sp.encode(fact)
                reply = self.sp.decode(out_ids)
        return reply.strip()


def visible(reply):
    return re.sub(r"\s+", " ", re.sub(r"\[tiny:[^\]]*\]\s*(<fact>.*?</fact>)?", " ", reply)).strip()


def score(row, reply):
    asked = [tuple(m.lower().split(None, 1)) for m in TAG.findall(reply)]
    asked = {(a[0], a[1].strip()) for a in asked if len(a) == 2}
    want = {(f[0], f[1]) for f in row["facts"]}
    vis = visible(reply)
    given = [f[2] for f in row["facts"] if f[2]]
    allowed = set(NUM.findall(row["user"])) | {n for v in given for n in NUM.findall(v)}
    made_up = [n for n in NUM.findall(vis) if n not in allowed]
    return {
        "needs_fact": bool(want),
        "asked_right": want <= asked if want else not asked,
        "copied": all(v in vis for v in given) if given else None,
        "made_up": made_up,
    }


OPEN_QUESTIONS = [
    "hi, how is your day going?", "what should i cook tonight?", "i hurt my back lifting drywall",
    "how heavy is a sheet of plywood?", "can you help me plan tomorrow?", "tell me something nice",
    "what is the population of france?", "why is the sky blue?", "who are you?",
    "should i use oak or pine for a deck?", "i'm stressed about money", "what's 12 times 8?",
]
STORY_STARTS = ["Once upon a time, there was a little dog named", "Tom went to the park and",
                "The old house on the hill"]


def main():
    model_dir, test_path, report = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    model, sp, dev = load(model_dir)
    t = Talker(model, sp, dev)
    rows = [json.loads(l) for l in open(test_path) if l.strip()][:n]
    res, lines = [], []
    for r in rows:
        bank = {(f[0], f[1]): f[2] for f in r["facts"]}
        reply = t.run(prompt([], r["user"]), bank)
        s = score(r, reply)
        res.append(s)
        if len(lines) < 60:
            ok = "ok " if s["asked_right"] and s["copied"] is not False and not s["made_up"] else "BAD"
            lines.append(f"[{ok}] you: {r['user']}\n      verax: {reply}")
    fact_rows = [s for s in res if s["needs_fact"]]
    copy_rows = [s for s in res if s["copied"] is not None]
    no_fact = [s for s in res if not s["needs_fact"]]
    summary = {
        "test chats": len(res),
        "asked right (fact questions)": f"{sum(s['asked_right'] for s in fact_rows)}/{len(fact_rows)}",
        "copied exactly": f"{sum(s['copied'] for s in copy_rows)}/{len(copy_rows)}",
        "no ask when none needed": f"{sum(s['asked_right'] for s in no_fact)}/{len(no_fact)}",
        "replies with made-up numbers": f"{sum(bool(s['made_up']) for s in res)}/{len(res)}",
    }
    out = ["VERAX TALKER TEST", "Test things were never seen in training; every value is made up fresh.", ""]
    out += [f"{k}: {v}" for k, v in summary.items()]
    out += ["", "OPEN QUESTIONS (tiny's bank is empty here, so any fact should be 'unknown')"]
    for q in OPEN_QUESTIONS:
        out.append(f"you: {q}\nverax: {t.run(prompt([], q), {}, temperature=0.7)}\n")
    out += ["STORY STARTS (shows its English)"]
    for s in STORY_STARTS:
        ids = [sp.bos_id()] + sp.encode(s)
        with torch.no_grad():
            g = model.generate(torch.tensor([ids], device=dev), max_new_tokens=80, do_sample=True,
                               temperature=0.7, top_p=0.9, eos_token_id=sp.eos_id())
        out.append(sp.decode(g[0].tolist()) + "\n")
    out += ["TEST CHAT SAMPLES"] + lines
    text = "\n".join(out)
    with open(report, "w") as f:
        f.write(text)
    with open(report.replace(".txt", ".json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(out[:8]))


if __name__ == "__main__":
    main()
