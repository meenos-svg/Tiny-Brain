"""Verax's judge: a small model, built from scratch, that checks a talker reply against
what tiny gave before you see it.

It shares only the talker's word list (so the phone needs one tokenizer). Its weights
start random, separate from the talker's, so it doesn't share the talker's blind spots.
It reads a finished turn and writes a verdict after " check:" (see judge_data.py):
    <|user|> ... <|verax|> [tiny: oak weight]<fact>23 pounds</fact> Oak is 32 pounds.<|end|> check: changed 32 pounds

It trains alongside the talker in the same Kaggle run:
  part A (second GPU, while the talker trains): scripted good chats, and copies broken on purpose
  part B (after the talker is done): the talker's own replies, labelled with the test's
          answer key, plus its good replies broken on purpose; some scripted ones are kept in

Commands:
  python judge.py train CONFIG.json
  python judge.py replies TALKER_DIR CHATS.jsonl OUT.jsonl N [SAMPLE_SHARE]
  python judge.py label REPLIES.jsonl OUT.jsonl [SEED] [test]
  python judge.py test JUDGE_DIR REPORT.txt NAME=SET.jsonl [NAME=SET.jsonl ...]
"""
import json
import math
import os
import random
import sys
import time

import sentencepiece as spm
import torch

from judge_data import PROBLEMS, examples_from, first_kind, oracle, render, rule_check, verdict
from talk_format import ASK, END, FACT_CLOSE, FACT_OPEN, clean, prompt

CHECK = " check:"
DEFAULTS = {
    "size": "small",          # train.SIZES; ~4.2M with the 8k word list
    "talker": "",             # talker folder: its tokenizer.model is the judge's word list
    "data": {},               # {path.jsonl: share}
    "out": "verax-judge",
    "resume": "",             # a judge folder to carry on from (part B)
    "max_minutes": 60,
    "steps": 200000,
    "batch": 64,
    "ctx": 512,
    "lr": 1e-3,
    "min_lr": 1e-4,
    "warmup": 300,
    "seed": 3,
    "val": "",                # examples to watch while training
    "eval_every": 500,
    "save_minutes": 15,
}


def log(*a):
    print(time.strftime("%H:%M:%S"), "[judge]", *a, flush=True)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_jsonl(path, n=0):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if n and len(out) >= n:
                    break
    return out


def wait_for_tokenizer(talker_dir, minutes=120):
    """Part A starts while the talker is still making its word list."""
    path = os.path.join(talker_dir, "tokenizer.model")
    t0 = time.time()
    while time.time() - t0 < minutes * 60:
        if os.path.exists(path):
            time.sleep(10)  # let the write finish
            try:
                return spm.SentencePieceProcessor(model_file=path)
            except Exception:
                pass
        time.sleep(15)
    raise SystemExit(f"no word list at {path} after {minutes} min")


def encode_example(sp, text, verdict_text, ctx):
    head = [sp.bos_id()] + sp.encode(clean(text)) + sp.encode(CHECK)
    tail = sp.encode(" " + verdict_text) + [sp.eos_id()]
    head = head[-(ctx - len(tail)):]
    return head + tail, len(head)


def pad_batch(seqs, pad=0):
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return x, att


@torch.no_grad()
def step_logits(model, seqs, dev):
    """Next-word logits for each sequence (right padding, whole line each step)."""
    x, att = pad_batch(seqs)
    out = model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits
    last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    return out[torch.arange(len(seqs), device=dev), last].float()


# ---------- the judge's verdicts ----------

@torch.no_grad()
def judge_many(model, sp, dev, texts, batch=128, max_new=24, ctx=512):
    model.eval()
    verdicts = []
    for b in range(0, len(texts), batch):
        seqs = [([sp.bos_id()] + sp.encode(clean(t)) + sp.encode(CHECK))[-(ctx - max_new):]
                for t in texts[b:b + batch]]
        outs = [[] for _ in seqs]
        live = list(range(len(seqs)))
        for _ in range(max_new):
            if not live:
                break
            lg = step_logits(model, [seqs[i] + outs[i] for i in live], dev)
            nxt = lg.argmax(-1).tolist()
            still = []
            for i, t in zip(live, nxt):
                if t == sp.eos_id():
                    continue
                outs[i].append(t)
                still.append(i)
            live = still
        verdicts += [sp.decode(o).strip() or "ok" for o in outs]
    return verdicts


# ---------- the talker's own replies (batched host loop with a pretend tiny) ----------

@torch.no_grad()
def talker_replies(model, sp, dev, rows, batch=96, max_new=110, max_asks=3, temperature=0.0, seed=0):
    """Same host loop as eval.py, many chats at once. rows: dicts with user, facts."""
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    end_id = sp.piece_to_id(END)
    ctx = model.config.max_position_embeddings
    replies = []
    for b in range(0, len(rows), batch):
        part = rows[b:b + batch]
        banks = [{(f[0], f[1]): f[2] for f in r["facts"]} for r in part]
        seqs = [[sp.bos_id()] + sp.encode(prompt([], r["user"])) for r in part]
        outs = [[] for _ in part]
        n_asks = [0] * len(part)
        live = list(range(len(part)))
        for _ in range(max_new):
            if not live:
                break
            lg = step_logits(model, [(seqs[i] + outs[i])[-ctx:] for i in live], dev)
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(lg / temperature, -1), 1, generator=gen)[:, 0].tolist()
            else:
                nxt = lg.argmax(-1).tolist()
            still = []
            for i, t in zip(live, nxt):
                if t in (end_id, sp.eos_id()):
                    continue
                outs[i].append(t)
                text = sp.decode(outs[i])
                j = text.rfind(ASK)
                if j >= 0 and text.endswith("]") and FACT_OPEN not in text[j:]:
                    n_asks[i] += 1
                    if n_asks[i] > max_asks:
                        continue
                    w = text[j + len(ASK):-1].strip().lower().split()
                    key = (w[0], " ".join(w[1:])) if w else ("", "")
                    v = banks[i].get(key)
                    outs[i] += sp.encode(f"{FACT_OPEN}{v if v else 'unknown'}{FACT_CLOSE}")
                still.append(i)
            live = still
        replies += [sp.decode(o).strip() for o in outs]
    return replies


# ---------- training ----------

class Examples:
    def __init__(self, sp, rows, ctx):
        self.items = [encode_example(sp, r["text"], r["verdict"], ctx) for r in rows]

    def batch(self, n, rng):
        pick = [self.items[rng.randrange(len(self.items))] for _ in range(n)]
        x, att = pad_batch([p[0] for p in pick])
        y = x.clone()
        for i, (s, h) in enumerate(pick):
            y[i, :h] = -100
            y[i, len(s):] = -100
        return x, att, y


@torch.no_grad()
def quick_val(model, sp, dev, rows):
    vs = judge_many(model, sp, dev, [r["text"] for r in rows])
    model.train()
    flag = sum((v != "ok") == (r["verdict"] != "ok") for v, r in zip(vs, rows)) / len(rows)
    exact = sum(first_kind(v) == first_kind(r["verdict"]) for v, r in zip(vs, rows)) / len(rows)
    return flag, exact


def train(cfg_path):
    from train import make_model, save
    cfg = dict(DEFAULTS)
    with open(cfg_path) as f:
        cfg.update(json.load(f))
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    dev = device()
    log("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    sp = wait_for_tokenizer(cfg["talker"])
    import shutil
    shutil.copy(os.path.join(cfg["talker"], "tokenizer.model"), os.path.join(out, "tokenizer.model"))

    srcs, shares = {}, {}
    for path, share in cfg["data"].items():
        rows = read_jsonl(path)
        if rows:
            srcs[path] = Examples(sp, rows, cfg["ctx"])
            shares[path] = share
            log(f"{os.path.basename(path)}: {len(rows):,} examples, share {share}")
    names = list(srcs)
    weights = [shares[n] for n in names]
    val = read_jsonl(cfg["val"], 400) if cfg["val"] else []

    if cfg["resume"]:
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(cfg["resume"]).float().to(dev)
        log("carrying on from", cfg["resume"])
    else:
        model = make_model({"size": cfg["size"], "ctx": cfg["ctx"], "seed": cfg["seed"]}, sp).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"judge: {n_params / 1e6:.1f}M parameters")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    rng = random.Random(cfg["seed"])
    t0 = last_save = time.time()
    step, history = 0, []
    model.train()
    while True:
        mins = (time.time() - t0) / 60
        progress = max(step / cfg["steps"], mins / cfg["max_minutes"])
        if progress >= 1:
            break
        warm = 0 if cfg["resume"] else cfg["warmup"]
        if step < warm:
            lr = cfg["lr"] * (step + 1) / warm
        else:
            lr = cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = lr
        name = rng.choices(names, weights=weights)[0]
        x, att, y = srcs[name].batch(cfg["batch"], rng)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = model(input_ids=x.to(dev), attention_mask=att.to(dev), labels=y.to(dev)).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % cfg["eval_every"] == 0 or step == 1:
            flag, exact = quick_val(model, sp, dev, val) if val else (float("nan"), float("nan"))
            history.append({"step": step, "min": round(mins, 1), "loss": round(loss.item(), 4),
                            "val_flag": round(flag, 3), "val_kind": round(exact, 3)})
            log(f"step {step}  {mins:.0f} min  loss {loss.item():.4f}  "
                f"val: right flag {flag:.1%}, right problem {exact:.1%}")
        if (time.time() - last_save) / 60 > cfg["save_minutes"]:
            save(model, out, sp, cfg, f"judge checkpoint at step {step}")
            last_save = time.time()
    save(model, out, sp, cfg, f"judge finished at step {step}")
    with open(os.path.join(out, "train-log.json"), "w") as f:
        json.dump({"params": n_params, "steps": step, "minutes": round((time.time() - t0) / 60, 1),
                   "history": history}, f, indent=1)
    log(f"saved to {out}: {step} steps")


# ---------- commands ----------

def load(model_dir):
    from transformers import LlamaForCausalLM
    dev = device()
    model = LlamaForCausalLM.from_pretrained(model_dir).to(dev).eval()
    sp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir, "tokenizer.model"))
    return model, sp, dev


def cmd_replies(talker_dir, chats, out_path, n, sample_share=0.5):
    """The talker answers team chats; half greedy (as on the phone), half sampled (more slip-ups)."""
    model, sp, dev = load(talker_dir)
    rows = read_jsonl(chats, n)
    k = int(len(rows) * sample_share)
    t0 = time.time()
    reps = talker_replies(model, sp, dev, rows[:k], temperature=0.8, seed=1) if k else []
    reps += talker_replies(model, sp, dev, rows[k:])
    with open(out_path, "w") as f:
        for i, (r, rep) in enumerate(zip(rows, reps)):
            f.write(json.dumps({"user": r["user"], "reply": rep, "facts": r["facts"],
                                "sampled": i < k}) + "\n")
    log(f"{len(reps)} talker replies in {time.time() - t0:.0f} s -> {out_path}")


def cmd_label(replies_path, out_path, seed=5, pool="train"):
    """Talker replies -> judge examples: each labelled by the answer key, and good ones also
    broken on purpose (so the judge sees the talker's own wording with every kind of problem)."""
    from judge_data import THINGS
    THINGS["pool"] = pool  # swapped-in things for the test set come from the test things only
    rows = read_jsonl(replies_path)
    rng = random.Random(seed)
    ex, good = [], []
    for r in rows:
        facts = [tuple(f) for f in r["facts"]]
        probs = oracle(r["user"], r["reply"], facts)
        ex.append({"text": render(r["user"], r["reply"]), "verdict": verdict(probs), "source": "talker"})
        if not probs:
            good.append(r)
    ex += [e for e in examples_from(good, rng, keep_good=0.0, source="talker")]
    rng.shuffle(ex)
    with open(out_path, "w") as f:
        for e in ex:
            f.write(json.dumps(e) + "\n")
    nat = [e for e in ex if e["source"] == "talker"]
    bad = sum(e["verdict"] != "ok" for e in nat)
    log(f"{out_path}: {len(ex)} examples; the talker's own replies: {len(nat)}, {bad} with a problem")


def cmd_test(judge_dir, report, sets):
    model, sp, dev = load(judge_dir)
    lines = ["VERAX JUDGE TEST",
             "Things in these chats were never seen in training. 'caught' = flagged as a problem at all.",
             "rules = plain code (numbers must come from you or tiny, values copied exactly, asks name",
             "a thing and kind you said). both = flagged by rules OR judge.", ""]
    summary, samples = {}, []
    for name, path in sets:
        src = None
        if not path.endswith(".jsonl") and ":" in path:  # path:source keeps only that source
            path, src = path.rsplit(":", 1)
        rows = [r for r in read_jsonl(path) if src is None or r.get("source") == src]
        if not rows:
            continue
        texts = [r["text"] for r in rows]
        jv = judge_many(model, sp, dev, texts)
        rv = []
        for t in texts:
            u = t.split("<|verax|>")[0].replace("<|user|>", "").strip()
            rep = t.split("<|verax|>", 1)[1].replace("<|end|>", "").strip()
            rv.append(verdict(rule_check(u, rep)))
        by = {}
        for r, j, ru in zip(rows, jv, rv):
            k = first_kind(r["verdict"])
            d = by.setdefault(k, {"n": 0, "rules": 0, "judge": 0, "both": 0, "judge_named": 0})
            d["n"] += 1
            jf, rf = j != "ok", ru != "ok"
            if k == "ok":  # false alarms
                d["rules"] += rf
                d["judge"] += jf
                d["both"] += jf or rf
            else:
                d["rules"] += rf
                d["judge"] += jf
                d["both"] += jf or rf
                d["judge_named"] += first_kind(j) == k
            if len(samples) < 80 and (jf != (k != "ok") or rf != (k != "ok")):
                samples.append(f"[{name}] want: {r['verdict']} | judge: {j} | rules: {ru}\n   {r['text']}")
        lines.append(f"== {name} ({len(rows)} chats) ==")
        lines.append(f"{'problem':<17}{'chats':>6}{'rules':>8}{'judge':>8}{'both':>8}{'judge named it':>16}")
        tot = {"n": 0, "rules": 0, "judge": 0, "both": 0}
        for k in ["ok"] + PROBLEMS:
            if k not in by:
                continue
            d = by[k]
            pct = lambda x: f"{x / d['n']:.0%}"
            label = "ok (false alarm)" if k == "ok" else k
            named = "" if k == "ok" else pct(d["judge_named"])
            lines.append(f"{label:<17}{d['n']:>6}{pct(d['rules']):>8}{pct(d['judge']):>8}{pct(d['both']):>8}{named:>16}")
            if k != "ok":
                for x in tot:
                    tot[x] += d[x]
        if tot["n"]:
            ok = by.get("ok", {"n": 0, "rules": 0, "judge": 0, "both": 0})
            lines.append(f"{'ALL problems':<17}{tot['n']:>6}{tot['rules'] / tot['n']:>8.0%}"
                         f"{tot['judge'] / tot['n']:>8.0%}{tot['both'] / tot['n']:>8.0%}")
            summary[name] = {"problems": tot["n"], "caught_rules": round(tot["rules"] / tot["n"], 3),
                             "caught_judge": round(tot["judge"] / tot["n"], 3),
                             "caught_both": round(tot["both"] / tot["n"], 3),
                             "good": ok["n"],
                             "false_alarm_rules": round(ok["rules"] / max(1, ok["n"]), 3),
                             "false_alarm_judge": round(ok["judge"] / max(1, ok["n"]), 3),
                             "false_alarm_both": round(ok["both"] / max(1, ok["n"]), 3)}
        lines.append("")
    lines += ["WHERE THEY DISAGREE WITH THE ANSWER (first 80)"] + samples
    with open(report, "w") as f:
        f.write("\n".join(lines))
    with open(report.replace(".txt", ".json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n".join(lines[:60]))


def main():
    c = sys.argv[1]
    if c == "train":
        train(sys.argv[2])
    elif c == "replies":
        cmd_replies(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]),
                    float(sys.argv[6]) if len(sys.argv) > 6 else 0.5)
    elif c == "label":
        cmd_label(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 5,
                  "test" if len(sys.argv) > 5 and sys.argv[5] == "test" else "train")
    elif c == "test":
        cmd_test(sys.argv[2], sys.argv[3], [a.split("=", 1) for a in sys.argv[4:]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
