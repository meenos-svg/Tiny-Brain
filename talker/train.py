"""Train Verax's talker from scratch (random start, own word list).

Steps, all in one run:
  1. word list: train a SentencePiece tokenizer on the stories + chats
  2. tokens: turn everything into token arrays with a learn/skip mask
  3. train a small Llama-shaped model (llama.cpp can run it on the phone)
     part 1 = stories only (learn English)
     part 2 = mix of chats (teacher + team practice) with some stories kept in
  4. save a Hugging Face folder that convert_hf_to_gguf.py can turn into a GGUF

Run:  python train.py CONFIG.json
See SIZES below and the Kaggle notebook for the settings.
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
import sentencepiece as spm
import torch

from talk_format import SPECIALS, encode_chats, encode_stories

SIZES = {  # name: (hidden, layers, heads, ffn); heads are always 64 wide so each size can grow into the next
    "micro": (128, 4, 2, 352),     # ~1.9M with an 8k word list, for a quick check
    "small": (192, 6, 3, 512),     # ~4.2M
    "base":  (384, 8, 6, 1024),    # ~17M, the plan's "about 15M"
    "large": (512, 12, 8, 1408),   # ~43M, if Kaggle time allows
}

DEFAULTS = {
    "size": "base",
    "vocab": 8192,
    "ctx": 512,
    "batch": 64,
    "lr": 1e-3,
    "min_lr": 1e-4,
    "warmup": 300,
    "steps": 60000,               # upper bound; max_minutes usually ends the run first
    "max_minutes": 240,
    "story_part": 0.6,           # share of the run spent on stories only
    "mix": {"stories": 0.2, "teacher": 0.4, "team": 0.4},
    "stories": [],               # TinyStories-style .txt files, stories split by <|endoftext|>
    "max_stories": 0,            # 0 = all
    "teacher": [],               # teacher_chats.py output (.jsonl)
    "team": "",                  # team_data.py team-train.jsonl
    "val_stories": "",
    "val_team": "",
    "out": "verax-talker",
    "grow_from": "",             # a saved talker folder: keep its word list, grow it to "size", carry on
    "seed": 1,
    "eval_every": 500,
    "save_minutes": 20,
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_stories(paths, limit=0):
    out = []
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            for s in f.read().split("<|endoftext|>"):
                s = s.strip()
                if len(s) > 20:
                    out.append(s)
                    if limit and len(out) >= limit:
                        return out
    return out


def read_jsonl(paths):
    out = []
    for p in paths if isinstance(paths, list) else [paths]:
        if p and os.path.exists(p):
            with open(p) as f:
                out += [json.loads(l)["text"] for l in f if l.strip()]
    return out


def train_tokenizer(out_dir, stories, chats, vocab):
    sample_path = os.path.join(out_dir, "tok-sample.txt")
    rng = random.Random(0)
    lines = rng.sample(stories, min(len(stories), 300000)) + chats[:100000]
    with open(sample_path, "w") as f:
        for s in lines:
            f.write(s.replace("\n", " ") + "\n")
    spm.SentencePieceTrainer.train(
        input=sample_path, model_prefix=os.path.join(out_dir, "tokenizer"), vocab_size=vocab,
        model_type="bpe", character_coverage=1.0, byte_fallback=True, split_digits=True,
        add_dummy_prefix=False, normalization_rule_name="identity", remove_extra_whitespaces=False,
        user_defined_symbols=SPECIALS, unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
        input_sentence_size=2000000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4,
        max_sentence_length=8192)
    os.remove(sample_path)
    return spm.SentencePieceProcessor(model_file=os.path.join(out_dir, "tokenizer.model"))


class Source:
    """Random windows from one token array; the target mask says what to learn."""

    def __init__(self, ids, mask, ctx):
        self.ids = torch.from_numpy(ids.astype(np.int32))
        self.mask = torch.from_numpy(mask.astype(np.bool_))
        self.ctx = ctx
        if len(self.ids) <= ctx + 1:  # tiny sets: repeat so a window fits
            reps = (ctx + 2) // max(1, len(self.ids)) + 1
            self.ids, self.mask = self.ids.repeat(reps), self.mask.repeat(reps)

    def batch(self, n, gen):
        starts = torch.randint(0, len(self.ids) - self.ctx - 1, (n,), generator=gen)
        x = torch.stack([self.ids[s:s + self.ctx] for s in starts]).long()
        m = torch.stack([self.mask[s:s + self.ctx] for s in starts])
        # labels line up with the input; the model shifts them by one itself
        return x, torch.where(m, x, torch.full_like(x, -100))


def make_model(cfg, sp):
    from transformers import LlamaConfig, LlamaForCausalLM
    h, layers, heads, ffn = SIZES[cfg["size"]]
    conf = LlamaConfig(
        vocab_size=sp.get_piece_size(), hidden_size=h, intermediate_size=ffn, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=heads, max_position_embeddings=cfg["ctx"],
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        bos_token_id=sp.bos_id(), eos_token_id=sp.eos_id(), pad_token_id=None)
    torch.manual_seed(cfg["seed"])
    return LlamaForCausalLM(conf)  # random start: no borrowed weights


def save(model, out_dir, sp, cfg, note):
    model.save_pretrained(out_dir, safe_serialization=True)
    tok_cfg = {"tokenizer_class": "LlamaTokenizer", "add_bos_token": True, "add_eos_token": False,
               "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "legacy": False,
               "add_prefix_space": False, "model_max_length": cfg["ctx"],
               # so llama.cpp (the phone) treats the chat marks as single tokens
               "added_tokens_decoder": {str(sp.piece_to_id(t)): {"content": t, "special": t != "[tiny:"}
                                        for t in SPECIALS}}
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tok_cfg, f, indent=1)
    with open(os.path.join(out_dir, "train-state.json"), "w") as f:
        json.dump({"note": note, "config": cfg}, f, indent=1)


@torch.no_grad()
def val_loss(model, src, dev, gen, n=8, bs=16):
    if src is None:
        return float("nan")
    model.eval()
    tot = 0.0
    for _ in range(n):
        x, y = src.batch(bs, gen)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            tot += model(input_ids=x.to(dev), labels=y.to(dev)).loss.item()
    model.train()
    return tot / n


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            cfg.update(json.load(f))
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    stories = read_stories(cfg["stories"], cfg["max_stories"])
    teacher = read_jsonl(cfg["teacher"])
    team = read_jsonl(cfg["team"])
    log(f"stories {len(stories):,}  teacher chats {len(teacher):,}  team chats {len(team):,}")

    if cfg["grow_from"]:  # same word list as the talker we grow from
        import shutil
        shutil.copy(os.path.join(cfg["grow_from"], "tokenizer.model"), os.path.join(out, "tokenizer.model"))
        sp = spm.SentencePieceProcessor(model_file=os.path.join(out, "tokenizer.model"))
    else:
        sp = train_tokenizer(out, stories, teacher + team, cfg["vocab"])
    log("word list:", sp.get_piece_size(), "pieces")

    srcs = {}
    if stories:
        srcs["stories"] = Source(*encode_stories(sp, stories), cfg["ctx"])
    if teacher:
        srcs["teacher"] = Source(*encode_chats(sp, teacher), cfg["ctx"])
    if team:
        srcs["team"] = Source(*encode_chats(sp, team), cfg["ctx"])
    for k, s in srcs.items():
        log(f"{k}: {len(s.ids):,} tokens, {int(s.mask.sum()):,} learned")
    del stories, teacher, team
    vs = read_stories([cfg["val_stories"]], 4000) if cfg["val_stories"] else []
    val_st = Source(*encode_stories(sp, vs), cfg["ctx"]) if vs else None
    vt = read_jsonl(cfg["val_team"])
    val_tm = Source(*encode_chats(sp, vt), cfg["ctx"]) if vt else None

    mix = {k: v for k, v in cfg["mix"].items() if k in srcs}
    tot = sum(mix.values())
    mix = {k: v / tot for k, v in mix.items()}
    first = "stories" if "stories" in srcs else None
    log("part 2 mix:", {k: round(v, 2) for k, v in mix.items()})

    if cfg["grow_from"]:
        from transformers import LlamaForCausalLM
        from grow import check_same, grow
        old = LlamaForCausalLM.from_pretrained(cfg["grow_from"]).float()
        model = grow(old, *SIZES[cfg["size"]])
        diff, same = check_same(old, model, old.config.vocab_size)
        log(f"grew from {cfg['grow_from']}: no-op check, biggest log-odds change {diff:.1e}, same top word {same:.1%}")
        first = None  # a grown talker already knows English: go straight to the mix
        del old
        model = model.to(dev)
    else:
        model = make_model(cfg, sp).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: {cfg['size']}, {n_params / 1e6:.1f}M parameters, "
        + ("grown from " + cfg["grow_from"] if cfg["grow_from"] else "random start"))
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.95), fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    gen = torch.Generator().manual_seed(cfg["seed"])
    vgen = torch.Generator().manual_seed(99)
    rng = random.Random(cfg["seed"])

    t0 = last_save = time.time()
    step, history = 0, []
    model.train()
    while True:
        mins = (time.time() - t0) / 60
        progress = max(step / cfg["steps"], mins / cfg["max_minutes"])
        if progress >= 1:
            break
        if step < cfg["warmup"]:
            lr = cfg["lr"] * (step + 1) / cfg["warmup"]
        else:
            lr = cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))
        for g in opt.param_groups:
            g["lr"] = lr
        if first and progress < cfg["story_part"]:
            name = first
        else:
            name = rng.choices(list(mix), weights=list(mix.values()))[0]
        x, y = srcs[name].batch(cfg["batch"], gen)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = model(input_ids=x.to(dev, non_blocking=True), labels=y.to(dev, non_blocking=True)).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % cfg["eval_every"] == 0 or step == 1:
            vs_l, vt_l = val_loss(model, val_st, dev, vgen), val_loss(model, val_tm, dev, vgen)
            tok_s = step * cfg["batch"] * cfg["ctx"] / max(1, time.time() - t0)
            history.append({"step": step, "min": round(mins, 1), "train": round(loss.item(), 3),
                            "val_stories": round(vs_l, 3), "val_team": round(vt_l, 3), "lr": lr})
            log(f"step {step}  {mins:.0f} min  {name}  loss {loss.item():.3f}  "
                f"val stories {vs_l:.3f}  val team {vt_l:.3f}  {tok_s / 1000:.0f}k tokens/s")
        if (time.time() - last_save) / 60 > cfg["save_minutes"]:
            save(model, out, sp, cfg, f"checkpoint at step {step}")
            last_save = time.time()
    save(model, out, sp, cfg, f"finished at step {step}")
    with open(os.path.join(out, "train-log.json"), "w") as f:
        json.dump({"params": n_params, "steps": step, "minutes": round((time.time() - t0) / 60, 1),
                   "tokens_seen": step * cfg["batch"] * cfg["ctx"], "history": history}, f, indent=1)
    log(f"saved to {out}: {step} steps, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
