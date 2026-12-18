"""Grow Verax's talker without starting over.

Every new part starts silent, like tiny's child cells with gain 0:
  deeper  - new layers whose two output weights (attention out, MLP down) are
            zero, so each new layer passes its input straight through
  wider   - more channels, heads and inner neurons; every weight that writes
            into the old parts from a new part is zero, and every weight that
            writes into a new channel is zero, so new channels start at 0.
            RMSNorm averages over all channels, so its scale is multiplied by
            sqrt(old/new) and its eps by old/new to cancel the extra zeros.
The grown talker gives the same answers as before (checked below), then the
new parts learn. The word list stays the same; byte pieces mean any new word
can already be spelled.

Head size stays fixed (64), so the width grows by adding heads.

Run:  python grow.py OLD_DIR NEW_DIR SIZE      (SIZE from train.SIZES)
"""
import math
import shutil
import sys

import torch

INIT = 0.02  # spread of new random weights (same as a fresh model)


def _rand(*shape):
    return torch.randn(*shape) * INIT


def grow(old, hidden, layers, heads, ffn):
    """Return a new LlamaForCausalLM that behaves exactly like `old`."""
    from transformers import LlamaConfig, LlamaForCausalLM
    oc = old.config
    h0, l0, n0, f0 = oc.hidden_size, oc.num_hidden_layers, oc.num_attention_heads, oc.intermediate_size
    hd = h0 // n0
    if hidden < h0 or layers < l0 or heads < n0 or ffn < f0:
        raise ValueError("can only grow, not shrink")
    if hidden // heads != hd or hidden % heads:
        raise ValueError(f"head size must stay {hd}: hidden/heads = {hidden}/{heads}")
    conf = LlamaConfig(**{**oc.to_dict(), "hidden_size": hidden, "num_hidden_layers": layers,
                          "num_attention_heads": heads, "num_key_value_heads": heads,
                          "intermediate_size": ffn,
                          # the norm's tiny safety number scales with the width too, so it stays exact
                          "rms_norm_eps": oc.rms_norm_eps * h0 / hidden})
    new = LlamaForCausalLM(conf)
    norm_scale = math.sqrt(h0 / hidden)
    sd_old = old.state_dict()
    sd = {}

    def widen(w, rows, cols, keep_new_rows_zero, keep_new_cols_zero):
        out = torch.zeros(rows, cols) if keep_new_rows_zero and keep_new_cols_zero else _rand(rows, cols)
        if keep_new_rows_zero:
            out[w.shape[0]:, :] = 0
        if keep_new_cols_zero:
            out[:, w.shape[1]:] = 0
        out[:w.shape[0], :w.shape[1]] = w
        return out

    def norm(w):
        out = torch.full((hidden,), float(w.mean()) * norm_scale)
        out[:w.shape[0]] = w * norm_scale
        return out

    sd["model.embed_tokens.weight"] = widen(sd_old["model.embed_tokens.weight"].float(),
                                            oc.vocab_size, hidden, False, True)
    sd["model.norm.weight"] = norm(sd_old["model.norm.weight"].float())

    # where the old layers go: spread the new (silent) ones evenly between them
    slots = [round(i * layers / l0) for i in range(l0)]
    for j in range(layers):
        p = f"model.layers.{j}."
        if j in slots:
            o = f"model.layers.{slots.index(j)}."
            g = lambda k: sd_old[o + k].float()
            sd[p + "input_layernorm.weight"] = norm(g("input_layernorm.weight"))
            sd[p + "post_attention_layernorm.weight"] = norm(g("post_attention_layernorm.weight"))
            for k in ("q_proj", "k_proj", "v_proj"):
                sd[p + f"self_attn.{k}.weight"] = widen(g(f"self_attn.{k}.weight"), heads * hd, hidden, False, False)
            sd[p + "self_attn.o_proj.weight"] = widen(g("self_attn.o_proj.weight"), hidden, heads * hd, True, True)
            sd[p + "mlp.gate_proj.weight"] = widen(g("mlp.gate_proj.weight"), ffn, hidden, False, False)
            sd[p + "mlp.up_proj.weight"] = widen(g("mlp.up_proj.weight"), ffn, hidden, False, False)
            sd[p + "mlp.down_proj.weight"] = widen(g("mlp.down_proj.weight"), hidden, ffn, True, True)
        else:  # a new silent layer: reads like any layer, writes nothing yet
            sd[p + "input_layernorm.weight"] = torch.ones(hidden)
            sd[p + "post_attention_layernorm.weight"] = torch.ones(hidden)
            for k in ("q_proj", "k_proj", "v_proj"):
                sd[p + f"self_attn.{k}.weight"] = _rand(heads * hd, hidden)
            sd[p + "self_attn.o_proj.weight"] = torch.zeros(hidden, heads * hd)
            sd[p + "mlp.gate_proj.weight"] = _rand(ffn, hidden)
            sd[p + "mlp.up_proj.weight"] = _rand(ffn, hidden)
            sd[p + "mlp.down_proj.weight"] = torch.zeros(hidden, ffn)
    missing, unexpected = new.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("lm_head.weight")]  # tied to the word table
    if missing or unexpected:
        raise RuntimeError(f"grow: missing {missing}, unexpected {unexpected}")
    new.tie_weights()
    return new


@torch.no_grad()
def check_same(old, new, vocab, n=4, length=48):
    """Largest change in the next-word odds after growing (should be ~0)."""
    old.eval(), new.eval()
    x = torch.randint(3, vocab, (n, length), generator=torch.Generator().manual_seed(0))
    a = torch.log_softmax(old(input_ids=x).logits.float(), -1)
    b = torch.log_softmax(new(input_ids=x).logits.float(), -1)
    same_pick = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    return (a - b).abs().max().item(), same_pick


def main():
    from transformers import LlamaForCausalLM
    from train import SIZES
    old_dir, new_dir, size = sys.argv[1], sys.argv[2], sys.argv[3]
    old = LlamaForCausalLM.from_pretrained(old_dir).float()
    new = grow(old, *SIZES[size])
    diff, same = check_same(old, new, old.config.vocab_size)
    print(f"grew {sum(p.numel() for p in old.parameters()) / 1e6:.1f}M -> "
          f"{sum(p.numel() for p in new.parameters()) / 1e6:.1f}M parameters")
    print(f"no-op check: biggest change in log-odds {diff:.2e}, same top word {same:.1%}")
    new.save_pretrained(new_dir, safe_serialization=True)
    for f in ("tokenizer.model", "tokenizer_config.json"):
        shutil.copy(f"{old_dir}/{f}", f"{new_dir}/{f}")


if __name__ == "__main__":
    main()
