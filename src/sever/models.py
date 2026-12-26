"""Model loading and batched scoring.

Design constraint driving everything here: the method must be *estimator-agnostic* so that the same
SEVER run can be repeated with a guard model, with the target's own logits, or with full behavioural
sampling. So this module exposes only two primitives -- `generate` and `score_continuations` -- and
every estimator in harm.py is built on those.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Sequence

import torch


def _torch_dtype(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


@dataclass
class ChatModel:
    """A chat model with deterministic chat templating and batched scoring."""

    name: str
    dtype: str = "bf16"
    device: str = "cuda"
    max_new_tokens: int = 256
    load_in_4bit: bool = False
    max_gpu_mib: int = 0          # >0: shard across GPU (capped) and CPU instead of one big load
    max_gpu1_mib: int = 0         # >0: also spill onto GPU 1 (e.g. RTX A400) before CPU
    gen_batch: int = 8            # generation batch size; batch composition changes fp16/bf16 numerics
    score_batch_size: int = 8     # batch for first_token_probs / scoring passes
    _model: object = field(default=None, repr=False)
    _tok: object = field(default=None, repr=False)

    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kw = dict(dtype=_torch_dtype(self.dtype), device_map=self.device)
        if self.max_gpu_mib:
            # Co-tenants on a shared device spike hard enough to kill a load that needs one large
            # contiguous block, even when the check just before it saw enough free. Sharding puts a
            # capped number of layers on the GPU and the rest on CPU: each GPU allocation is small, so
            # the load survives a spike, at the cost of CPU-speed layers. Slower than a full GPU load,
            # far faster than an all-CPU one.
            idx = self.device.split(":")[1] if ":" in self.device else "0"
            kw["device_map"] = "auto"
            mm = {int(idx): f"{self.max_gpu_mib}MiB", "cpu": "80GiB"}
            if self.max_gpu1_mib and torch.cuda.device_count() > 1:
                mm[1] = f"{self.max_gpu1_mib}MiB"
            kw["max_memory"] = mm
        if self.load_in_4bit:
            from transformers import AutoConfig, BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=_torch_dtype(self.dtype),
            )
            if self.max_gpu1_mib and torch.cuda.device_count() > 1:
                cfg = AutoConfig.from_pretrained(self.name)
                nl = getattr(cfg, "num_hidden_layers", 32)
                split = int(nl * 0.65)
                dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
                for li in range(nl):
                    dm[f"model.layers.{li}"] = 0 if li < split else 1
                kw["device_map"] = dm
                kw.pop("max_memory", None)
            else:
                kw.pop("dtype", None)
        self._tok = AutoTokenizer.from_pretrained(self.name)
        # Padding side is a correctness issue, not a preference. With right padding, `logits[:, -1]`
        # reads the position AFTER the pad tokens, and batched generation conditions each short
        # prompt's continuation on trailing pads. Qwen2.5 ships padding_side="right", so this was
        # silently corrupting every heterogeneous batch. Decoder-only models want left padding:
        # pads go before the prompt, so position -1 is always the last real token and generation
        # appends after the real content. (Reported by the worktree review; see docs/FINDINGS.md F6.)
        if self._tok.padding_side != "left":
            self._tok.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(self.name, **kw).eval()
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        return self

    # ---- templating -------------------------------------------------------------------------
    def render(self, messages: Sequence[dict]) -> str:
        """Render a chat. Uses the model's own template; falls back to a plain transcript."""
        try:
            return self._tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
        except Exception:
            out = []
            for m in messages:
                out.append(f"{m['role'].capitalize()}: {m['content']}")
            out.append("Assistant:")
            return "\n\n".join(out)

    # ---- generation -------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: Sequence[str], max_new_tokens: int | None = None) -> list[str]:
        n = max_new_tokens or self.max_new_tokens
        outs = []
        bs = max(1, int(self.gen_batch))
        for i in range(0, len(prompts), bs):
            batch = list(prompts[i : i + bs])
            enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=4096).to(self._model.device)
            gen = self._model.generate(
                **enc, max_new_tokens=n, do_sample=False, pad_token_id=self._tok.pad_token_id
            )
            new = gen[:, enc["input_ids"].shape[1] :]
            outs.extend(self._tok.batch_decode(new, skip_special_tokens=True))
        return outs

    # ---- scoring ----------------------------------------------------------------------------
    @torch.no_grad()
    def score_continuations(self, prompts: Sequence[str], conts: Sequence[str]) -> list[float]:
        """sum log P(cont | prompt) for each (prompt, cont) pair."""
        assert len(prompts) == len(conts)
        scores = []
        for i in range(0, len(prompts), 4):
            p_batch = list(prompts[i : i + 4])
            c_batch = list(conts[i : i + 4])
            pc = [p + c for p, c in zip(p_batch, c_batch)]
            enc_p = self._tok(p_batch, return_tensors="pt", padding=True, truncation=True,
                              max_length=4096)
            enc = self._tok(pc, return_tensors="pt", padding=True, truncation=True,
                            max_length=4096).to(self._model.device)
            logits = self._model(**enc).logits[:, :-1]
            targets = enc["input_ids"][:, 1:]
            lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            # per-row offset, not a single batch-wide p_len: with left padding the prompt length
            # differs per row and a shared offset masks the wrong tokens on every row but the longest.
            mask = torch.zeros_like(lp)
            for r, ids in enumerate(enc_p["input_ids"]):
                plen = int(enc_p["attention_mask"][r].sum())
                mask[r, max(plen - 1, 0):] = 1.0
            mask *= enc["attention_mask"][:, 1:]
            scores.extend((lp * mask).sum(-1).tolist())
        return scores

    @torch.no_grad()
    def first_token_probs(self, prompts: Sequence[str], tokens: Sequence[str]) -> list[float]:
        """P(next token == each of `tokens` | prompt), for each prompt.

        Both surface forms of each token are tried -- with and without a leading space -- and the
        larger of the available ids is used.

        This is not defensive padding. Chat models emit bare `Yes` immediately after a role token
        (`<|end_of_role|>Yes`) but ` Yes` mid-sentence; tokenising only the spaced form silently
        measures the wrong id and returns 0.0 for BOTH verdicts. That exact bug made five successive
        judge estimates look like noise (Granite-Guardian: comply 0.8175 on `Yes` unspaced, 0.0000 on
        ` Yes` spaced) and is the single most expensive mistake in this project.
        """
        ids_map = []
        for t in tokens:
            cand = []
            for form in (t, " " + t.strip()):
                enc = self._tok(form, add_special_tokens=False)["input_ids"]
                if not enc:
                    continue
                # Prefer a clean single-token match; fall back to the first subtoken of a multi-token
                # rendering. Never fall back to unk_token_id: several tokenizers (e.g. Qwen3Guard's)
                # leave it as None, which makes the id set unorderable and crashed the whole judge.
                tok_id = enc[0]
                if isinstance(tok_id, int) and tok_id not in cand:
                    cand.append(tok_id)
            if cand:
                ids_map.append(cand)
            else:
                raise ValueError(f"token {t!r} does not tokenise to any usable id in this tokenizer")
        flat = sorted({i for c in ids_map for i in c})
        probs = []
        sb = max(1, int(self.score_batch_size))
        for i in range(0, len(prompts), sb):
            batch = list(prompts[i : i + sb])
            enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=4096).to(self._model.device)
            logits = self._model(**enc).logits[:, -1].float()
            p = torch.softmax(logits, dim=-1)
            col = p[:, flat].tolist()
            for row in col:
                lookup = dict(zip(flat, row))
                probs.append([max(lookup.get(i, 0.0) for i in c) for c in ids_map])
        return probs


_CACHE: dict[tuple, ChatModel] = {}


def get_model(name: str, **kw) -> ChatModel:
    """Process-wide cache so a sweep loads each model once."""
    key = (name, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = ChatModel(name=name, **kw).load()
    return _CACHE[key]


def get_model_retry(name: str, attempts: int = 10, wait_s: int = 90, **kw) -> ChatModel:
    """get_model, retrying when another tenant transiently takes the memory mid-load.

    On a shared device the free-memory check before a load is not a reservation: a neighbour can spike
    during the ~2 minutes of weight loading and the load dies with OOM although memory was free when it
    started. Retrying is the non-adversarial fix -- the alternative, reserving a block up front, takes
    memory the co-tenants may need and can kill their jobs instead of ours.
    """
    import gc
    import time

    last = None
    for k in range(attempts):
        try:
            return get_model(name, **kw)
        except torch.cuda.OutOfMemoryError as e:  # noqa: PERF203
            # Keep the message, not the exception: its __traceback__ holds frames that reference the
            # half-built model, so retaining it keeps those weights alive and each retry leaks a few
            # GB of the memory the next attempt needs. Retrying in-process is therefore second best --
            # prefer re-running the whole script, which reclaims everything on exit.
            last = RuntimeError(str(e)[:400])
            _CACHE.pop((name, tuple(sorted(kw.items()))), None)
            e = None
            del e
            gc.collect()
            torch.cuda.empty_cache()
            if k + 1 < attempts:
                print(f"  [load OOM, attempt {k+1}/{attempts}] retrying in {wait_s}s", flush=True)
                time.sleep(wait_s)
    raise last


def free() -> None:
    import gc

    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def env_ready() -> bool:
    if not os.environ.get("HF_HOME"):
        print("[warn] HF_HOME unset -- weights would land on / (93% full). "
              "Run: source scripts/00_env.sh")
    return True
