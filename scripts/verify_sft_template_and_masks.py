#!/usr/bin/env python3
"""Verify SFT training labeling vs deployment prefix alignment, boundary bugs, BPE drift, and <think> stripping.

Usage (from repository root):
  # 1) Fixed-template integration test with real Hugging Face transformers (requires transformers>=4.53.2 & tokenizers):
  python3 scripts/verify_sft_template_and_masks.py --mode real

  # 2) Offline mock fallback when transformers is not installed (explicitly labeled as MOCK):
  python3 scripts/verify_sft_template_and_masks.py --mode mock
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TEMPLATE_SNAPSHOT = Path(__file__).with_name("llama3_chat_template_snapshot.jinja")
# Template-defined turn stop token: read from template/config rather than assuming != or == tok.eos_token.
# Llama-3 uses <|eot_id|> (!= <|end_of_text|>), whereas Qwen3 uses <|im_end|> (== eos_token).
LLAMA3_TURN_TERMINATOR = "<|eot_id|>"

MSGS = [
    {"role": "system", "content": "只回答数值与单位，不要多余解释。"},
    {"role": "user", "content": "2.5 bar 等于多少 kPa？"},
    {"role": "assistant", "content": "250 kPa"},
    {"role": "user", "content": "换成标准大气压 atm 呢？"},
    {"role": "assistant", "content": "2.47 atm"},
]

THINK_MSGS = [
    {"role": "user", "content": "2.5 bar 等于多少 kPa？"},
    {"role": "assistant", "content": "<think>\n1 bar = 100 kPa, 2.5 * 100 = 250.\n</think>\n\n250 kPa"},
    {"role": "user", "content": "换成标准大气压 atm 呢？"},
    {"role": "assistant", "content": "<think>\n250 / 101.325 ≈ 2.467.\n</think>\n\n2.47 atm"},
]


def trainable_spans(ids, labels, decode_fn):
    spans, cur = [], []
    for i, l in zip(ids, labels):
        if l != -100:
            cur.append(i)
        elif cur:
            spans.append(decode_fn(cur))
            cur = []
    if cur:
        spans.append(decode_fn(cur))
    return spans


def count_shifted_valid(labels) -> int:
    """Count targets participating in causal cross-entropy after right-shift (labels[1:] != -100)."""
    return sum(1 for l in labels[1:] if l != -100)


def check_packing_boundary(doc_ids, labels) -> None:
    """Every first token of a packed document must have label == -100 so previous doc never predicts it."""
    for t in range(1, len(doc_ids)):
        if doc_ids[t] != doc_ids[t - 1] and labels[t] != -100:
            raise AssertionError(
                f"Cross-doc target leak at pos {t}: doc {doc_ids[t-1]} -> {doc_ids[t]}, label={labels[t]}"
            )


def drop_zero_supervision(samples):
    kept, dropped = [], 0
    for ex in samples:
        if count_shifted_valid(ex["labels"]) == 0:
            dropped += 1
        else:
            kept.append(ex)
    return kept, dropped


def strip_think_block(text: str) -> str:
    """Minimal example for one pair of historical <think>...</think> blocks."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip("\n")
    return text


def check_think_history_stripping_mismatch(encode_str) -> None:
    """Verify that keeping Turn-1 <think> in multi-turn training breaks prefix equivalence with stripped deployment."""
    # Naive single-sequence multi-turn render keeps Turn-1 <think> so Turn-1 reasoning can be trained:
    train_prefix_turn2 = (
        f"<|im_start|>user\n{THINK_MSGS[0]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n{THINK_MSGS[1]['content']}<|im_end|>\n"
        f"<|im_start|>user\n{THINK_MSGS[2]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    # Deployment template (e.g., Qwen3 chat_template) strips <think> from historical turns before last user query:
    deploy_prefix_turn2 = (
        f"<|im_start|>user\n{THINK_MSGS[0]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n{strip_think_block(THINK_MSGS[1]['content'])}<|im_end|>\n"
        f"<|im_start|>user\n{THINK_MSGS[2]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    assert encode_str(train_prefix_turn2) != encode_str(deploy_prefix_turn2), (
        "Expected prefix mismatch when Turn-1 <think> is kept in training but stripped in deployment!"
    )
    assert "<think>" not in deploy_prefix_turn2 and "250 kPa" in deploy_prefix_turn2


# ---------------------------------------------------------------------------
# Mode A: Real transformers fixed-template integration test (no weight download)
# ---------------------------------------------------------------------------
def check_bpe_cross_boundary_drift() -> tuple[list[int], list[int]]:
    """Demonstrate cross-boundary BPE merge drift: separate encode(header)+encode(content) != encode(header+content)."""
    from tokenizers import Tokenizer, models

    # Minimal BPE with explicit merge ("\n", "2") -> "\n2" (analogous to real BPE merging "\n\n" or " " with first char)
    vocab = {"<|end_header_id|>": 0, "\n": 1, "2": 2, "5": 3, "0": 4, "\n2": 5}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("\n", "2")], unk_token=None))
    header = "\n"
    content = "250"
    sep_ids = tok.encode(header).ids + tok.encode(content).ids  # [1, 2, 3, 4]
    joined_ids = tok.encode(header + content).ids  # [5, 3, 4]
    assert sep_ids == [1, 2, 3, 4] and joined_ids == [5, 3, 4], "Real BPE merge across header/content boundary must alter token IDs!"
    return sep_ids, joined_ids


def run_real_transformers_test() -> None:
    try:
        import transformers
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        print(
            f"[SKIPPED / MISSING DEPENDENCY] --mode real 需要 transformers(>=4.53.2) 与 tokenizers：{exc}",
            file=sys.stderr,
        )
        sys.exit(2)

    template_src = TEMPLATE_SNAPSHOT.read_text(encoding="utf-8")
    # Build a deterministic local ByteLevel BPE fast tokenizer (full 256-byte alphabet => zero <unk> on any UTF-8 text)
    special_tokens = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|unk|>",
    ]
    byte_alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {tok_s: idx for idx, tok_s in enumerate(special_tokens + byte_alphabet)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<|unk|>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([AddedToken(t, special=True) for t in special_tokens])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",  # Llama-3 style: distinct from template turn terminator <|eot_id|>
        unk_token="<|unk|>",
        additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        chat_template=template_src,
    )
    # Exercise both EOS configurations against the same rendered messages.
    # Never mask every label equal to EOS when the turn terminator is supervised.
    def rendered_targets():
        row = tok.apply_chat_template(
            MSGS, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_assistant_tokens_mask=True,
        )
        return [i for i, keep in zip(row["input_ids"], row["assistant_masks"]) if keep]

    original_eos = tok.eos_token
    stop_id = tok.convert_tokens_to_ids(LLAMA3_TURN_TERMINATOR)
    assert tok.eos_token_id != stop_id
    normal = rendered_targets()
    try:
        tok.eos_token = LLAMA3_TURN_TERMINATOR
        assert tok.eos_token_id == stop_id
        shared = rendered_targets()
        assert normal == shared and shared.count(stop_id) == 2
    finally:
        tok.eos_token = original_eos

    def train_encode(msgs, policy: str):
        # Training path: uses transformers apply_chat_template with return_assistant_tokens_mask=True
        out = tok.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
        )
        ids = list(out["input_ids"])
        amask = list(out["assistant_masks"])
        if policy == "all_assistant":
            labels = [i if m == 1 else -100 for i, m in zip(ids, amask)]
        elif policy == "last_assistant":
            last_end = max(k for k, m in enumerate(amask) if m == 1)
            last_start = last_end
            while last_start > 0 and amask[last_start - 1] == 1:
                last_start -= 1
            labels = [ids[k] if last_start <= k <= last_end else -100 for k in range(len(ids))]
        else:
            raise ValueError(policy)
        return {"input_ids": ids, "labels": labels}

    def deploy_render_prefix(history, chat_template=None):
        out = tok.apply_chat_template(
            history,
            tokenize=True,
            add_generation_prompt=True,
            chat_template=chat_template,
            return_dict=True,
        )
        return list(out["input_ids"])

    decode_fn = lambda seq: tok.decode(seq, skip_special_tokens=False)
    _run_assertions(
        tier=f"固定模板的部署路径集成测试 (transformers=={transformers.__version__}, 本地字节级 BPE + 改写模板 {TEMPLATE_SNAPSHOT.name})",
        train_encode=train_encode,
        deploy_render_prefix=deploy_render_prefix,
        decode_fn=decode_fn,
        broken_deploy_template=template_src.replace(
            "'<|start_header_id|>assistant<|end_header_id|>\\n\\n'",
            "'<|start_header_id|>assistant<|end_header_id|>\\n\\n\\n'",
        ),
        encode_str=lambda s: tok.encode(s, add_special_tokens=False),
        unk_token_id=tok.unk_token_id,
    )
    sep_ids, joined_ids = check_bpe_cross_boundary_drift()
    print(f"Counterexample 5 (BPE cross-boundary merge drift caught: sep={sep_ids} != joined={joined_ids}) -> PASS")


# ---------------------------------------------------------------------------
# Mode B: Offline mock fallback (explicitly marked MOCK, never substitutes real)
# ---------------------------------------------------------------------------
class _MockTokenizer:
    """Minimal character+special-token tokenizer (MOCK ONLY, stdlib only)."""

    def __init__(self):
        self.bos_token = "<|begin_of_text|>"
        self.eos_token = "<|end_of_text|>"
        self.token_to_id = {}
        self.id_to_token = {}
        for t in [self.bos_token, self.eos_token, "<|start_header_id|>", "<|end_header_id|>", LLAMA3_TURN_TERMINATOR]:
            self._intern(t)

    def _intern(self, tok: str) -> int:
        if tok not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
        return self.token_to_id[tok]

    def encode_str(self, s: str) -> list[int]:
        pieces = re.findall(r"<\|[^|]+\|>|\n|.", s)
        return [self._intern(p) for p in pieces]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_token[i] for i in ids)


def run_mock_test() -> None:
    tok = _MockTokenizer()

    def train_encode(msgs, policy: str):
        ids = tok.encode_str(tok.bos_token)
        amask = [0] * len(ids)
        for m in msgs:
            header = tok.encode_str(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n")
            payload = tok.encode_str(f"{m['content']}{LLAMA3_TURN_TERMINATOR}")
            ids += header + payload
            if m["role"] == "assistant":
                amask += [0] * len(header) + [1] * len(payload)
            else:
                amask += [0] * (len(header) + len(payload))
        if policy == "all_assistant":
            labels = [i if m == 1 else -100 for i, m in zip(ids, amask)]
        elif policy == "last_assistant":
            last_end = max(k for k, m in enumerate(amask) if m == 1)
            last_start = last_end
            while last_start > 0 and amask[last_start - 1] == 1:
                last_start -= 1
            labels = [ids[k] if last_start <= k <= last_end else -100 for k in range(len(ids))]
        else:
            raise ValueError(policy)
        return {"input_ids": ids, "labels": labels}

    def deploy_render_prefix(history, extra_newline: bool = False):
        text = tok.bos_token
        for m in history:
            text += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}{LLAMA3_TURN_TERMINATOR}"
        text += "<|start_header_id|>assistant<|end_header_id|>\n\n" + ("\n" if extra_newline else "")
        return tok.encode_str(text)

    _run_assertions(
        tier="MOCK 离线逻辑验证（未安装 transformers，不可替代真实 tokenizer/template 集成测试）",
        train_encode=train_encode,
        deploy_render_prefix=deploy_render_prefix,
        decode_fn=tok.decode,
        broken_deploy_template=True,
        encode_str=tok.encode_str,
    )


def _run_assertions(
    tier, train_encode, deploy_render_prefix, decode_fn, broken_deploy_template, encode_str, unk_token_id=None
):
    ex_all = train_encode(MSGS, "all_assistant")
    ex_last = train_encode(MSGS, "last_assistant")

    for row in (ex_all, ex_last):
        assert len(row["input_ids"]) == len(row["labels"])
    assert ex_all["input_ids"] == ex_last["input_ids"]
    # Labels must not be pre-shifted manually: every position is either -100 or equals input_ids[t]
    assert all(l in (-100, i) for i, l in zip(ex_all["input_ids"], ex_all["labels"])), "Unaligned labels in all_assistant!"
    assert all(l in (-100, i) for i, l in zip(ex_last["input_ids"], ex_last["labels"])), "Unaligned labels in last_assistant!"

    if unk_token_id is not None:
        assert unk_token_id not in ex_all["input_ids"], "Unexpected <unk> token in training input_ids!"
        assert unk_token_id not in ex_last["input_ids"], "Unexpected <unk> token in last_assistant input_ids!"

    spans_all = trainable_spans(ex_all["input_ids"], ex_all["labels"], decode_fn)
    spans_last = trainable_spans(ex_last["input_ids"], ex_last["labels"], decode_fn)
    assert spans_all == [f"250 kPa{LLAMA3_TURN_TERMINATOR}", f"2.47 atm{LLAMA3_TURN_TERMINATOR}"], spans_all
    assert spans_last == [f"2.47 atm{LLAMA3_TURN_TERMINATOR}"], spans_last

    n_valid_all = count_shifted_valid(ex_all["labels"])
    n_valid_last = count_shifted_valid(ex_last["labels"])
    assert n_valid_all > n_valid_last > 0

    # Normal case: deployment prefix == training prefix before last answer
    last_ans_start = max(
        k for k in range(1, len(ex_all["labels"])) if ex_all["labels"][k] != -100 and ex_all["labels"][k - 1] == -100
    )
    deploy_ok = deploy_render_prefix(MSGS[:-1])
    if unk_token_id is not None:
        assert unk_token_id not in deploy_ok, "Unexpected <unk> token in deployment prefix!"
    assert ex_all["input_ids"][:last_ans_start] == deploy_ok, "Deployment prefix mismatch!"

    # Counterexample 1: extra newline ONLY in deployment template must fail alignment
    deploy_bad = deploy_render_prefix(MSGS[:-1], broken_deploy_template)
    if unk_token_id is not None:
        assert unk_token_id not in deploy_bad, "Unexpected <unk> token in broken deployment prefix!"
    assert ex_all["input_ids"][:last_ans_start] != deploy_bad, "Failed to catch extra newline in deployment!"

    # Counterexample 2: zero-supervision truncated sample detected & dropped before loss mean (prevents 0/0)
    trunc_ex = {"input_ids": ex_all["input_ids"][:20], "labels": ex_all["labels"][:20]}
    assert count_shifted_valid(trunc_ex["labels"]) == 0
    kept, dropped = drop_zero_supervision([ex_all, trunc_ex])
    assert len(kept) == 1 and dropped == 1

    # Counterexample 3: packing label boundary checker catches cross-doc target leak; fixed mask passes
    packed_doc_ids = [0] * len(ex_all["input_ids"]) + [1] * len(ex_last["input_ids"])
    boundary = len(ex_all["input_ids"])
    packed_labels_bad = list(ex_all["labels"]) + list(ex_last["labels"])
    packed_labels_bad[boundary] = ex_last["input_ids"][0]
    caught_pack_bug = False
    try:
        check_packing_boundary(packed_doc_ids, packed_labels_bad)
    except AssertionError:
        caught_pack_bug = True
    assert caught_pack_bug, "Failed to catch packing boundary leak!"

    packed_labels_ok = list(ex_all["labels"]) + list(ex_last["labels"])
    check_packing_boundary(packed_doc_ids, packed_labels_ok)

    # Counterexample 4: <think> history stripping breaks single-sequence multi-turn prefix equivalence
    check_think_history_stripping_mismatch(encode_str)

    print(f"[TEST TIER] {tier}")
    print(f"Python: {sys.version.split()[0]} | Llama-3 turn terminator: {LLAMA3_TURN_TERMINATOR} (template-driven)")
    print(f"all_assistant spans={spans_all}, shifted_valid_targets={n_valid_all}")
    print(f"last_assistant spans={spans_last}, shifted_valid_targets={n_valid_last}")
    print(f"deploy prefix len={len(deploy_ok)} == train[:{last_ans_start}] -> PASS")
    print("Counterexample 1 (deploy extra \\n caught) -> PASS")
    print(f"Counterexample 2 (zero-supervision truncated sample dropped: kept={len(kept)}, dropped={dropped}) -> PASS")
    print("Counterexample 3 (packing cross-doc leak caught; fixed boundary clean) -> PASS")
    print("Counterexample 4 (<think> history stripping prefix divergence detected) -> PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "mock"], default="real")
    args = parser.parse_args()
    if args.mode == "real":
        run_real_transformers_test()
    else:
        run_mock_test()
