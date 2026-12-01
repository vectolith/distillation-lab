"""Single source of truth for Qwen3 chat formatting, shared by training, generation and eval.

Torch-free so it runs on a CPU box. The tokenizer is duck-typed.

Contract:
  * Every prompt is rendered with enable_thinking=False. For the hybrid Qwen3-8B template
    that appends an empty think block to the generation prompt; for Qwen3-*-Instruct-2507
    the template has no think handling and the kwarg is a no-op.
  * Training examples are prompt_ids + target_ids, where prompt_ids is exactly what
    inference feeds the model and target_ids = tokenize(response + <|im_end|>). Only
    target_ids carry labels; the response is never truncated.
  * No text-level suffix matching. Alignment is proven token-for-token by check_parity().
"""
from __future__ import annotations

END_OF_TURN = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def _messages(system: str, user: str) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def render_prompt(tokenizer, system: str, user: str) -> str:
    text = tokenizer.apply_chat_template(
        _messages(system, user), tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) returned %s" % type(text).__name__)
    return text


def encode(tokenizer, text: str) -> list[int]:
    value = tokenizer(text, add_special_tokens=False)["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [int(t) for t in value]


def prompt_ids(tokenizer, system: str, user: str) -> list[int]:
    return encode(tokenizer, render_prompt(tokenizer, system, user))


def target_ids(tokenizer, response: str) -> list[int]:
    return encode(tokenizer, response.strip() + END_OF_TURN)


def build_example(tokenizer, rec: dict, max_len: int):
    """Return (example, reason, prompt_tokens_cut).

    example is None when the record is dropped, with reason naming why. The target is
    never truncated: if it alone exceeds max_len the record is dropped. If prompt + target
    is too long, leading tokens of the user message are removed (the chat header, system
    prompt and generation prompt stay intact) until it fits.
    """
    response = (rec.get("response") or "").strip()
    if not response:
        return None, "empty_response", 0
    tgt = target_ids(tokenizer, response)
    if len(tgt) > max_len:
        return None, "target_exceeds_max_len", 0
    system, user = rec.get("system") or "", rec["prompt"]
    prompt = prompt_ids(tokenizer, system, user)
    cut = 0
    if len(prompt) + len(tgt) > max_len:
        budget = max_len - len(tgt)
        user_ids = encode(tokenizer, user)
        while len(prompt) > budget:
            cut += max(1, len(prompt) - budget)
            if cut >= len(user_ids):
                return None, "prompt_cannot_fit", 0
            prompt = prompt_ids(tokenizer, system, tokenizer.decode(user_ids[cut:]))
    ids = prompt + tgt
    example = {"input_ids": ids,
               "labels": [-100] * len(prompt) + tgt,
               "attention_mask": [1] * len(ids)}
    return example, "", cut


def build_rows(rows, tokenizer, max_len: int):
    """Return (examples, stats). stats = {kept, dropped{reason: n}, prompt_truncated}."""
    out, dropped, truncated = [], {}, 0
    for rec in rows:
        ex, reason, cut = build_example(tokenizer, rec, max_len)
        if ex is None:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        truncated += 1 if cut else 0
        out.append(ex)
    return out, {"kept": len(out), "dropped": dropped, "prompt_truncated": truncated}


def check_parity(tokenizer, rec: dict, generation_render=None):
    """Return [(name, status, detail)] with status in PASS / FAIL / SKIP.

    generation_render(tokenizer, rec) -> prompt text as the generation script builds it.
    """
    system, user, response = rec.get("system") or "", rec["prompt"], rec["response"]
    checks = []

    def add(name, ok, detail=""):
        checks.append((name, "PASS" if ok else "FAIL", detail))

    p_text = render_prompt(tokenizer, system, user)
    p_ids = encode(tokenizer, p_text)
    t_ids = target_ids(tokenizer, response)

    eot = encode(tokenizer, END_OF_TURN)
    add("end_of_turn_is_one_special_token",
        len(eot) == 1 and eot[0] == tokenizer.convert_tokens_to_ids(END_OF_TURN), "ids=%s" % eot)

    hybrid = "<think>" in (tokenizer.chat_template or "")
    if hybrid:
        add("thinking_disabled_in_prompt", p_text.endswith(EMPTY_THINK),
            "hybrid template; prompt tail=%r" % p_text[-32:])
    else:
        add("thinking_disabled_in_prompt", "<think>" not in p_text,
            "non-thinking template; prompt tail=%r" % p_text[-32:])

    native = tokenizer.apply_chat_template(
        _messages(system, user), tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True)["input_ids"]
    if native and isinstance(native[0], (list, tuple)):
        native = native[0]
    add("prompt_ids_equal_template_tokenizer_output", [int(t) for t in native] == p_ids,
        "len=%d vs %d" % (len(native), len(p_ids)))

    full_text = tokenizer.apply_chat_template(
        _messages(system, user) + [{"role": "assistant", "content": response}],
        tokenize=False, enable_thinking=False)
    full = encode(tokenizer, full_text)
    add("full_render_prefix_equals_prompt_ids", full[:len(p_ids)] == p_ids,
        "prefix_len=%d" % len(p_ids))
    tail = full[len(p_ids):]
    tail_ok = tail[:len(t_ids)] == t_ids and tokenizer.decode(tail[len(t_ids):]) in ("", "\n")
    add("full_render_tail_equals_target_ids", tail_ok,
        "target_len=%d tail_len=%d" % (len(t_ids), len(tail)))

    if generation_render is None:
        checks.append(("generation_prompt_ids_equal_training", "SKIP",
                       "generation renderer not importable here"))
    else:
        g_text = generation_render(tokenizer, rec)
        g_ids = [int(t) for t in tokenizer(g_text)["input_ids"]]
        add("generation_prompt_ids_equal_training", g_ids == p_ids,
            "len=%d vs %d" % (len(g_ids), len(p_ids)))
    return checks


def run_parity(tokenizer, records, generation_render=None, abort: bool = True) -> bool:
    ok = True
    for i, rec in enumerate(records):
        for name, status, detail in check_parity(tokenizer, rec, generation_render):
            print("[parity] sample %d %-46s %s  %s" % (i, name, status, detail), flush=True)
            ok = ok and status != "FAIL"
    print("[parity] RESULT: %s" % ("PASS" if ok else "FAIL"), flush=True)
    if abort and not ok:
        raise SystemExit("chat-template parity FAILED; refusing to train")
    return ok
