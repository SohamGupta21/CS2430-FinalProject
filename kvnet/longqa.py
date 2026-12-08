"""Information-needed long-context workload: the sender reads a long document plus the question; the receiver gets only
the question and the hand-off, so everything it needs to answer has to cross the link.

Data: LongBench-E (zai-org/LongBench, data.zip), read straight from the zip (no dataset script); --lq_subset picks the
set (SUBSETS), each with LongBench's own instruction and answer cap:
  multifieldqa_en_e  single-document QA over diverse domains (the default): 149 of 150 documents are 1k-16k Qwen3 tokens
                     (9 / 30 / 48 / 62 in 1-2k / 2-4k / 4-8k / 8-16k), the widest length spread of the English sets
  hotpotqa_e         multi-hop QA over several Wikipedia passages: 251 of 300 are 1k-16k (2 / 25 / 89 / 135)
  2wikimqa_e         the same kind over 2WikiMultihopQA: 264 of 300 (2 / 22 / 123 / 117)
Metric: LongBench's token F1 (qa_f1_score, the same for all three), plus normalized exact match. The receiver also reports
how confident it was in its answer (confidence: mean log-probability of its answer tokens, and the least likely one).

Formats (kvnet.agent --task longqa; codec.DOC):
  notes           the sender writes notes (text, --notes_tokens); the receiver answers from them
  doc_text        ship the sender's prompt tokens (instruction + document + question); the receiver re-prefills them
  doc_kv          ship the sender's cache of those tokens (reading the document = prefilling it), best with --transport fast
  doc_kv_noinstr  doc_kv without the sender's instruction span (its first N_SINK positions kept), keys re-rotated
  doc_kv_int8     doc_kv quantized as GSM8K's kv_int8 (int8, one fp16 scale per head vector: ~0.51x the fp16 bytes)
  doc_kv_int4     doc_kv quantized as GSM8K's kv_int4 (int4, one fp16 scale per 32 values: ~0.28x)
  doc_kv_topk     doc_kv's top --keep_ratio positions as GSM8K's kv_topk (sinks + last window + most attended), re-rotated
There is no document counterpart of GSM8K's latent-only method: the sender reads, it does not reason; notes are the
documents' compressed-text method.
Prompts are plain Qwen ChatML role prompts written here (LatentMAS is not involved); thinking is off and decoding is
greedy, answers capped at LongBench's setting per subset (SUBSETS: 64 tokens for single-document QA, 32 multi-passage).
"""

import json
import re
import string
import zipfile
from collections import Counter

import torch
from huggingface_hub import hf_hub_download

from kvnet.constants import LONGQA_BUCKETS

SUBSET = "multifieldqa_en_e"
BUCKETS = LONGQA_BUCKETS  # document tokens, [lo, hi)
SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # what Qwen3's template emits with enable_thinking=False
READER = "You are a Reader agent. Read the {doc} below; a Solver agent will answer the question from what you hand off."
NOTES = ("You are a Reader agent. Read the {doc} below and write concise notes with every fact a Solver agent needs "
         "to answer the question. Do not answer it yourself.")  # fmt: skip
SOLVER = ("Now, answer the following question based on the above text, only give me the answer and do not output any "
          "other words.")  # LongBench's multifieldqa_en instruction  # fmt: skip
MULTI_SOLVER = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
SUBSETS = {  # LongBench-E set -> what the sender reads (prompt wording), the receiver's instruction, LongBench's answer cap
    "multifieldqa_en_e": {"doc": "document", "label": "Document", "solver": SOLVER, "answer_tokens": 64},
    "hotpotqa_e": {"doc": "passages", "label": "Passages", "solver": MULTI_SOLVER, "answer_tokens": 32},
    "2wikimqa_e": {"doc": "passages", "label": "Passages", "solver": MULTI_SOLVER, "answer_tokens": 32},
}


def load(tokenizer, lo=1000, hi=16000, subset=SUBSET):
    """Items whose document has lo..hi tokens, interleaved across BUCKETS (file order within each), so the first N
    items cover every length. Fields: question, context, answers, doc_tokens, lb_id."""
    with zipfile.ZipFile(hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset")) as z:
        rows = [json.loads(line) for line in z.open(f"data/{subset}.jsonl")]
    for r in rows:
        r["doc_tokens"] = len(tokenizer(r["context"], add_special_tokens=False).input_ids)
    buckets = [[r for r in rows if max(a, lo) <= r["doc_tokens"] < min(b, hi + 1)] for a, b in BUCKETS]
    order = [bk[i] for i in range(max(map(len, buckets))) for bk in buckets if i < len(bk)]
    return [{"question": r["input"], "context": r["context"], "answers": r["answers"], "doc_tokens": r["doc_tokens"],
             "lb_id": r["_id"]} for r in order]  # fmt: skip


def sender_ids(tokenizer, item, notes=False, subset=SUBSET):
    """(ids (1, T), instruction length): [system + user-turn opening + role instruction + "Document:"] [document]
    [question, turn end] (+ the assistant opening when the sender writes notes). The segments are tokenized apart, so
    the instruction span doc_kv_noinstr drops is exact. Multi-passage sets say "passages" where these say "document"."""
    cfg = SUBSETS[subset]
    head = SYSTEM + "<|im_start|>user\n" + (NOTES if notes else READER).format(doc=cfg["doc"]) + f"\n\n{cfg['label']}:\n"
    tail = f"\n\nQuestion: {item['question']}<|im_end|>\n" + (NO_THINK if notes else "")
    parts = [tokenizer(x, add_special_tokens=False, return_tensors="pt").input_ids for x in (head, item["context"], tail)]
    return torch.cat(parts, -1), parts[0].shape[-1]


def solver_turn(question, notes=None, subset=SUBSET):
    """The receiver's prompt: a new user turn after the shipped context, or a whole conversation around the notes."""
    instruction = SUBSETS[subset]["solver"]
    body = (f"Notes from a Reader agent:\n{notes}\n\n" if notes is not None else "") + f"{instruction}\n\nQuestion: {question}"
    return (SYSTEM if notes is not None else "") + f"<|im_start|>user\n{body}<|im_end|>\n" + NO_THINK


@torch.no_grad()
def generate(model, ids, past, max_new_tokens, scored=False):
    """Greedy continuation of ids after the cache `past` (or from scratch); returns the decoded new text, and with
    scored=True also its confidence (the raw logits greedy decoding already computes; see confidence)."""
    past_len = past.get_seq_length() if past is not None else 0
    out = model.model.generate(
        input_ids=ids, attention_mask=torch.ones(1, past_len + ids.shape[-1], dtype=torch.long, device=ids.device),
        max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
        pad_token_id=model.tokenizer.pad_token_id, past_key_values=past,
        cache_position=None if past is None else torch.arange(past_len, past_len + ids.shape[-1], device=ids.device),
        return_dict_in_generate=True, output_logits=scored,
    )  # fmt: skip
    new = out.sequences[0, ids.shape[-1] :]
    text = model.tokenizer.decode(new, skip_special_tokens=True).strip()
    return (text, confidence(out.logits, new)) if scored else text


def confidence(logits, tokens):
    """How sure greedy decoding was of what it wrote: mean log-probability of the generated tokens (end-of-turn
    included) and the probability of the least likely one. logits: one (1, vocab) tensor per generated token."""
    lp = torch.stack([torch.log_softmax(x[0].float(), -1)[t] for x, t in zip(logits, tokens)])
    return {"mean_logprob": float(lp.mean()), "min_prob": float(lp.min().exp()), "n": len(lp)}


def solve(model, question, msg, max_new_tokens=64, subset=SUBSET):
    """Receiver: answer from notes (str) or after a cache (the shipped one, or one re-prefilled from doc_text's ids).
    Returns (answer, confidence)."""
    notes = msg if isinstance(msg, str) else None
    ids = model.tokenizer(solver_turn(question, notes, subset), add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    return generate(model, ids, None if notes is not None else msg, max_new_tokens, scored=True)


def normalize(s):  # LongBench's normalize_answer: lower case, no punctuation, no articles, single spaces
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):  # LongBench's qa_f1_score: token overlap after normalize
    p, g = normalize(pred).split(), normalize(gold).split()
    same = sum((Counter(p) & Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def score(pred, answers):
    """(F1, EM), each the max over the gold answers, as LongBench scores multi-answer items."""
    return max(f1(pred, a) for a in answers), max(float(normalize(pred) == normalize(a)) for a in answers)
