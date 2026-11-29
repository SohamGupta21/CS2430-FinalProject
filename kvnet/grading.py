"""GSM8K grading (torch-free). LatentMAS compares answer strings, so a right answer written \\boxed{26.00} or
\\boxed{1,000} against gold 26 or 1000 is graded wrong; that happened to KV formats more than to text (the midterm's
compute pass: 0-3 answers in 99 per format). Here the boxed answer's number is compared as a number. Rows keep both
grades: correct (this one, which every analysis uses) and correct_exact (LatentMAS's, for comparison with its papers).
regrade() gives rows written before correct_exact existed the same two fields, so old and new rows are graded alike."""

import re

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{([^}]*)\}")


def extract_exact(text):
    """LatentMAS's answer (utils.extract_gsm8k_answer, then normalize_answer): the first number in the last \\boxed{},
    else the last number in the text."""
    boxes = BOXED.findall(text or "")
    if boxes:
        m = NUMBER.search(boxes[-1])
        return (m.group(0) if m else boxes[-1].strip()).strip().lower()
    numbers = NUMBER.findall(text or "")
    return numbers[-1].strip().lower() if numbers else None


def extract(text):
    """As extract_exact, except inside \\boxed{} thousands separators and currency signs are ignored (one boxed number
    is one answer; the unboxed fallback keeps LatentMAS's last-number rule, where a comma may separate numbers)."""
    boxes = BOXED.findall(text or "")
    if boxes:
        m = NUMBER.search(boxes[-1].replace(",", "").replace("$", ""))
        return m.group(0) if m else boxes[-1].strip().lower()
    return extract_exact(text)


def number(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def grade(text, gold):
    """(pred, correct, correct_exact) for a Judger answer against GSM8K's gold answer."""
    pred, exact = extract(text), extract_exact(text)
    a, b = number(pred), number(gold)
    correct = (abs(a - b) <= 1e-6 * max(1.0, abs(b))) if a is not None and b is not None else bool(pred) and pred == str(gold)
    return pred, bool(correct), bool(exact) and exact == str(gold)


def regrade(row):
    """A GSM8K row written before correct_exact existed: grade its stored answer both ways (in place; returns it)."""
    if "correct_exact" not in row and row.get("task", "gsm8k") == "gsm8k" and "answer" in row and "gold" in row:
        row["pred"], row["correct"], row["correct_exact"] = grade(row["answer"], row["gold"])
    return row
