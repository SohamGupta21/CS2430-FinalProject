"""GSM8K grading (kvnet.grading): numbers compared as numbers; LatentMAS's string grade kept as correct_exact.
  uv run python -m kvnet.tests.test_grading"""

from kvnet import grading


def test_grade():
    cases = [  # text, gold, correct, correct_exact
        ("so the total is \\boxed{26.00}", "26", True, False),
        ("\\boxed{1,000}", "1000", True, False),
        ("\\boxed{$18}", "18", True, True),
        ("The answer is 12", "12", True, True),
        ("\\boxed{12}", "13", False, False),
        ("no number at all", "5", False, False),
        ("\\boxed{x} then 5", "5", False, False),  # a box decides, as in LatentMAS
        ("\\boxed{-3.5}", "-3.5", True, True),
    ]
    for text, gold, want, want_exact in cases:
        pred, c, e = grading.grade(text, gold)
        assert (c, e) == (want, want_exact), (text, gold, pred, c, e)


def test_regrade():
    old = {"task": "gsm8k", "answer": "\\boxed{26.00}", "gold": "26", "correct": False, "pred": "26.00"}
    r = grading.regrade(dict(old))
    assert r["correct"] and not r["correct_exact"] and r["pred"] == "26.00"
    new = {**old, "correct": True, "correct_exact": False}
    assert grading.regrade(dict(new)) == new  # graded at write time: left alone
    doc = {"task": "longqa", "answer": "x", "gold": ["y"], "correct": False}
    assert grading.regrade(dict(doc)) == doc  # not GSM8K


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all passed")
