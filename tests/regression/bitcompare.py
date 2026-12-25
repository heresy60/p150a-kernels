"""Compares two run records (ops_dump.py, training state hashes). Bits, shapes, dtypes, actual plans and call counts must all match to pass.

python bitcompare.py A.json B.json        prints the first differences and exits with code 1
python bitcompare.py --selftest           checks that the comparison really catches differences (CPU only)"""
import hashlib
import json
import sys


def digest(t):
    """[dtype, shape, sha256 of the stored bits] of a tensor. bf16 is hashed as stored, not converted to float. None stays None."""
    import torch

    if t is None:
        return None
    c = t.detach().cpu().contiguous()
    raw = c.reshape(-1).view(torch.uint8).numpy().tobytes() if c.numel() else b""
    return [str(c.dtype), list(c.shape), hashlib.sha256(raw).hexdigest()[:24]]


def compare(a, b):
    """Compares two of {name: {"out": [digest...], "programs": {name: [calls, plan]}, ...}} and returns the list of differences."""
    bad = [f"{k}: not in B" for k in a if k not in b] + [f"{k}: not in A" for k in b if k not in a]
    for k in (k for k in a if k in b):
        x, y = a[k], b[k]
        for field in sorted(set(x) | set(y)):
            if x.get(field) != y.get(field):
                bad.append(f"{k} / {field}: {str(x.get(field))[:160]} != {str(y.get(field))[:160]}")
        if x.get("must_run") and not (x.get("programs") and y.get("programs")):
            bad.append(f"{k}: no dedicated program ran")
    return bad


def selftest():
    import copy

    import torch

    t = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    flip = t.clone()
    flip.view(torch.int32)[3, 3] ^= 1  # one bit
    base = {"k": {"out": [digest(t), None], "programs": {"p": [2, "plan"]}, "must_run": True}}
    make = lambda **k: {"k": {**copy.deepcopy(base["k"]), **k}}
    cases = {"same record": (make(), False), "one bit": (make(out=[digest(flip), None]), True), "dtype": (make(out=[digest(t.double()), None]), True),
             "shape": (make(out=[digest(t.reshape(4, 16)), None]), True), "one tensor missing": (make(out=[digest(t)]), True), "None and 0": (make(out=[digest(t), digest(t * 0)]), True),
             "call count": (make(programs={"p": [1, "plan"]}), True), "plan": (make(programs={"p": [2, "other"]}), True), "case missing": ({}, True)}
    wrong = [n for n, (b, differs) in cases.items() if bool(compare(base, b)) != differs]
    none = make(programs={})
    wrong += [] if compare(none, copy.deepcopy(none)) else ["no calls on either side"]
    print("comparison tests", len(cases) + 1, "failed", wrong)
    return bool(wrong)


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        sys.exit(selftest())
    A, B = (json.load(open(p)) for p in sys.argv[1:3])
    diff = compare(A["cases"], B["cases"])
    print(f"compared {len(A['cases'])}, differences {len(diff)}")
    for d in diff[:12]:
        print("  DIFF", d)
    sys.exit(bool(diff))
