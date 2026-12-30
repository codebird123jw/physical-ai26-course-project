"""Paired comparison of two rollout settings on the same evaluation episodes.

Usage: compare_horizon.py BASE_S42.jsonl BASE_S7.jsonl NEW_S42.jsonl NEW_S7.jsonl

Checks first that every episode has the same block start positions, lighting and instruction in
both logs, then reports success counts, Wilson 95% intervals, the paired table, an exact
two-sided sign test, and success split by the bridge's start y (>= 0.83 vs lower).
"""
import json
import sys
from math import comb, sqrt


def load(path):
    head, eps = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["type"] == "header":
                head = d
            elif d["type"] == "episode":
                eps.append(d)
    return head, eps


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return ((c - h) / d, (c + h) / d)


def sign_test(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main():
    b42, b7, n42, n7 = sys.argv[1:5]
    tot = {"base": [0, 0], "new": [0, 0]}
    both = base_only = new_only = neither = 0
    hi = {"base": [0, 0], "new": [0, 0]}
    lo = {"base": [0, 0], "new": [0, 0]}
    for seed, pb, pn in ((42, b42, n42), (7, b7, n7)):
        hb, eb = load(pb)
        hn, en = load(pn)
        assert hb["eval_sha256"] == hn["eval_sha256"], "different eval file"
        assert hb["seed"] == hn["seed"] == seed, (hb["seed"], hn["seed"])
        assert len(eb) == len(en), (len(eb), len(en))
        same = sum(
            1 for x, y in zip(eb, en) if x["factors"] == y["factors"] and x["instruction"] == y["instruction"]
        )
        sb = sum(e["status"] == "succeeded" for e in eb)
        sn = sum(e["status"] == "succeeded" for e in en)
        print(f"seed {seed}: identical start conditions {same}/{len(eb)}; base {sb}/{len(eb)}, new {sn}/{len(en)}")
        print(f"  eval sha {hn['eval_sha256'][:12]}  checkpoint {hn['checkpoint']}")
        for x, y in zip(eb, en):
            xb, xn = x["status"] == "succeeded", y["status"] == "succeeded"
            tot["base"][0] += xb; tot["base"][1] += 1
            tot["new"][0] += xn; tot["new"][1] += 1
            both += xb and xn; base_only += xb and not xn; new_only += xn and not xb; neither += not xb and not xn
            g = hi if x["factors"]["object_position"]["green_block"][1] >= 0.83 else lo
            g["base"][0] += xb; g["base"][1] += 1
            g["new"][0] += xn; g["new"][1] += 1
    for k in ("base", "new"):
        s, n = tot[k]
        l, u = wilson(s, n)
        print(f"{k}: {s}/{n} = {100*s/n:.0f}%  Wilson 95% [{100*l:.0f}%, {100*u:.0f}%]")
    print(f"paired: both {both}, base only {base_only}, new only {new_only}, neither {neither}")
    print(f"exact two-sided sign test p = {sign_test(base_only, new_only):.3f}")
    for name, g in (("bridge start y >= 0.83", hi), ("bridge start y <  0.83", lo)):
        print(f"{name}: base {g['base'][0]}/{g['base'][1]}, new {g['new'][0]}/{g['new'][1]}")


if __name__ == "__main__":
    main()
