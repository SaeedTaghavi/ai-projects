"""Download the tickets, keep the English ones, and split them without leaks.

    python prepare_data.py

Writes data/test.jsonl (500 tickets), data/val.jsonl (200) and data/train.jsonl
(everything else, shuffled). Training scripts take the first N lines of
train.jsonl, so a run on 300 tickets uses the 100 of the smaller run plus 200
more: the learning curve compares nested training sets.

Why the split is by group
-------------------------
The dataset holds several rewordings of most tickets, with the same labels.
Exact duplicates are easy to drop, but the rewordings differ in a few words.
With a plain random split, more than half of the test tickets have a
rewording in the training set, and a model that memorises scores well without
learning anything that carries over to new tickets. So tickets are linked
when the cosine similarity of their TF-IDF vectors is at least --sim, linked
tickets form a group, and test and validation tickets are drawn as whole
groups. The script prints how many test tickets have a close neighbour in the
training set, for a random split and for the group split.

The dataset is CC BY-NC 4.0, so it is downloaded here rather than stored in
the repository.
"""

import argparse
import random
from collections import Counter, defaultdict

import numpy as np
from datasets import load_dataset
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DATA, DATASET, FIELDS, LABELS, SEED, write_jsonl


def tfidf(rows):
    return TfidfVectorizer(sublinear_tf=True).fit_transform([r["body"] for r in rows])


def groups_of_near_duplicates(x, sim, chunk=2000):
    n = x.shape[0]
    ii, jj = [], []
    for a in range(0, n, chunk):
        s = (x[a : a + chunk] @ x.T).toarray()
        i, j = np.where(s >= sim)
        ii.append(i + a)
        jj.append(j)
    i, j = np.concatenate(ii), np.concatenate(jj)
    _, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    return label


def leak_report(x, test_idx, train_idx, label):
    s = (x[test_idx] @ x[train_idx].T).toarray()
    best = s.max(axis=1)
    return ", ".join(f"{(best >= t).mean():5.1%} at >= {t}" for t in (0.5, 0.6, 0.7, 0.9)) + f"  [{label}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--sim", type=float, default=0.6)
    ap.add_argument("--max-group", type=int, default=20, help="largest group allowed in test or val")
    args = ap.parse_args()

    ds = load_dataset(DATASET, split="train")
    print(f"downloaded: {len(ds)} tickets")

    rows, seen = [], set()
    dropped = Counter()
    for r in ds:
        if r["language"] != "en":
            dropped["not English"] += 1
            continue
        if any(r[f] not in LABELS[f] for f in FIELDS):
            dropped["label missing or unknown"] += 1
            continue
        body = (r["body"] or "").strip()
        if not body:
            dropped["empty body"] += 1
            continue
        if body in seen:
            dropped["exact duplicate body"] += 1
            continue
        seen.add(body)
        rows.append({"subject": r["subject"], "body": body, **{f: r[f] for f in FIELDS}})
    print(f"kept: {len(rows)}")
    for why, n in dropped.most_common():
        print(f"  dropped {n:6d}  {why}")

    x = tfidf(rows)
    label = groups_of_near_duplicates(x, args.sim)
    members = defaultdict(list)
    for i, g in enumerate(label):
        members[g].append(i)
    sizes = Counter(len(m) for m in members.values())
    print(
        f"\n{len(members)} groups at similarity >= {args.sim}: {sizes[1]} single tickets, "
        f"largest {max(len(m) for m in members.values())}"
    )

    rng = random.Random(SEED)
    order = list(members)
    rng.shuffle(order)
    test_idx, val_idx, train_idx = [], [], []
    for g in order:
        m = members[g]
        if len(m) <= args.max_group and len(test_idx) + len(m) <= args.n_test:
            test_idx += m
        elif len(m) <= args.max_group and len(val_idx) + len(m) <= args.n_val:
            val_idx += m
        else:
            train_idx += m
    rng.shuffle(train_idx)

    # For comparison: what a plain random split of the same size would leak.
    shuffled = list(range(len(rows)))
    rng.shuffle(shuffled)
    rand_test, rand_train = shuffled[: args.n_test], shuffled[args.n_test + args.n_val :]
    print("\ntest tickets whose closest training ticket has cosine similarity")
    print("  " + leak_report(x, rand_test, rand_train, "random split"))
    print("  " + leak_report(x, test_idx, train_idx, "group split"))

    write_jsonl(DATA / "train.jsonl", [rows[i] for i in train_idx])
    write_jsonl(DATA / "val.jsonl", [rows[i] for i in val_idx])
    write_jsonl(DATA / "test.jsonl", [rows[i] for i in test_idx])
    write_jsonl(DATA / "test_random_split.jsonl", [rows[i] for i in rand_test])
    write_jsonl(DATA / "train_random_split.jsonl", [rows[i] for i in rand_train])
    print(f"\ntrain {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")

    for f in FIELDS:
        counts = Counter(rows[i][f] for i in test_idx)
        print(f"\ntest set, {f}: " + ", ".join(f"{label} {n}" for label, n in counts.most_common()))


if __name__ == "__main__":
    main()
