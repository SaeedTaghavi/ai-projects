"""Two baselines without a language model.

    python baselines.py

* majority: always answer the most common label of the training set.
* tfidf: TF-IDF of words and word pairs, then one logistic regression per
  field. It trains in seconds on a CPU, and the language model has to beat it
  to be worth the trouble.

Both are trained on the same nested training sets as the fine-tuned model,
and on the whole training pool as a reference. Results go to
results/baselines.json.
"""

import argparse
import json
import time
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import DATA, FIELDS, RESULTS, read_jsonl, score, ticket_text


def majority(train, test):
    top = {f: Counter(r[f] for r in train).most_common(1)[0][0] for f in FIELDS}
    return [dict(top) for _ in test]


def tfidf(train, test):
    preds = [{} for _ in test]
    x_train = [ticket_text(r) for r in train]
    x_test = [ticket_text(r) for r in test]
    for f in FIELDS:
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced"),
        )
        model.fit(x_train, [r[f] for r in train])
        for p, label in zip(preds, model.predict(x_test)):
            p[f] = label
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 1000, 3000])
    args = ap.parse_args()

    pool = read_jsonl(DATA / "train.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    results = []
    for n in args.sizes + [len(pool)]:
        train = pool[:n]
        for name, fn in [("majority", majority), ("tfidf", tfidf)]:
            t0 = time.time()
            m = score(test, fn(train, test))
            m.update(method=name, n_train=n, seconds=round(time.time() - t0, 1))
            results.append(m)
            print(
                f"{name:8s} n={n:6d}  all three {m['all_three']:.3f}  "
                + "  ".join(f"{f} {m[f + '_acc']:.3f}" for f in FIELDS)
            )

    # The same classifier on a plain random split, to show what the leak of
    # reworded tickets does to the score (see prepare_data.py).
    rand_train = read_jsonl(DATA / "train_random_split.jsonl")
    rand_test = read_jsonl(DATA / "test_random_split.jsonl")
    for n in args.sizes + [len(rand_train)]:
        m = score(rand_test, tfidf(rand_train[:n], rand_test))
        m.update(method="tfidf_random_split", n_train=n)
        results.append(m)
        print(f"tfidf on the random split, n={n:6d}  all three {m['all_three']:.3f}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
