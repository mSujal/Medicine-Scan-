"""Exp 3: classifier comparison, leave-one-pack-out CV on DEV packs (not held-out)."""
import os

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
df = pd.read_csv("data/category_map.csv", dtype=str).fillna("")
df = df[df["final"].str.strip() != ""].copy()
X = df["ingredients"].str.replace("|", " ", regex=False).str.lower().tolist()
y = df["final"].str.strip().tolist()
classes = sorted(set(y))
print("packs with category:", len(df))
print(pd.Series(y).value_counts().to_string())

models = {
    "majority_baseline": DummyClassifier(strategy="most_frequent"),
    "logreg": LogisticRegression(max_iter=2000, random_state=SEED),
    "tree": DecisionTreeClassifier(random_state=SEED),
    "naive_bayes": MultinomialNB(),
    "knn_k3": KNeighborsClassifier(n_neighbors=3, metric="cosine", algorithm="brute"),
    "svm_linear": SVC(kernel="linear", random_state=SEED),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "vote_lr_nb_svm": VotingClassifier(
        [("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
         ("nb", MultinomialNB()), ("svm", SVC(kernel="linear", random_state=SEED))],
        voting="hard"),
}

summ, perclass = [], []
for name, clf in models.items():
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), clf)
    pred = cross_val_predict(pipe, X, y, cv=LeaveOneOut())
    f1 = f1_score(y, pred, labels=classes, average="macro", zero_division=0)
    acc = sum(a == b for a, b in zip(y, pred)) / len(y)
    rec = recall_score(y, pred, labels=classes, average=None, zero_division=0)
    summ.append({"model": name, "macro_f1": round(f1, 3), "accuracy": round(acc, 3), "n_packs": len(y)})
    for c, r in zip(classes, rec):
        perclass.append({"model": name, "category": c, "recall": round(float(r), 3),
                         "n_packs_in_class": y.count(c)})

os.makedirs("results", exist_ok=True)
s = pd.DataFrame(summ).sort_values("macro_f1", ascending=False)
p = pd.DataFrame(perclass)
s.to_csv("results/exp3_classifier_summary.csv", index=False)
p.to_csv("results/exp3_classifier_per_class.csv", index=False)
print("\n", s.to_string(index=False))
print("\n", p.pivot(index="model", columns="category", values="recall").to_string())
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = s.set_index("model")["macro_f1"].plot.barh(figsize=(7, 4))
    ax.set_xlabel("macro-F1 (leave-one-pack-out, dev, not held-out)")
    plt.tight_layout()
    plt.savefig("results/exp3_classifier_summary.png", dpi=150)
    print("saved PNG")
except ImportError:
    print("matplotlib not installed: run `pip install matplotlib` and rerun for the PNG")