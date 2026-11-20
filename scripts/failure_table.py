"""Failure-analysis table from results/text_final_per_image.csv (text branch, DEV, dictionary has eval packs).
failure_type is rule-derived from the numbers. 'your_note' is for YOU to fill after looking at the photo."""
import pandas as pd
import yaml

cfg = yaml.safe_load(open("config.yaml"))
d = cfg["decision"]
df = pd.read_csv("results/text_final_per_image.csv")


def kind(r):
    conf = r.top_score >= d["min_score"] and r.margin >= d["min_margin"]
    poss = r.top_score >= d["possible_score"] and r.margin >= d["min_margin"]
    if r.hit and conf:
        return "ok: confident and correct"
    if r.hit:
        return "correct but not confident (possible/abstain)"
    if r.top_score >= 0.6 and r.top != r.brand:
        return "missed: wrong brand scored >= 0.6"
    return "missed: no usable brand signal"


df["failure_type"] = df.apply(kind, axis=1)
df["ing"] = df.ing_found.astype(str) + "/" + df.ing_total.astype(str)
df["your_note"] = ""
out = df[["strip_id", "form", "brand", "true_score", "rank", "top", "top_score", "margin", "ing", "n_rot",
          "failure_type", "your_note"]]
out.to_csv("results/failure_table.csv", index=False)
print(out.sort_values("failure_type").to_string(index=False))
print("\n", out["failure_type"].value_counts().to_string())
