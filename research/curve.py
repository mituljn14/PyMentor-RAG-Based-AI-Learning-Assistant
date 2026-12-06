import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

###########################################################
# LOAD RETRIEVAL RESULTS CSV
###########################################################

df = pd.read_csv("retrieval_evaluation_results.csv")

print(df.head())

###########################################################
# GROUP BY RANK
###########################################################

rank_stats = df.groupby("rank")["similarity_score"].agg(
    ["mean", "std"]
).reset_index()

print(rank_stats)

###########################################################
# COMPUTE 95% CONFIDENCE INTERVAL
###########################################################

n = df.groupby("rank").size().values

rank_stats["ci"] = 1.96 * (
    rank_stats["std"] / np.sqrt(n)
)

###########################################################
# PLOT RETRIEVAL CURVE
###########################################################

plt.figure(figsize=(8, 5))

plt.plot(
    rank_stats["rank"],
    rank_stats["mean"],
    marker='o',
    linewidth=2
)

###########################################################
# ERROR BARS
###########################################################

plt.errorbar(
    rank_stats["rank"],
    rank_stats["mean"],
    yerr=rank_stats["ci"],
    fmt='o',
    capsize=5
)

###########################################################
# LABELS
###########################################################

plt.xlabel("Retrieval Rank")

plt.ylabel("Mean Similarity Score")

plt.title("Retrieval Similarity by Rank")

plt.xticks(rank_stats["rank"])

plt.grid(True)

###########################################################
# SAVE FIGURE
###########################################################

plt.savefig(
    "retrieval_similarity_curve.png",
    dpi=300,
    bbox_inches='tight'
)

###########################################################
# SHOW PLOT
###########################################################

plt.show()

print("\nCurve saved as retrieval_similarity_curve.png")