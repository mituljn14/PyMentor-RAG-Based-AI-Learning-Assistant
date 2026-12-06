import matplotlib.pyplot as plt
import numpy as np

###########################################################
# METRICS
###########################################################

metrics = [
    "Faithfulness",
    "Answer Relevancy"
]

rag_scores = [
    0.91,
    0.88
]

baseline_scores = [
    0.54,
    0.61
]

###########################################################
# BAR POSITIONS
###########################################################

x = np.arange(len(metrics))

width = 0.35

###########################################################
# CREATE FIGURE
###########################################################

plt.figure(figsize=(8,5))

###########################################################
# BARS
###########################################################

plt.bar(
    x - width/2,
    rag_scores,
    width,
    label='EduRAG'
)

plt.bar(
    x + width/2,
    baseline_scores,
    width,
    label='Baseline'
)

###########################################################
# LABELS
###########################################################

plt.xlabel("Evaluation Metrics")

plt.ylabel("Score")

plt.title("EduRAG vs Baseline Performance")

plt.xticks(x, metrics)

plt.ylim(0, 1)

plt.legend()

plt.grid(True, axis='y')

###########################################################
# SAVE FIGURE
###########################################################

plt.savefig(
    "rag_vs_baseline_bar_chart.png",
    dpi=300,
    bbox_inches='tight'
)

###########################################################
# SHOW FIGURE
###########################################################

plt.show()

print("Bar chart saved as rag_vs_baseline_bar_chart.png")