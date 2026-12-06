from scipy.stats import ttest_rel

rag_scores = [
    0.91, 0.88, 0.92, 0.89
]

baseline_scores = [
    0.54, 0.61, 0.57, 0.58
]

t_stat, p_value = ttest_rel(
    rag_scores,
    baseline_scores
)

print("t-statistic:", t_stat)
print("p-value:", p_value)