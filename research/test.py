import requests
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import ttest_rel

###########################################################
# LOAD EXISTING EMBEDDINGS
###########################################################

df = joblib.load("embeddings.joblib")

print("Embeddings Loaded Successfully!")
print("Total Chunks:", len(df))

###########################################################
# EMBEDDING FUNCTION
###########################################################

def create_embedding(text_list):

    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    embeddings = r.json()["embeddings"]

    return embeddings

###########################################################
# RETRIEVAL FUNCTION
###########################################################

def retrieve(query, top_k=5):

    # Query embedding
    query_embedding = create_embedding([query])[0]

    # Document embeddings
    document_embeddings = np.vstack(df['embedding'].values)

    # Cosine similarity
    similarities = cosine_similarity(
        [query_embedding],
        document_embeddings
    )[0]

    # Top K indices
    top_indices = similarities.argsort()[-top_k:][::-1]

    # Results
    results = df.iloc[top_indices]

    # Scores
    top_scores = similarities[top_indices]

    return results, top_scores

###########################################################
# TEST QUERIES
###########################################################

test_queries = [

    "What is a Python list?",

    "How does a for loop work?",

    "What is inheritance?",

    "What is exception handling?",

    "How do you open a file in Python?"
]

###########################################################
# RUN TESTS
###########################################################

all_similarity_scores = []

evaluation_results = []

for query in test_queries:

    print("\n" + "="*70)
    print("QUERY:", query)
    print("="*70)

    results, scores = retrieve(query)

    for i, (_, row) in enumerate(results.iterrows()):

        print(f"\nTOP {i+1}")

        print("Similarity Score:", round(scores[i], 4))

        print("\nTEXT:")
        print(row['text'][:300])

        all_similarity_scores.append(scores[i])

        evaluation_results.append({
            "query": query,
            "rank": i + 1,
            "similarity_score": float(scores[i])
        })

###########################################################
# CONVERT TO NUMPY ARRAY
###########################################################

scores_array = np.array(all_similarity_scores)

###########################################################
# MEAN
###########################################################

mean_score = np.mean(scores_array)

###########################################################
# STANDARD DEVIATION
###########################################################

std_score = np.std(scores_array, ddof=1)

###########################################################
# VARIANCE
###########################################################

variance_score = np.var(scores_array, ddof=1)

###########################################################
# 95% CONFIDENCE INTERVAL
###########################################################

n = len(scores_array)

ci = 1.96 * (std_score / np.sqrt(n))

ci_lower = mean_score - ci
ci_upper = mean_score + ci

###########################################################
# PRINT FINAL STATISTICS
###########################################################

print("\n" + "="*70)
print("FINAL NUMERICAL RESULTS")
print("="*70)

print(f"\nTotal Samples: {n}")

print(f"\nMean Similarity Score: {mean_score:.4f}")

print(f"\nStandard Deviation: {std_score:.4f}")

print(f"\nVariance: {variance_score:.4f}")

print(f"\n95% Confidence Interval:")
print(f"[{ci_lower:.4f}, {ci_upper:.4f}]")

###########################################################
# EXAMPLE BASELINE COMPARISON
###########################################################
# Replace these with your REAL scores
###########################################################

rag_scores = np.array([
    0.91, 0.88, 0.90, 0.92, 0.89
])

baseline_scores = np.array([
    0.54, 0.58, 0.55, 0.57, 0.53
])

###########################################################
# PAIRED T-TEST
###########################################################

t_stat, p_value = ttest_rel(
    rag_scores,
    baseline_scores
)

###########################################################
# PRINT T-TEST RESULTS
###########################################################

print("\n" + "="*70)
print("SIGNIFICANCE TEST")
print("="*70)

print(f"\nT-Statistic: {t_stat:.4f}")

print(f"\nP-Value: {p_value:.8f}")

if p_value < 0.05:

    print("\nResult is statistically significant")

else:

    print("\nResult is NOT statistically significant")

###########################################################
# SAVE RESULTS
###########################################################

results_df = pd.DataFrame(evaluation_results)

results_df.to_csv(
    "retrieval_evaluation_results.csv",
    index=False
)

print("\nSaved retrieval results CSV")

###########################################################
# SAVE FINAL REPORT
###########################################################

final_report = {

    "mean_similarity_score": float(mean_score),

    "standard_deviation": float(std_score),

    "variance": float(variance_score),

    "confidence_interval_lower": float(ci_lower),

    "confidence_interval_upper": float(ci_upper),

    "t_statistic": float(t_stat),

    "p_value": float(p_value)
}

import json

with open("final_statistics.json", "w") as f:

    json.dump(final_report, f, indent=4)

print("\nSaved final_statistics.json")

###########################################################
# PAPER READY OUTPUT
###########################################################

print("\n" + "="*70)
print("PAPER READY")
print("="*70)

print(
    f"\nSimilarity Score = "
    f"{mean_score:.4f} ± {std_score:.4f}"
)

print(
    f"\n95% Confidence Interval = "
    f"[{ci_lower:.4f}, {ci_upper:.4f}]"
)

print(
    f"\nPaired t-test p-value = "
    f"{p_value:.8f}"
)

print("\nDONE!")