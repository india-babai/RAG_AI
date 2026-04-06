"""
Test onl.py — Standalone test script for experimentation.
Not part of the main app. Run with: python "Test onl.py"
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ── Load the same embedding model used by the app ─────────────────────────────
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print(f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}\n")


# ── Sample texts: mix of similar and dissimilar topics ────────────────────────
texts = [
    # Finance / Quant
    "Linear factor models decompose asset returns into systematic risk factors",
    "Portfolio optimization using mean-variance framework minimizes risk for a given return",
    "The capital asset pricing model relates expected return to market beta",

    # Cooking
    "Preheat the oven to 350 degrees and bake the chicken for 45 minutes",
    "Add two cups of flour and a pinch of salt to the mixing bowl",

    # Sports
    "The striker scored a hat-trick in the Champions League final",

    # Weather
    "Heavy rainfall is expected across the eastern coast this weekend",
]

labels = [
    "Factor models",
    "Portfolio optimization",
    "CAPM / beta",
    "Baking chicken",
    "Flour recipe",
    "Football goal",
    "Weather forecast",
]


# ── Generate embeddings ───────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Generating embeddings")
print("=" * 60)

embeddings = model.encode(texts)

for i, (label, emb) in enumerate(zip(labels, embeddings)):
    print(f"\n[{i}] {label}")
    print(f"    Text: \"{texts[i][:60]}...\"")
    print(f"    Vector (first 8 dims): [{', '.join(f'{v:.4f}' for v in emb[:8])}  ...]")
    print(f"    Vector shape: {emb.shape}")


# ── Compute pairwise similarity ───────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("STEP 2: Cosine similarity matrix")
print("=" * 60)
print("(1.00 = identical, 0.00 = unrelated, -1.00 = opposite)\n")

sim_matrix = cosine_similarity(embeddings)

# Print header
header = "                    " + "  ".join(f"{l[:8]:>8}" for l in labels)
print(header)
print("-" * len(header))

for i, label in enumerate(labels):
    row = f"{label:>18}  "
    for j in range(len(labels)):
        score = sim_matrix[i][j]
        if i == j:
            row += f"{'  ---':>10}"
        else:
            row += f"{score:>10.3f}"
    print(row)


# ── Find most/least similar pairs ─────────────────────────────────────────────
print("\n\n" + "=" * 60)
print("STEP 3: Most and least similar pairs")
print("=" * 60)

pairs = []
for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        pairs.append((sim_matrix[i][j], labels[i], labels[j]))

pairs.sort(key=lambda x: x[0], reverse=True)

print("\nTop 5 MOST similar:")
for score, a, b in pairs[:5]:
    print(f"  {score:.3f}  {a}  <-->  {b}")

print("\nTop 5 LEAST similar:")
for score, a, b in pairs[-5:]:
    print(f"  {score:.3f}  {a}  <-->  {b}")


# ── Interactive: user query similarity ────────────────────────────────────────
print("\n\n" + "=" * 60)
print("STEP 4: Interactive query (type 'quit' to exit)")
print("=" * 60)

while True:
    query = input("\nEnter a text to find similar matches: ").strip()
    if not query or query.lower() in ("quit", "exit", "q"):
        print("Done!")
        break

    query_emb = model.encode([query])
    scores = cosine_similarity(query_emb, embeddings)[0]

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    print(f"\nResults for: \"{query}\"")
    print("-" * 50)
    for idx, score in ranked:
        bar = "#" * int(score * 30)
        print(f"  {score:.3f}  {bar:30s}  {labels[idx]}")
