
import matplotlib.pyplot as plt

models = [
    "Content-Based",
    "Collaborative Filtering",
    "Popularity-Based",
    "Hybrid"
]

strengths = [
    "Finds similar movies using genres",
    "Uses preferences of similar users",
    "Recommends popular movies",
    "Combines content and user preferences"
]

limitations = [
    "Limited by available movie features",
    "Cold-start and sparse rating problems",
    "May lack personalization",
    "More complex than individual models"
]

print("\n========== MODEL COMPARISON ==========")

for i in range(len(models)):
    print(f"\nModel: {models[i]}")
    print(f"Strength: {strengths[i]}")
    print(f"Limitation: {limitations[i]}")

fig, ax = plt.subplots(figsize=(11, 6))

ax.axis("off")

table_data = [
    [models[i], strengths[i], limitations[i]]
    for i in range(len(models))
]

table = ax.table(
    cellText=table_data,
    colLabels=["Model", "Strength", "Limitation"],
    cellLoc="left",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

plt.title("Movie Recommendation Models Comparison", pad=20)
plt.tight_layout()

plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nComparison completed successfully!")
print("Chart saved as model_comparison.png")
