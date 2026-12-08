import pandas as pd
import matplotlib.pyplot as plt

data = {
    "Model": [
        "Logistic Regression",
        "LSTM"
    ],
    "Accuracy": [0.4167, 0.50],
    "Macro F1": [0.33, 0.41]
}

df = pd.DataFrame(data)

print("\nMODEL COMPARISON")
print(df.to_string(index=False))

df.to_csv("model_comparison.csv", index=False)

df.set_index("Model").plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Sentiment Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("\nComparison saved successfully!")