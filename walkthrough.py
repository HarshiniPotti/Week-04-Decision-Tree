"""Small, self-contained decision-tree walkthrough using 15 illustrative rows."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Illustrative sample input: replace with the exact Sheet 3 sample if it differs.
X = [
    [1, 20], [2, 21], [1, 22], [2, 23], [3, 24],
    [6, 30], [7, 31], [6, 32], [7, 33], [8, 34],
    [11, 40], [12, 41], [11, 42], [12, 43], [13, 44],
]
y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X, y)
predictions = model.predict(X)

print("Sheet 3-style walkthrough (illustrative 15-row sample)")
print("Actual labels:    ", y)
print("Predicted labels: ", predictions.tolist())
print(f"Training accuracy: {accuracy_score(y, predictions):.3f}")
print("Observation: the small sample is easy to separate; training accuracy alone")
print("does not show how well a model generalizes to unseen data.")
