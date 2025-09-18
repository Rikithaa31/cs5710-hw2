# CS5710 Homework 2 — Part B
# Student: Rikithaa sai dakoju
# Q7: Decision Tree on Iris dataset

import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

depths = [1, 2, 3]
results = {}

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, clf.predict(X_train))
    test_acc = accuracy_score(y_test, clf.predict(X_test))
    results[d] = (train_acc, test_acc)
    print(f"max_depth={d} -> train={train_acc:.3f}, test={test_acc:.3f}")

print("\nInterpretation:")
for d, (train_acc, test_acc) in results.items():
    if train_acc < 0.9:
        tag = "Underfitting"
    elif train_acc - test_acc > 0.1:
        tag = "Possible overfitting"
    else:
        tag = "Balanced"
    print(f"Depth {d}: {tag}")

