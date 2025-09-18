# CS5710 Homework 2 — Part B
# Student: Your Name
# Q8: kNN decision boundaries with sepal length/width

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from matplotlib.colors import ListedColormap

iris = load_iris()
X = iris.data[:, :2]  # only sepal length, sepal width
y = iris.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

ks = [1, 3, 5, 10]
h = 0.02  # step size for mesh

cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

for i, k in enumerate(ks):
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax = axes[i]
    ax.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.6)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap_bold,
               edgecolor='k', s=50, label='train')
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap_bold,
               marker='x', s=50, label='test')
    ax.set_title(f"k = {k}")
    ax.set_xlabel("Sepal length")
    ax.set_ylabel("Sepal width")

plt.tight_layout()
plt.savefig("q8_knn_boundaries.png")
plt.show()

