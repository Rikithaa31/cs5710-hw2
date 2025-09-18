# q9_knn_evaluation.py
"""
Q9: Train kNN (k=5) on Iris, print confusion matrix & classification report.
Plot ROC curves (one-vs-rest) and compute AUC.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize

def main():
    iris = load_iris()
    X = iris.data
    y = iris.target
    classes = iris.target_names
    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = KNeighborsClassifier(n_neighbors=5)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))

    # ROC & AUC (One-vs-Rest)
    y_test_bin = label_binarize(y_test, classes=np.unique(y))
    y_score = clf.predict_proba(X_test)
    n_classes = y_test_bin.shape[1]

    fpr = dict(); tpr = dict(); roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure()
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f"{classes[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves (one-vs-rest)')
    plt.legend(loc='lower right')
    plt.show()

    # Macro AUC
    macro_auc = roc_auc_score(y_test_bin, y_score, average='macro')
    print(f"\nMacro AUC (one-vs-rest): {macro_auc:.4f}")

if __name__ == "__main__":
    main()
