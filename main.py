# =====================================================
# VIRTUALWORKS AI & MACHINE LEARNING INTERNSHIP
# TASK 1: IRIS FLOWER CLASSIFIER
# =====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

print("IRIS FLOWER CLASSIFIER")
print("=" * 50)

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = iris.target_names[y]

print("\nDATASET PREVIEW")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFlower Distribution:")
print(df["species"].value_counts())

plt.figure(figsize=(8, 5))

for species in range(3):
    plt.scatter(
        X[y == species, 0],
        X[y == species, 2],
        label=iris.target_names[species]
    )

plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.title("Iris Flower Dataset")
plt.legend()
plt.grid()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING DATA")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test, baseline_pred
)

print("\nBASELINE MODEL ACCURACY:")
print(f"{baseline_accuracy * 100:.2f}%")

knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

knn_accuracy = accuracy_score(
    y_test, knn_pred
)

print("\nKNN MODEL ACCURACY:")
print(f"{knn_accuracy * 100:.2f}%")

decision_tree = DecisionTreeClassifier(
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_pred = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(
    y_test, dt_pred
)

print("\nDECISION TREE MODEL ACCURACY:")
print(f"{dt_accuracy * 100:.2f}%")
results = pd.DataFrame({
    "Model": [
        "Baseline",
        "KNN",
        "Decision Tree"
    ],
    "Accuracy (%)": [
        baseline_accuracy * 100,
        knn_accuracy * 100,
        dt_accuracy * 100
    ]
})

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

plt.figure(figsize=(8, 5))

plt.bar(
    results["Model"],
    results["Accuracy (%)"]
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 105)

plt.show()

cm = confusion_matrix(y_test, dt_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot(cmap="Blues")

plt.title("Decision Tree Confusion Matrix")
plt.show()

print("\nCONFUSION MATRIX:")
print(cm)
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        dt_pred,
        target_names=iris.target_names
    )
)

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = decision_tree.predict(new_flower)

print("\nNEW FLOWER PREDICTION")
print("Sepal Length:", new_flower[0][0])
print("Sepal Width:", new_flower[0][1])
print("Petal Length:", new_flower[0][2])
print("Petal Width:", new_flower[0][3])

print(
    "Predicted Flower:",
    iris.target_names[prediction[0]]
)

joblib.dump(decision_tree, "iris_model.pkl")

print("\nModel saved successfully as iris_model.pkl")

print("\n" + "=" * 50)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 50)

print(f"Baseline Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"KNN Accuracy: {knn_accuracy * 100:.2f}%")
print(f"Decision Tree Accuracy: {dt_accuracy * 100:.2f}%")

print("\nThank You!")
