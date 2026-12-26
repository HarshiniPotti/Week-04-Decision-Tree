"""Wine decision-tree evaluation, development tuning, and final test."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def main():
    data = load_wine()
    X, y = data.data, data.target
    class_names = data.target_names

    # Stratified 60/20/20 split: train first, then split remaining 40% equally.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp,
        random_state=RANDOM_STATE
    )

    lines = []
    def log(message=""):
        print(message)
        lines.append(str(message))

    log("WINE DATASET – DECISION TREE EVALUATION")
    log(f"Rows: {len(X)} | Features: {X.shape[1]} | Classes: {list(class_names)}")
    log(f"Split sizes: train={len(X_train)}, development={len(X_dev)}, test={len(X_test)}")
    log("Split strategy: stratified 60% / 20% / 20%")

    # Compare depths 1, 3, 5 using stratified 5-fold CV on training folds.
    log("\n5-fold stratified CV on training data (depths 1, 3, 5):")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for depth in (1, 3, 5):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        log(f"depth={depth}: fold macro-F1={np.round(scores, 4).tolist()}, mean={scores.mean():.4f}")

    # Training-vs-development comparison for shallow and unrestricted trees.
    log("\nTraining vs development comparison:")
    for label, depth in (("shallow (depth=1)", 1), ("unrestricted", None)):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        train_score = f1_score(y_train, model.predict(X_train), average="macro")
        dev_score = f1_score(y_dev, model.predict(X_dev), average="macro")
        log(f"{label}: train macro-F1={train_score:.4f}, development macro-F1={dev_score:.4f}")

    # Small hyperparameter grid; development data selects the configuration.
    log("\nDevelopment-set grid (macro-F1):")
    candidates = []
    for depth in (1, 2, 3, 4, 5, None):
        for leaf in (1, 2, 4, 6):
            model = DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=leaf, random_state=RANDOM_STATE
            )
            model.fit(X_train, y_train)
            score = f1_score(y_dev, model.predict(X_dev), average="macro")
            candidates.append((score, depth, leaf))
            log(f"max_depth={depth}, min_samples_leaf={leaf}: dev macro-F1={score:.4f}")

    # Deterministic tie-breaking: higher score, then shallower depth, then larger leaf.
    best_score, best_depth, best_leaf = sorted(
        candidates,
        key=lambda item: (-item[0], float("inf") if item[1] is None else item[1], -item[2])
    )[0]
    log(f"\nSelected on development set: max_depth={best_depth}, "
        f"min_samples_leaf={best_leaf}, dev macro-F1={best_score:.4f}")

    # Fit selected configuration on train + development, then test once.
    X_train_dev = np.vstack([X_train, X_dev])
    y_train_dev = np.concatenate([y_train, y_dev])
    final_model = DecisionTreeClassifier(
        max_depth=best_depth, min_samples_leaf=best_leaf, random_state=RANDOM_STATE
    )
    final_model.fit(X_train_dev, y_train_dev)
    test_pred = final_model.predict(X_test)

    cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(class_names)))
    macro_f1 = f1_score(y_test, test_pred, average="macro")
    log("\nHELD-OUT TEST RESULTS")
    log(f"Test accuracy: {accuracy_score(y_test, test_pred):.4f}")
    log(f"Test macro-F1: {macro_f1:.4f}")
    log("Confusion matrix (rows=true class, columns=predicted class):")
    log(str(cm))
    log("\nPer-class scores:")
    log(classification_report(
        y_test, test_pred, labels=np.arange(len(class_names)),
        target_names=class_names, zero_division=0
    ))

    mistakes = np.flatnonzero(test_pred != y_test)
    if len(mistakes):
        i = int(mistakes[0])
        log("Example classification error:")
        log(f"Test row index={i}; true={class_names[y_test[i]]}; "
            f"predicted={class_names[test_pred[i]]}.")
        log("Observation: these two classes share overlapping chemical measurements, "
            "so a threshold-based tree can assign a borderline sample to the wrong class.")
    else:
        log("No test mistakes occurred for this split; inspect the confusion matrix.")
        log("Observation: zero errors on this small test subset does not guarantee "
            "perfect performance on new data.")

    # Save labelled confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm)
    ax.set(
        xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
        xticklabels=class_names, yticklabels=class_names,
        xlabel="Predicted class", ylabel="True class",
        title="Wine dataset – held-out test confusion matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    (OUT / "results.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nSaved results to {OUT / 'results.txt'}")
    log(f"Saved confusion matrix to {OUT / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
