# Week 04 – Decision Tree Classification and Model Evaluation

## Project title
Decision Tree Classification and Model Evaluation

## Overview
This practical evaluates Decision Tree classifiers with the built-in scikit-learn Wine dataset. It compares shallow and unrestricted trees, tunes tree depth and minimum leaf size using a development set, and evaluates the selected configuration once on a held-out test set. It also calculates regression metrics on a small numeric example.

## Folder structure
```text
week-04/
├── walkthrough/
│   └── walkthrough.py
├── decision_tree/
│   └── decision_tree_evaluation.py
├── regression/
│   └── regression_metrics.py
├── tests/
│   └── test_cases.py
├── outputs/
│   └── (generated when scripts are run)
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.9+
- scikit-learn
- numpy
- matplotlib

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run
From inside the `week-04` folder:
```bash
python walkthrough/walkthrough.py
python decision_tree/decision_tree_evaluation.py
python regression/regression_metrics.py
python -m unittest discover -s tests -v
```

The decision-tree script creates `outputs/results.txt` and `outputs/confusion_matrix.png`.

## Method and split strategy
- Dataset: `sklearn.datasets.load_wine()` (built-in scikit-learn dataset; no external download).
- Split: stratified 60% training, 20% development, 20% test.
- The split is stratified so that the class proportions are approximately preserved in each subset.
- Candidate configurations are selected using development-set macro F1. The test set is kept separate until the configuration is selected.
- The script also performs 5-fold stratified cross-validation on the training portion for tree depths 1, 3 and 5.

## Pipeline and model settings
The model is a `DecisionTreeClassifier` with `random_state=42`. Candidate settings are:
- `max_depth`: 1, 2, 3, 4, 5, or unrestricted (`None`)
- `min_samples_leaf`: 1, 2, 4, or 6

No feature scaling is required for a Decision Tree because its split decisions are based on feature thresholds and are not distance-based.

## Data provenance
The classification data comes from `sklearn.datasets.load_wine`, a built-in dataset distributed with scikit-learn. The walkthrough uses a small, self-created sample of 15 rows so that the code can run without a separate input file. The regression example uses self-created numeric actual and predicted values.

## What to observe
After running the scripts, inspect the actual metrics printed in the terminal and saved in `outputs/results.txt`. Compare:
1. Training and development scores for shallow and unrestricted trees.
2. Cross-validation scores for depths 1, 3 and 5.
3. Development macro F1 across the depth/leaf-size grid.
4. The final test confusion matrix and per-class precision, recall and F1.
5. At least one misclassified test example and its true/predicted class.

A deeper tree can fit the training data more closely but may generalize less well. The development set helps identify a useful balance.

## Why the test set is not used for tuning
Repeatedly selecting settings based on test results leaks information from the test set into model development. This can make the final score optimistically biased. The development set is used for model selection; the held-out test set is used once for the final, unbiased evaluation of the chosen configuration.

## Boundary and regression tests
The tests cover empty inputs, a single item, zero, negative values and duplicate values for the small helper function. Re-run the full test suite after any code change.

## Submission checklist
- [ ] Run all three scripts.
- [ ] Run the unit tests.
- [ ] Check the generated `outputs/results.txt` and confusion-matrix image.
- [ ] Add screenshots of your actual terminal output if required by your instructor.
- [ ] Commit the complete `week-04` folder to an accessible GitHub repository.
- [ ] Submit the GitHub folder or repository URL in the Week 04 form.

## Walkthrough note
The assignment says to reproduce the supplied Sheet 3 walkthrough. Since the exact Sheet 3 code/input was not attached here, this folder includes a clearly labelled, self-contained 15-row walkthrough example. If your Sheet 3 contains different sample values or code, replace the example in `walkthrough/walkthrough.py` with those exact supplied inputs before submission.
