# Hotel Booking Cancellation Prediction — SVM Model

## Student contribution
**IT25101443 — Support Vector Machine (SVM)**

This cleaned project uses the two processed train/test datasets supplied for the SVM modelling stage.

### Datasets
- `data/processed/hotel_bookings_train_processed.csv` — 69,916 rows
- `data/processed/hotel_bookings_test_processed.csv` — 17,480 rows
- 258 processed model features plus the `is_canceled` target

The feature columns are already numeric and include the upstream transformed numerical features and one-hot encoded categorical features. Therefore this SVM notebook **does not repeat encoding, scaling, or train/test splitting**.

## Workflow
1. Load the processed train/test files.
2. Validate columns, target, missing values, and numeric feature types.
3. Separate `X_train`, `y_train`, `X_test`, `y_test`.
4. Train a baseline `LinearSVC`.
5. Evaluate Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix.
6. Tune `C` and `class_weight` using `GridSearchCV` with F1 scoring.
7. Evaluate the tuned SVM on the untouched supplied test set.
8. Perform 5-fold Stratified K-Fold cross-validation.
9. Save models, figures, parameters, and evaluation tables.

## Actual model results

| Metric | Baseline SVM | Tuned SVM |
|---|---:|---:|
| Accuracy | 0.7953 | 0.7489 |
| Precision | 0.6973 | 0.5298 |
| Recall | 0.4512 | 0.7692 |
| F1 Score | 0.5479 | 0.6275 |
| ROC-AUC | 0.8358 | 0.8371 |

**Best hyperparameters:** `{'model__C': 0.1, 'model__class_weight': 'balanced'}`  
**5-fold CV F1:** `0.6280 ± 0.0023`

### Interpretation
The baseline SVM has higher overall accuracy and precision. The tuned SVM uses balanced class weighting and substantially improves cancellation recall and F1 score. If the business priority is to identify more actual cancellations, the tuned SVM is more useful even though raw accuracy is lower.

## How to run
1. Extract the ZIP.
2. Open a terminal in the project root and start Jupyter Notebook/Lab.
3. Open `notebooks/IT25101443_SVM_Model_Pipeline.ipynb`.
4. Select **Kernel → Restart Kernel and Run All Cells**.
5. Review the baseline results, GridSearchCV best parameters, tuned results, confusion matrices, comparison table, and 5-fold CV.

## Target
- `0` = Not Cancelled
- `1` = Cancelled
