# Hotel Booking Cancellation Prediction Using SVM

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-SVM-blue)

## Project Overview

This project implements a Support Vector Machine (SVM) classification model to predict hotel booking cancellations using processed historical booking data.

The objective is to identify bookings that are likely to be cancelled, supporting better decision-making, reservation management, and operational planning in the hospitality industry.

## Project Objectives

- Develop a baseline SVM classification model.
- Optimize model performance through hyperparameter tuning.
- Evaluate classification performance using multiple metrics.
- Compare baseline and optimized models.
- Validate model performance using stratified cross-validation.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Joblib

## Dataset Information

| Dataset | Records |
|---|---:|
| Training dataset | 69,916 |
| Testing dataset | 17,480 |
| Total records | 87,396 |
| Model features | 258 |

Target variable: `is_canceled`

- 0 — Booking not cancelled
- 1 — Booking cancelled

The project uses previously processed numerical and one-hot encoded features.

## Machine Learning Workflow

1. Load processed training and testing datasets.
2. Validate data quality and feature consistency.
3. Separate features and target variables.
4. Train a baseline LinearSVC model.
5. Evaluate baseline performance.
6. Optimize hyperparameters using GridSearchCV.
7. Evaluate the tuned SVM model.
8. Perform 5-fold stratified cross-validation.
9. Export trained models, evaluation results, and visualizations.

## Model Performance

| Evaluation Metric | Baseline SVM | Tuned SVM |
|---|---:|---:|
| Accuracy | 79.53% | 74.89% |
| Precision | 69.73% | 52.98% |
| Recall | 45.12% | 76.92% |
| F1 Score | 54.79% | 62.75% |
| ROC-AUC | 83.58% | 83.71% |

### Best Hyperparameters

- C: 0.1
- Class weight: balanced
- Optimization metric: F1 Score

### Cross-Validation

5-fold stratified cross-validation F1 score: 0.6280 ± 0.0023

## Results and Insights

The baseline model achieved higher overall accuracy and precision. However, the optimized model significantly improved recall and F1 score.

The tuned model is better suited to identifying a larger proportion of actual hotel booking cancellations, although this comes at the cost of lower precision and accuracy.

## Project Visualizations

### Baseline SVM Confusion Matrix

![Baseline SVM](results/figures/baseline_svm_confusion_matrix.png)

### Tuned SVM Confusion Matrix

![Tuned SVM](results/figures/tuned_svm_confusion_matrix.png)

### Model Performance Comparison

![Model Comparison](results/figures/svm_baseline_vs_tuned.png)

## Installation and Usage

Clone the repository and navigate to the project directory.

Install the required dependencies:

`pip install -r requirements.txt`

Start Jupyter Notebook:

`jupyter notebook`

Open the SVM model pipeline notebook inside the notebooks directory and run all cells.

The processed training and testing datasets must be available in the data/processed directory to reproduce the results.

## Skills Demonstrated

- Supervised machine learning
- Binary classification
- Support Vector Machines
- Model optimization
- Hyperparameter tuning
- Classification performance evaluation
- Class imbalance handling
- Cross-validation
- Data visualization
- Model serialization

## Academic Project

Year 2 — Semester 1 | Machine Learning Academic Group Project

Individual contribution: Support Vector Machine (SVM) model development, optimization, and evaluation.

## Author

Minuka Dinsitha

Cybersecurity Undergraduate | SLIIT

Developed as part of an academic machine learning project.
