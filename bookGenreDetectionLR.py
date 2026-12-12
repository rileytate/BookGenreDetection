# Riley Tate and Harrison Niswander
# CS 59300 - Natural Language Processing
# 10-28-26
# NLP Research Project - Logistic Regression Model

#--------------------------------------------------------------------------------------------
#                                 Data Preprocessing
#--------------------------------------------------------------------------------------------
# If throws error when trying to load, use pip install --upgrade kagglehub

# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
# import kagglehub
# from kagglehub import KaggleDatasetAdapter
import pandas
from sklearn.model_selection import train_test_split

# Set the path to the file you'd like to load
file_path = "data.csv"

# Load CSV file
df = pandas.read_csv(file_path)

# # Load the latest version -------------------------------------------------------------------------------
# df = kagglehub.dataset_load(
#   KaggleDatasetAdapter.PANDAS,
#   "elvinrustam/books-dataset",
#   file_path,
#   # Provide any additional arguments like 
#   # sql_query or pandas_kwargs. See the 
#   # documenation for more information:
#   # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
# ) -------------------------------------------------------------------------------------------------------

# drop all columns except for summary and genre
df = df[['summary', 'genre']]

# drop rows in dataset where value is null in summary or genre column
df = df.dropna(subset=['summary', 'genre'])

# lowercase summary & genre data
df['summary'] = df['summary'].str.lower()
df['genre'] = df['genre'].str.lower()

# remove extra whitespace
df['summary'] = df['summary'].str.replace(r'\s+', ' ', regex=True).str.strip()
df['genre'] = df['genre'].str.replace(r'\s+', ' ', regex=True).str.strip()

# Keep the 20 most common categories with enough examples for 10-fold CV
counts = df["genre"].value_counts()
categories = counts[counts >= 10].nlargest(20).index
df = df[df["genre"].isin(categories)].copy()

# define text and labels
X = df['summary']
y = df['genre']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

#--------------------------------------------------------------------------------------------
#                     Logistic Regression -> Hyperparameter Tuning
#--------------------------------------------------------------------------------------------

# import numpy as np

# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import StratifiedKFold, GridSearchCV
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.pipeline import Pipeline

# # Create pipeline to prevent data leakage
# pipeline = Pipeline([
#     ('tfidf', TfidfVectorizer(
#         max_features=100_000,
#         min_df=2,
#         max_df=0.95,
#         ngram_range=(1, 2),
#         sublinear_tf=True,
#         strip_accents='unicode'
#     )),
#     ('lr', LogisticRegression(
#         max_iter=2000,
#         class_weight='balanced'
#     ))
# ])

# # Initialize 10-fold stratified cross validation
# cv_strategy = StratifiedKFold(
#     n_splits=10,
#     shuffle=True,
#     random_state=42
# )

# # Hyperparameters to experiment with
# param_grid = {
#     'lr__C': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
#     'tfidf__max_features': [50_000, 100_000],
#     'tfidf__ngram_range': [(1, 1), (1, 2)]
# }

# # Grid search using macro F1
# grid_search = GridSearchCV(
#     pipeline,
#     param_grid,
#     cv=cv_strategy,
#     scoring='f1_macro',
#     n_jobs=-1,
#     verbose=1
# )

# # Perform hyperparameter tuning
# grid_search.fit(X_train, y_train)

# # Display results
# print("Best Parameters:", grid_search.best_params_)
# print(f"Best Mean F1: {grid_search.best_score_:.4f}")

# # Display additional cross-validation results
# results = grid_search.cv_results_

# print("\nTop 5 Configurations:")

# best_results = np.argsort(results['mean_test_score'])[::-1][:5]

# for index in best_results:
#     print(
#         f"F1: {results['mean_test_score'][index]:.4f} | "
#         f"Parameters: {results['params'][index]}"
#     )

# Results:
# Fitting 10 folds for each of 24 candidates, totalling 240 fits
# Best Parameters: {'lr__C': 2.0, 'tfidf__max_features': 50000, 'tfidf__ngram_range': (1, 1)}
# Best Mean F1: 0.7265

# Top 5 Configurations:
# F1: 0.7265 | Parameters: {'lr__C': 2.0, 'tfidf__max_features': 50000, 'tfidf__ngram_range': (1, 1)}
# F1: 0.7265 | Parameters: {'lr__C': 2.0, 'tfidf__max_features': 100000, 'tfidf__ngram_range': (1, 1)}
# F1: 0.7174 | Parameters: {'lr__C': 5.0, 'tfidf__max_features': 50000, 'tfidf__ngram_range': (1, 1)}
# F1: 0.7174 | Parameters: {'lr__C': 5.0, 'tfidf__max_features': 100000, 'tfidf__ngram_range': (1, 1)}
# F1: 0.7141 | Parameters: {'lr__C': 1.0, 'tfidf__max_features': 100000, 'tfidf__ngram_range': (1, 1)}


#--------------------------------------------------------------------------------------------
#                                      Logistic Regression
#--------------------------------------------------------------------------------------------

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Build the Pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=50_000,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 1),
        sublinear_tf=True,
        strip_accents='unicode'
    )),

    ('lr', LogisticRegression(
        max_iter=2000,
        class_weight='balanced', 
        C = 2.0
    ))
])

pipeline.fit(X_train, y_train)

# Configure 10-Fold Stratified Cross-Validation
# cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Run Cross-Validation with multiple metrics
# scoring = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
# results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
y_pred = cross_val_predict(pipeline, X_test, y_test)

# Print average scores across all 10 folds
# print(f"Mean Accuracy:  {np.mean(results['test_accuracy']):.4f} (+/- {np.std(results['test_accuracy']):.4f})")
# print(f"Mean F1 Score:  {np.mean(results['test_f1_macro']):.4f}")
# print(f"Mean Precision: {np.mean(results['test_precision_macro']):.4f}")
# print(f"Mean Recall:    {np.mean(results['test_recall_macro']):.4f}")

# Display classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=categories,
    zero_division=0
))

# Print Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Plot with readable class names
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=categories)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.tight_layout()
plt.show()

# Results - OUTDATED
# Mean Accuracy:  0.7282 (+/- 0.0198)
# Mean F1 Score:  0.7232
# Mean Precision: 0.7235
# Mean Recall:    0.7344


# Expanded Results
# Classification Report:
#               precision    recall  f1-score   support

#     thriller       0.52      0.58      0.55       102
#      fantasy       0.63      0.78      0.70        88
#      science       0.59      0.66      0.62        65
#      history       0.54      0.62      0.58        60
#       horror       0.67      0.48      0.56        60
#        crime       0.59      0.60      0.59        50
#      romance       0.00      0.00      0.00        11
#   psychology       0.67      0.20      0.31        10
#       sports       0.80      0.40      0.53        10
#       travel       0.00      0.00      0.00        10

#     accuracy                           0.59       466
#    macro avg       0.50      0.43      0.44       466
# weighted avg       0.57      0.59      0.57       466
