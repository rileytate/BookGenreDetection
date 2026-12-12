# Riley Tate and Harrison Niswander
# CS 59300 - Natural Language Processing
# 10-28-26
# NLP Research Project - Decision Tree Model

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

df = pandas.read_csv(file_path)

# Load the latest version
# df = kagglehub.dataset_load(
#   KaggleDatasetAdapter.PANDAS,
#   "elvinrustam/books-dataset",
#   file_path,
#   # Provide any additional arguments like 
#   # sql_query or pandas_kwargs. See the 
#   # documenation for more information:
#   # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
# )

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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

#--------------------------------------------------------------------------------------------
#                          Decision Tree -> Hyperparameter Tuning
#--------------------------------------------------------------------------------------------

# import numpy as np
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.model_selection import StratifiedKFold, GridSearchCV
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.pipeline import Pipeline

# # Create pipeline to prevent data leakage
# pipeline = Pipeline([
#     ('tfidf', TfidfVectorizer(
#         max_features=50_000,
#         min_df=2,
#         max_df=0.95,
#         ngram_range=(1, 1),
#         sublinear_tf=True,
#         strip_accents='unicode'
#     )),
#     ('dt', DecisionTreeClassifier())
# ])

# # Initialize 10-fold stratified cross validation
# cv_strategy = StratifiedKFold(
#     n_splits=10,
#     shuffle=True,
#     random_state=42
# )

# # Hyperparameters to experiment with
# param_grid = {
#     'dt__criterion': ['gini', 'entropy', 'log_loss'],
#     'dt__max_depth': [10, 20, 30, 50],
#     'dt__min_samples_split': [2, 5, 10],
#     'dt__min_samples_leaf': [1, 2, 5, 10],
#     # 'tfidf__max_features': [50_000, 100_000],
#     # 'tfidf__ngram_range': [(1, 1), (1, 2)]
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
# Fitting 10 folds for each of 144 candidates, totalling 1440 fits
# Best Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 50, 'dt__min_samples_leaf': 10, 'dt__min_samples_split': 10}
# Best Mean F1: 0.4162

# Top 5 Configurations:
# F1: 0.4162 | Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 50, 'dt__min_samples_leaf': 10, 'dt__min_samples_split': 10}
# F1: 0.4148 | Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 50, 'dt__min_samples_leaf': 10, 'dt__min_samples_split': 5}
# F1: 0.4142 | Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 50, 'dt__min_samples_leaf': 10, 'dt__min_samples_split': 2}
# F1: 0.4077 | Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 30, 'dt__min_samples_leaf': 10, 'dt__min_samples_split': 10}
# F1: 0.4074 | Parameters: {'dt__criterion': 'gini', 'dt__max_depth': 50, 'dt__min_samples_leaf': 1, 'dt__min_samples_split': 10}

#--------------------------------------------------------------------------------------------
#                                      Decision Tree
#--------------------------------------------------------------------------------------------

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Build the Pipeline
# Create pipeline to prevent data leakage
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=50_000,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 1),
        sublinear_tf=True,
        strip_accents='unicode'
    )),
    ('dt', DecisionTreeClassifier(
        criterion = 'gini', 
        max_depth = 50, 
        min_samples_leaf=10, 
        min_samples_split= 10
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

# Results OUTDATED
# Mean Accuracy:  0.4582 (+/- 0.0173)
# Mean F1 Score:  0.4179
# Mean Precision: 0.4664
# Mean Recall:    0.4036

# Expanded Results
# Classification Report:
#               precision    recall  f1-score   support

#     thriller       0.33      0.36      0.35       102
#      fantasy       0.43      0.47      0.45        88
#      science       0.42      0.37      0.39        65
#      history       0.27      0.25      0.26        60
#       horror       0.31      0.30      0.30        60
#        crime       0.41      0.56      0.47        50
#      romance       0.00      0.00      0.00        11
#   psychology       0.00      0.00      0.00        10
#       sports       0.20      0.20      0.20        10
#       travel       0.00      0.00      0.00        10

#     accuracy                           0.35       466
#    macro avg       0.24      0.25      0.24       466
# weighted avg       0.33      0.35      0.34       466