# Riley Tate and Harrison Niswander
# CS 59300 - Natural Language Processing
# 10-28-26
# NLP Research Project - Transformer Model

import os
import pandas
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_score, recall_score
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)

def fine_tune_model():

    # Load dataset
    file_path = "data.csv"
    df = pandas.read_csv(file_path)

    # Keep summary and genre columns
    df = df[['summary', 'genre']]

    # Remove missing values
    df = df.dropna(subset=['summary', 'genre'])

    # Normalize genre names
    df['genre'] = df['genre'].str.strip().str.lower()

    # Define categories
    categories = [
        'fantasy', 'science', 'crime', 'history', 'horror',
        'thriller', 'psychology', 'romance', 'sports', 'travel'
    ]

    # Remove categories outside our classification list
    df = df[df['genre'].isin(categories)].copy()

    # # Reduce dataset to at most 100 examples per genre (TESTING)
    # sampled_groups = [
    #     genre_df.sample(
    #         n=min(len(genre_df), 100),
    #         random_state=42
    #     )
    #     for _, genre_df in df.groupby('genre', sort=False)
    # ]
    # df = pandas.concat(sampled_groups, ignore_index=True)
    
    # Convert genres to numerical labels
    label2id = {label: i for i, label in enumerate(categories)}
    id2label = {i: label for i, label in enumerate(categories)}
    df['labels'] = df['genre'].map(label2id)

    # Display dataset distribution
    print("\nGenre distribution:")
    print(df['genre'].value_counts())

    # Split dataset into training and temporary datasets
    train_df, temp_df = train_test_split(
        df[['summary', 'labels']],
        test_size=0.2,
        random_state=42,
        stratify=df['labels']
    )

    # Split temporary dataset into validation and testing
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42,
        stratify=temp_df['labels']
    )

    # Display genre distribution for each dataset
    print("\nTraining Genre Distribution:")
    print(train_df['labels'].value_counts(normalize=True).sort_index() * 100)

    print("\nValidation Genre Distribution:")
    print(val_df['labels'].value_counts(normalize=True).sort_index() * 100)

    print("\nTesting Genre Distribution:")
    print(test_df['labels'].value_counts(normalize=True).sort_index() * 100)

    # Convert to Hugging Face datasets
    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df, preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

    datasetDictionary = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert/distilbert-base-uncased"
    )

    # Tokenization
    def tokenize_data(examples):
        return tokenizer(
            examples['summary'],
            truncation=True,
            max_length=512
        )

    tokenized_datasets = datasetDictionary.map(
        tokenize_data,
        batched=True,
        remove_columns=['summary']
    )

    # Padding
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    # Create model
    model = AutoModelForSequenceClassification.from_pretrained(
        'distilbert/distilbert-base-uncased',
        num_labels=10,
        id2label=id2label,
        label2id=label2id
    )

    # Calculate evaluation metrics
    def compute_metrics(eval_pred):

        predictions, labels = eval_pred

        predictions = np.argmax(predictions, axis=1)

        accuracy = accuracy_score(labels, predictions)

        f1 = f1_score(
            labels,
            predictions,
            average='macro'
        )
        precision = precision_score(
            labels,
            predictions,
            average='macro',
            zero_division=0
        )

        recall = recall_score(
            labels,
            predictions,
            average='macro',
            zero_division=0
        )

        f1 = f1_score(
            labels,
            predictions,
            average='macro',
            zero_division=0
        )

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    # Training parameters
    training_args = TrainingArguments(

        output_dir="./distilbert-10-categories",

        learning_rate=2e-5,

        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,

        num_train_epochs=4,

        weight_decay=0.01,

        lr_scheduler_type="linear",

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="accuracy",
        greater_is_better=True,

        save_total_limit=2,

        logging_steps=25,

        fp16=torch.cuda.is_available(),

        report_to="none",

        seed=42
    )

    # Create Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2
            )
        ]
    )

    print("\nStarting model training...")

    # Train model
    trainer.train()

    print("\nTraining completed!")

    # Evaluate on validation dataset
    print("\nValidation Results:")
    print(trainer.evaluate())

    # Evaluate on test dataset
    print("\nTesting Results:")

    test_results = trainer.evaluate(
        tokenized_datasets['test']
    )

    print(test_results)

    # Generate test predictions
    predictions = trainer.predict(
        tokenized_datasets['test']
    )

    predicted_labels = np.argmax(
        predictions.predictions,
        axis=1
    )

    actual_labels = predictions.label_ids

    # Display classification report
    print("\nClassification Report:")

    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(10)),
        target_names=categories,
        zero_division=0
    ))

    # Save model and tokenizer
    trainer.save_model("./fine_tuned_distilbert_model")

    tokenizer.save_pretrained(
        "./fine_tuned_distilbert_tokenizer"
    )

    print("\nModel saved successfully!")


fine_tune_model()

# ------------------------------------------------------------

# 1000 Examples ->
# Classification Report:
#               precision    recall  f1-score   support

#      fantasy       0.54      0.70      0.61        10
#      science       0.54      0.70      0.61        10
#        crime       0.50      0.90      0.64        10
#      history       0.86      0.60      0.71        10
#       horror       0.67      0.20      0.31        10
#     thriller       0.00      0.00      0.00        10
#   psychology       0.83      1.00      0.91        10
#      romance       0.62      1.00      0.77        10
#       sports       1.00      0.90      0.95        10
#       travel       0.89      0.80      0.84        10

#     accuracy                           0.68       100
#    macro avg       0.64      0.68      0.63       100
# weighted avg       0.64      0.68      0.63       100

# ------------------------------------------------------------

# Entire Dataset:
# Classification Report:
#               precision    recall  f1-score   support

#      fantasy       0.79      0.77      0.78        88
#      science       0.83      0.66      0.74        65
#        crime       0.79      0.66      0.72        50
#      history       0.73      0.97      0.83        60
#       horror       0.73      0.67      0.70        60
#     thriller       0.68      0.83      0.75       102
#   psychology       1.00      0.90      0.95        10
#      romance       0.67      0.18      0.29        11
#       sports       1.00      0.90      0.95        10
#       travel       1.00      0.60      0.75        10

#     accuracy                           0.76       466
#    macro avg       0.82      0.71      0.74       466
# weighted avg       0.77      0.76      0.75       466

# ------------------------------------------------------------


#--------------------------------------------------------------------------------------------
#                                        Old Code
#--------------------------------------------------------------------------------------------
# import pandas
# from sklearn.model_selection import train_test_split
# from datasets import Dataset, DatasetDict
# import numpy as np
# import evaluate
# from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding

# def fine_tune_model():

#     # Set the path to the file you'd like to load
#     file_path = "data.csv"

#     # Load CSV file
#     df = pandas.read_csv(file_path)

#     # drop all columns except for summary and genre
#     df = df[['summary', 'genre']]

#     # drop rows in dataset where value is null in summary or genre column
#     df = df.dropna(subset=['summary', 'genre'])

#     # Reduce the number of examples
#     reducedDataset = df.sample(n=1000, random_state=42).reset_index(drop=True)

#     X = df['summary']
#     y = df['genre']

#     # Split data into training and test sets
#     X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#     # Split into training and validation sets
#     X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

#     # Re-combine training and validation datasets
#     train_dataframe = pandas.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
#     val_dataframe = pandas.concat([X_val.reset_index(drop=True), y_val.reset_index(drop=True)], axis=1)

#     # Convert to huggingface datasets
#     train_dataset = Dataset.from_pandas(train_dataframe, preserve_index=False)
#     val_dataset = Dataset.from_pandas(val_dataframe, preserve_index=False)

#     datasetDictionary = DatasetDict({
#         "train": train_dataset,
#         "validation": val_dataset,
#     })

#     tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

#     # List the Categories
#     categories = ['fantasy', 'science', 'crime', 'history', 'horror', 'thriller', 'psychology', 'romance', 'sports', 'travel']
#     id2label = {i: label for i, label in enumerate(categories)}
#     label2id = {label: i for i, label in enumerate(categories)}

#     # Used the tokenization step found at:  
#     # https://medium.com/thenextlayer/building-a-text-classification-model-using-distilbert-703c1409696c 
#     def tokenize_data(examples):
#         return tokenizer(examples['summary'], truncation=True)

#     # Tokinize the dataset
#     tokenized_datasets = datasetDictionary.map(tokenize_data, batched=True)

#     # Pad the values
#     data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

#     # Create the model
#     model = AutoModelForSequenceClassification.from_pretrained(
#             'distilbert/distilbert-base-uncased', 
#             num_labels=10, 
#             id2label=id2label, 
#             label2id=label2id
#         )

#     # Create training parameters
#     training_args = TrainingArguments(
#             output_dir="./distilbert-10-categories",
#             learning_rate=2e-5,
#             per_device_train_batch_size=16,
#             per_device_eval_batch_size=16,
#             num_train_epochs=2,
#             weight_decay=0.01,
#             eval_strategy="epoch",
#             save_strategy="epoch",
#             load_best_model_at_end=True,
#             logging_steps=10,
#         )

#     accuracy = evaluate.load("accuracy")

#     def compute_metrics(eval_pred):
#         predictions, labels = eval_pred
#         predictions = np.argmax(predictions, axis=1)
#         return accuracy.compute(predictions=predictions, references=labels)

#     # Create the trainer for the model
#     trainer = Trainer(
#             model=model,
#             args=training_args,
#             train_dataset=tokenized_datasets["train"],
#             eval_dataset=tokenized_datasets["validation"],
#             processing_class=tokenizer,
#             data_collator=data_collator
#     )

#     print('we are about to train the model')
#     # Fine-tune the model!!
#     trainer.train()

#     print('we finished training the model')

#     # Save the best models and tokenizers
#     trainer.save_model("./fine_tuned_distilbert_model")
#     tokenizer.save_pretrained("./fine_tuned_distilbert_tokenizer")
#     print("Model saved successfully!")


# fine_tune_model()