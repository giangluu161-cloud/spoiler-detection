# Spoiler Detection in Movie Reviews

This project investigates binary spoiler detection in movie reviews using two different NLP approaches:

1. TF-IDF with Logistic Regression
2. Fine-tuned BERT Tiny

The goal is to classify each review as either:

- Not spoiler
- Spoiler

## Project Overview

The original dataset was imbalanced, so balanced subsets were created for training, validation, and testing.

The final experiment used:

- Training set: 10,000 reviews
- Validation set: 1,000 reviews
- Test set: 1,000 reviews
- 50% spoiler and 50% non-spoiler examples in each subset

The test set was kept separate and was only used for final evaluation.

## Models

### TF-IDF and Logistic Regression

The baseline model represents each review using TF-IDF unigram and bigram features.

Three values of the Logistic Regression regularization parameter were evaluated:

- C = 0.5
- C = 1.0
- C = 2.0

The best value was selected using validation F1-score.

### Fine-Tuned BERT Tiny

The Transformer model is based on:

`prajjwal1/bert-tiny`

The model was fine-tuned for binary text classification.

Main settings:

- Epochs: 3
- Batch size: 8
- Maximum sequence length: 256 tokens
- Learning rate: 2e-5
- Model selection metric: validation F1-score
- Training device: CPU

## Final Test Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.6950 | 0.6986 | 0.6860 | 0.6922 |
| Fine-Tuned BERT Tiny | 0.6340 | 0.6053 | 0.7700 | 0.6778 |

The TF-IDF baseline achieved better accuracy, precision, and F1-score.

BERT Tiny achieved higher recall for spoiler reviews, meaning that it detected more actual spoilers, but it also produced more false positives.

## Main Findings

The TF-IDF model learned several meaningful spoiler-related features, including words and phrases such as:

- spoiler
- spoilers
- ending
- the end
- twist
- killed
- death
- dies

Non-spoiler reviews were more strongly associated with general movie evaluation vocabulary, such as:

- direction
- soundtrack
- casting
- talent
- film
- to see

The Transformer model detected more spoiler reviews but also classified many non-spoiler reviews as spoilers.

Under the current computational constraints, the TF-IDF baseline produced the stronger overall result.

## Project Structure

```text
spoiler-detection/
│
├── data/
│   ├── processed/
│   └── README.md
│
├── figures/
│
├── models/
│   └── bert_tiny_spoiler_full
│
├── notebooks/
│   └── spoiler_detection.ipynb
│
├── results/
│
├── src/
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

1. Clone or download the repository.

2. Create and activate a Python virtual environment.

3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Open the notebook

```bash
notebooks/spoiler_detection.ipynb
```

Run the notebook cells from top to bottom.

The notebook will:

1. Load and clean the dataset
2. Create balanced data subsets
3. Perform exploratory data analysis
4. Train the TF-IDF baseline
5. Fine-tune BERT Tiny
6. Evaluate both models
7. Perform error analysis
8. Run prediction examples

## Output Files

The project saves generated files in the following folders:

* figures/: plots and confusion matrices
* results/: evaluation tables and error analysis files
* models/: Transformer checkpoints and trained model files
* data/processed/: prepared dataset subsets

## Limitations

This project has several limitations:

* BERT Tiny is a very small Transformer model.
* Training was performed on CPU.
* Reviews longer than 256 tokens were truncated.
* Only a small number of hyperparameter settings were tested.
* The balanced experimental subsets do not reflect the original class distribution.
* The dataset labels may contain some ambiguity.

## Future Work

Possible future improvements include:

* using a larger pretrained Transformer model;
* increasing the maximum input length;
* using sliding-window processing for long reviews;
* testing more learning rates and batch sizes;
* tuning the classification threshold;
* evaluating the model on the original imbalanced distribution;
* using more training data;
* applying model explanation methods.

## Conclusion

The project showed that a simple TF-IDF and Logistic Regression model can perform strongly for spoiler detection.

Although BERT Tiny achieved higher spoiler recall, it produced more false positives and had a lower overall F1-score.

Therefore, the TF-IDF baseline was the stronger model under the current data and computational constraints.