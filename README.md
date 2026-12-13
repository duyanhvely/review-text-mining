# Review Text Mining

Hands-on practice with text mining on customer reviews: cleaning text, TF-IDF with a logistic regression classifier, and comparison with a lexicon-based sentiment tool (VADER), followed by an error analysis.

## Data
Amazon Fine Food Reviews (Stanford SNAP), from Kaggle: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
The file `Reviews.csv` is not included in this repo. Download it and place it in the `data/` folder. A random sample of 20,000 reviews was used; 3-star reviews were dropped; 4-5 stars = positive, 1-2 stars = negative (about 84% positive).

## What was done
1. Explored the data (class balance, review length, HTML tags, punctuation).
2. Cleaned the text (lowercase, removed HTML and links, handled apostrophes).
3. Trained TF-IDF + logistic regression (with and without class weighting).
4. Ran VADER on the raw text of the test set.
5. Read the reviews that both models got wrong and grouped the error types by hand (50 reviews).

## Main results (negative class, test set of 577 negative reviews)
| Model | Recall | Precision | F1 |
|---|---|---|---|
| TF-IDF + LR | 0.36 | 0.89 | 0.51 |
| TF-IDF + LR (balanced) | 0.78 | 0.63 | 0.70 |
| VADER | 0.44 | 0.62 | 0.52 |

Overall accuracy was similar (0.87-0.89) and only slightly above predicting everything positive (0.844), so accuracy hides the weakness on negative reviews.
153 reviews were misclassified by both models (103 negative, 50 positive).
Main error types: [list the top 3 groups and counts from the Sheet].

## Limitations
- Only food reviews, from one product category.
- Single train/test split; differences of a few points may be noise.
- VADER was not trained on this data, so the comparison is not fully fair; its result depends on the threshold of 0.
- A transformer sentiment model was planned but not run (library installation problem on Python 3.14).

## How to run
pip install -r requirements.txt
jupyter notebook
Open `notebooks/01_nlp_basics.ipynb`.
