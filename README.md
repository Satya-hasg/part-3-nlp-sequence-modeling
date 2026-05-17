# Part 3 — NLP and Sequence Modeling: Customer Support Sentiment Classification

## Overview
An end-to-end NLP pipeline that classifies customer support messages into three sentiment categories (`positive`, `neutral`, `negative`). The project compares traditional ML approaches (Bag of Words + Naive Bayes, TF-IDF + Logistic Regression) with a deep learning Bidirectional LSTM model.

---

## Dataset Summary

| Property | Value |
|---|---|
| File | `customer_support_text_classification.csv` |
| Total records | 1,500 |
| Classes | 3 (positive, neutral, negative) |
| Class balance | ~33% each (balanced) |
| Avg word count | 12.7 words |
| Channels | chat, phone, email, social, app |

---

## Task 1: Dataset Understanding

The dataset contains customer support messages across 5 channels. The target column `sentiment_label` has three classes — positive (479), neutral (524), and negative (497) — making it a well-balanced multi-class classification problem. Average message length is 12.7 words, with a range of 7–26 words.

---

## Task 2: Text Preprocessing

All preprocessing is implemented in `notebook.ipynb`:

| Step | Details |
|---|---|
| Lowercasing | All text converted to lowercase |
| URL removal | HTTP/HTTPS links stripped |
| Number removal | Digits removed (ticket numbers etc.) |
| Punctuation removal | Special characters stripped |
| Stopword removal | Common words removed (custom list) |
| Short word filter | Words under 3 characters dropped |
| Train/Test split | 80% train · 20% test (stratified) |

---

## Task 3: Text Vectorization

Three vectorization strategies were used:

**Bag of Words (BoW):** Counts word occurrences across a vocabulary. Simple and fast but ignores word order and semantics. Used with Naive Bayes.

**TF-IDF (Term Frequency–Inverse Document Frequency):** Weights words by how important they are to a document relative to the whole corpus. Rare but informative words get higher scores. Used with Logistic Regression, with bigrams (`ngram_range=(1,2)`).

**Word Embeddings (Keras Tokenizer + Embedding Layer):** Maps each word to a dense learned vector (64 dimensions) that captures semantic relationships. Words with similar meanings end up close in vector space. Used with the BiLSTM model.

**Why must text be converted to vectors?** Machine learning models operate on numbers, not strings. Text must be represented as numerical vectors so that mathematical operations (dot products, matrix multiplications, gradient descent) can be applied. Without vectorization, no model can process raw text.

---

## Task 4: Baseline Model

Two baseline models were built and evaluated:

### Naive Bayes with Bag of Words
- Fast, probabilistic classifier
- Works well with count-based features
- **Test Accuracy: 100%**

### Logistic Regression with TF-IDF
- Linear model with regularisation
- Bigram features (`ngram_range=(1,2)`)
- **Test Accuracy: 100%**

Both models achieved perfect accuracy, reflecting the clean and well-separated nature of the synthetic dataset.

---

## Task 5: Sequence Model — Bidirectional LSTM

### Architecture

```
Input: tokenized & padded sequences (max_len=30)
         ↓
Embedding(vocab=10000, dim=64, input_len=30)
         ↓
Bidirectional LSTM(64 units, return_sequences=True)
         ↓
Dropout(0.3)
         ↓
Bidirectional LSTM(32 units)
         ↓
Dropout(0.3)
         ↓
Dense(64, activation='relu')
         ↓
Dense(3, activation='softmax')   ← Output: [P(neg), P(neu), P(pos)]
```

**Input sequence:** Each message is tokenised into integer IDs and padded/truncated to 30 tokens.

**Embedding layer:** Converts each token ID to a 64-dimensional learnable vector. Captures semantic meaning — similar words cluster together.

**Bidirectional LSTM:** Processes the sequence both forward and backward, capturing context from both directions. The LSTM cell uses gates (input, forget, output) to selectively remember or forget information across time steps.

**Output layer:** Softmax over 3 classes gives a probability distribution.

**Loss function:** Sparse Categorical Crossentropy — standard for integer-encoded multi-class labels.

**Evaluation metric:** Accuracy, Precision, Recall, F1-score.

**Test Accuracy: 100%**

---

## Task 6: Attention and Transformer Reflection

### Why do RNNs struggle with long-term dependencies?
RNNs process sequences step by step, passing a hidden state forward. With long sequences, early information gets diluted or overwritten as it travels through many time steps. By the time the model reaches position 100, information from position 1 has been compressed through 99 transformations, making it nearly impossible to retain.

### How do LSTMs help with memory?
LSTMs introduce three learnable gates — the **forget gate** (decides what to discard from memory), the **input gate** (decides what new information to store), and the **output gate** (decides what to expose as output). This gating mechanism allows the network to selectively preserve relevant long-range information and ignore noise, addressing the vanishing gradient problem that cripples simple RNNs.

### What does attention solve in sequence-to-sequence tasks?
In tasks like translation, the decoder needs to focus on different parts of the input at each output step. Attention lets the model assign a learned weight to every input position at every decoding step, so it can "look back" at any part of the source sequence directly — no matter how long it is. This removes the bottleneck of compressing the entire input into a single fixed vector.

### Why are transformers important in modern NLP and Generative AI?
Transformers replaced RNNs as the dominant architecture because: (1) **Parallelisation** — unlike RNNs which process tokens sequentially, transformers process all tokens simultaneously using self-attention, making training dramatically faster on GPUs; (2) **Long-range dependencies** — self-attention can directly connect any two positions in a sequence with a single operation, regardless of distance; (3) **Scalability** — transformers scale to billions of parameters and web-scale data, enabling models like GPT, BERT, and LLaMA that underpin modern Generative AI. Large Language Models (LLMs) are essentially very deep transformer stacks trained on massive corpora, capable of generating fluent text, answering questions, coding, and more.

---

## Model Comparison

| Model | Vectorization | Test Accuracy |
|---|---|---|
| Naive Bayes | Bag of Words | 100% |
| Logistic Regression | TF-IDF (bigrams) | 100% |
| Bidirectional LSTM | Word Embeddings | 100% |

---

## Repository Structure

```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── customer_support_text_classification.csv
└── results/
    ├── dataset_exploration.png
    ├── model_evaluation.png       ← confusion matrices
    ├── lstm_training_curves.png
    ├── model_comparison.png
    ├── model_summary.csv
    └── sample_predictions.txt
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
