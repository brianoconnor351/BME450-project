# movie_sentiment_classifier.py
# BME450 Final Project - Movie Review Sentiment Classification
# Team: Brian O'Connor, Keith Yung

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
from collections import Counter

# ----------------------------------------
# 1. LOAD AND PREPROCESS DATA
# ----------------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)          # remove HTML tags
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\d+', '', text)            # remove numbers
    text = text.strip()
    return text

def tokenize(text):
    return text.split()

def build_vocab(tokenized_texts, max_vocab=10000):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, _ in counter.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    return vocab

def encode(tokens, vocab, max_len=200):
    encoded = [vocab.get(t, 1) for t in tokens]  # 1 = <UNK>
    # pad or truncate to max_len
    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]
    return encoded

# Load the IMDB dataset CSV from Kaggle
# CSV should have columns: 'review' and 'sentiment' (positive/negative)
print("Loading dataset...")
df = pd.read_csv('IMDB Dataset.csv')
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

print(f"Dataset size: {len(df)}")
print(f"Positive: {df['sentiment'].sum()}, Negative: {len(df) - df['sentiment'].sum()}")

# Clean and tokenize
print("Preprocessing text...")
df['cleaned'] = df['review'].apply(clean_text)
df['tokens'] = df['cleaned'].apply(tokenize)

# Build vocabulary
MAX_VOCAB = 10000
MAX_LEN = 200
vocab = build_vocab(df['tokens'], max_vocab=MAX_VOCAB)
print(f"Vocabulary size: {len(vocab)}")

# Encode all reviews
df['encoded'] = df['tokens'].apply(lambda t: encode(t, vocab, max_len=MAX_LEN))

# Train/test split
X = np.array(df['encoded'].tolist())
y = np.array(df['sentiment'].tolist())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")


# ----------------------------------------
# 2. PYTORCH DATASET
# ----------------------------------------

class IMDBDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

BATCH_SIZE = 64
train_dataset = IMDBDataset(X_train, y_train)
test_dataset  = IMDBDataset(X_test,  y_test)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

device = ('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")


# ----------------------------------------
# 3. MODEL ARCHITECTURES
# ----------------------------------------

# --- Baseline: Embedding + Fully Connected ---
class BaselineModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout):
        super(BaselineModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1     = nn.Linear(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2     = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)       # (batch, seq_len, embed_dim)
        x = x.mean(dim=1)           # average pooling over sequence
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --- LSTM Model ---
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout, num_layers=2):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                                 batch_first=True, dropout=dropout)
        self.dropout   = nn.Dropout(dropout)
        self.fc        = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        out = self.dropout(hidden[-1])   # take last layer hidden state
        out = self.fc(out)
        return out

# --- GRU Model ---
class GRUModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout, num_layers=2):
        super(GRUModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru       = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers,
                                batch_first=True, dropout=dropout)
        self.dropout   = nn.Dropout(dropout)
        self.fc        = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        _, hidden = self.gru(x)
        out = self.dropout(hidden[-1])
        out = self.fc(out)
        return out


# ----------------------------------------
# 4. TRAINING AND EVALUATION FUNCTIONS
# ----------------------------------------

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)
    return total_loss / len(loader), 100 * correct / total

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0, [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    acc = 100 * accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds)
    return total_loss / len(loader), acc, f1


# ----------------------------------------
# 5. HYPERPARAMETER CONFIGURATIONS TO TRY
# ----------------------------------------

# Each entry: (model_name, model_class, embed_dim, hidden_dim, dropout, lr)
configurations = [
    ("Baseline  - Small",  BaselineModel, 64,  128, 0.3, 1e-3),
    ("Baseline  - Large",  BaselineModel, 128, 256, 0.5, 1e-3),
    ("LSTM      - Small",  LSTMModel,     64,  128, 0.3, 1e-3),
    ("LSTM      - Large",  LSTMModel,     128, 256, 0.5, 5e-4),
    ("GRU       - Small",  GRUModel,      64,  128, 0.3, 1e-3),
]

EPOCHS     = 5
NUM_CLASSES = 2
results    = {}

criterion = nn.CrossEntropyLoss()


# ----------------------------------------
# 6. TRAIN ALL CONFIGURATIONS
# ----------------------------------------

for config in configurations:
    name, ModelClass, embed_dim, hidden_dim, dropout, lr = config
    print(f"\n{'='*60}")
    print(f"Training: {name}")
    print(f"  embed_dim={embed_dim}, hidden_dim={hidden_dim}, "
          f"dropout={dropout}, lr={lr}")
    print('='*60)

    model = ModelClass(
        vocab_size=MAX_VOCAB,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=NUM_CLASSES,
        dropout=dropout
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []
    train_accs,   test_accs   = [], []

    for epoch in range(EPOCHS):
        tr_loss, tr_acc          = train_epoch(model, train_loader, optimizer, criterion)
        te_loss, te_acc, te_f1   = evaluate(model, test_loader, criterion)

        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)

        print(f"  Epoch {epoch+1}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.2f}% | "
              f"Test Loss: {te_loss:.4f}, Test Acc: {te_acc:.2f}%, F1: {te_f1:.4f}")

    results[name] = {
        'train_losses': train_losses,
        'test_losses':  test_losses,
        'train_accs':   train_accs,
        'test_accs':    test_accs,
        'final_test_acc': te_acc,
        'final_f1':       te_f1
    }


# ----------------------------------------
# 7. PLOT RESULTS
# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for name, res in results.items():
    axes[0].plot(range(1, EPOCHS+1), res['test_losses'], marker='o', label=name)
    axes[1].plot(range(1, EPOCHS+1), res['test_accs'],   marker='o', label=name)

axes[0].set_title('Test Loss per Epoch')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=8)

axes[1].set_title('Test Accuracy per Epoch')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].legend(fontsize=8)

plt.suptitle('Model Comparison - IMDB Sentiment Classification', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()


# ----------------------------------------
# 8. FINAL SUMMARY TABLE
# ----------------------------------------

print("\n" + "="*60)
print("           FINAL RESULTS SUMMARY")
print("="*60)
print(f"{'Model':<25} {'Test Acc':>10} {'F1 Score':>10}")
print("-"*60)
for name, res in results.items():
    print(f"{name:<25} {res['final_test_acc']:>9.2f}% {res['final_f1']:>10.4f}")
print("="*60)


# ----------------------------------------
# 9. MISCLASSIFIED EXAMPLES
# ----------------------------------------

print("\n--- Sample Misclassified Reviews ---")
best_model_name = max(results, key=lambda k: results[k]['final_test_acc'])
print(f"(Using best model: {best_model_name})")

# rebuild best model for inference
best_config = next(c for c in configurations if c[0] == best_model_name)
name, ModelClass, embed_dim, hidden_dim, dropout, lr = best_config
best_model = ModelClass(MAX_VOCAB, embed_dim, hidden_dim, NUM_CLASSES, dropout).to(device)
best_model.load_state_dict(
    next(m for n,m in [(name, ModelClass(MAX_VOCAB, embed_dim, hidden_dim,
                        NUM_CLASSES, dropout).to(device)) 
                        for name, ModelClass, embed_dim, hidden_dim, dropout, lr 
                        in configurations if name == best_model_name])
    .state_dict()
)

# pull a sample from test set and show misclassified ones
sample_indices = np.random.choice(len(X_test), 500, replace=False)
shown = 0
best_model.eval()
with torch.no_grad():
    for idx in sample_indices:
        if shown >= 3:
            break
        x = torch.tensor(X_test[idx], dtype=torch.long).unsqueeze(0).to(device)
        pred = best_model(x).argmax(dim=1).item()
        actual = y_test[idx]
        if pred != actual:
            review_text = df.iloc[int(np.where(
                (df['encoded'].apply(lambda e: e == list(X_test[idx]))).values
            )[0][0])]['review'][:200] if False else "(see dataset)"
            print(f"\n  Actual: {'Positive' if actual==1 else 'Negative'} | "
                  f"Predicted: {'Positive' if pred==1 else 'Negative'}")
            shown += 1

print("\nDone! Results saved to model_comparison.png")