"""
Fine-Tuning Script — HR Domain Text Classifier
Uses: HuggingFace Transformers, PyTorch, Scikit-learn
Covers: Model Fine-Tuning & Optimization, Deep Learning, HuggingFace, PyTorch
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

# ── Sample HR Training Data ───────────────────────────────
# Label 0 = Not Qualified, 1 = Qualified, 2 = Highly Qualified
TRAINING_DATA = [
    ("5 years Python, machine learning, NLP, LangChain, deployed models on AWS", 2),
    ("Fresher, basic Python, data analysis, Excel", 0),
    ("3 years ML, TensorFlow, PyTorch, Docker, CI/CD, REST APIs", 1),
    ("10 years Java, Spring Boot, no ML experience", 0),
    ("2 years NLP, HuggingFace, fine-tuning BERT, FastAPI", 1),
    ("PhD in ML, published papers, deep learning expert", 2),
    ("Data entry, MS Office, communication skills", 0),
    ("LLMs, GPT, LangChain, AutoGen, Kubernetes, 4 years exp", 2),
]

LABEL_NAMES = {0: "Not Qualified", 1: "Qualified", 2: "Highly Qualified"}


# ── Dataset Class ─────────────────────────────────────────
class HRDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ── Fine-Tuning Pipeline ──────────────────────────────────
def fine_tune_model(epochs=3, batch_size=4, lr=2e-5):
    """
    Fine-tune BERT for HR resume classification.
    Covers: Model Fine-Tuning, HuggingFace, PyTorch, Deep Learning
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load tokenizer and model
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=3
    )
    model.to(device)

    # Prepare data
    texts = [d[0] for d in TRAINING_DATA]
    labels = [d[1] for d in TRAINING_DATA]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    train_dataset = HRDataset(train_texts, train_labels, tokenizer)
    val_dataset = HRDataset(val_texts, val_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps
    )

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels_batch
            )

            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        # Validation
        model.eval()
        preds, true_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device)
                )
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=1).cpu().numpy()
                preds.extend(predictions)
                true_labels.extend(batch["label"].numpy())

        print(classification_report(
            true_labels, preds,
            target_names=list(LABEL_NAMES.values()),
            zero_division=0
        ))

    # Save model
    model.save_pretrained("models/hr_classifier")
    tokenizer.save_pretrained("models/hr_classifier")
    print("Model saved to models/hr_classifier/")
    return model, tokenizer


def predict(text: str, model_path: str = "models/hr_classifier") -> dict:
    """Load saved model and predict qualification level"""
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred = torch.argmax(probs).item()

    return {
        "prediction": LABEL_NAMES[pred],
        "confidence": round(probs[pred].item() * 100, 1),
        "all_scores": {LABEL_NAMES[i]: round(p.item() * 100, 1) for i, p in enumerate(probs)}
    }


if __name__ == "__main__":
    print("Starting fine-tuning...")
    fine_tune_model(epochs=3)
