
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# 1. Load dataset
df = pd.read_csv("data/personality_dataset.csv")

label2id = {
    "Scientist": 0,
    "Artist": 1,
    "Adventurer": 2,
    "Dreamer": 3
}
id2label = {value: key for key, value in label2id.items()}

df["label_id"] = df["label"].map(label2id)

# 2. Split dataset
train_df, eval_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label_id"]
)

# 3. Load tokenizer
model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

train_encodings = tokenizer(
    train_df["text"].tolist(),
    truncation=True,
    padding=True,
    max_length=128
)

eval_encodings = tokenizer(
    eval_df["text"].tolist(),
    truncation=True,
    padding=True,
    max_length=128
)

# 4. Create PyTorch Dataset
class PersonalityDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.tolist()

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = PersonalityDataset(
    train_encodings,
    train_df["label_id"].values
)

eval_dataset = PersonalityDataset(
    eval_encodings,
    eval_df["label_id"].values
)

# 5. Load classification model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4,
    id2label=id2label,
    label2id=label2id
)

# 6. Define evaluation metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

# 7. Configure training
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    use_cpu=True,
    report_to="none"
)

# 8. Train model
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics
)

trainer.train()

# 9. Save model and tokenizer
model_path = "./personality_model"
trainer.save_model(model_path)
tokenizer.save_pretrained(model_path)

print(f"Model saved successfully to {model_path}")
