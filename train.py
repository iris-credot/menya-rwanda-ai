import pandas as pd
import numpy as np
import torch
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

print("🚀 Starting Menya Rwanda AI Training...")

# ─── STEP 1: Load data ────────────────────────────────────────────────────────
df = pd.read_csv('data/heritage_data.csv')
print(f"✅ Loaded {len(df)} training examples")
print(f"📊 Categories: {df['label'].unique()}")

# ─── STEP 2: Encode labels ────────────────────────────────────────────────────
label_encoder = LabelEncoder()
df['label_id'] = label_encoder.fit_transform(df['label'])

# Save label mapping so we can decode predictions later
label_mapping = dict(enumerate(label_encoder.classes_))
print(f"🏷️  Label mapping: {label_mapping}")

# Save mapping to file
import json
with open('label_mapping.json', 'w') as f:
    json.dump(label_mapping, f, indent=2)

# ─── STEP 3: Split into train and test ───────────────────────────────────────
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
print(f"📚 Training examples: {len(train_df)}")
print(f"🧪 Test examples: {len(test_df)}")

# ─── STEP 4: Load tokenizer ───────────────────────────────────────────────────
print("\n📥 Loading DistilBERT tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# ─── STEP 5: Tokenize data ───────────────────────────────────────────────────
def tokenize(batch):
    return tokenizer(
        batch['text'],
        padding=True,
        truncation=True,
        max_length=128,
    )

train_dataset = Dataset.from_pandas(train_df[['text', 'label_id']].rename(columns={'label_id': 'labels'}))
test_dataset  = Dataset.from_pandas(test_df[['text', 'label_id']].rename(columns={'label_id': 'labels'}))

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset  = test_dataset.map(tokenize, batched=True)

train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])

print("✅ Data tokenized successfully")

# ─── STEP 6: Load model ───────────────────────────────────────────────────────
print("\n📥 Loading DistilBERT model...")
num_labels = len(label_mapping)
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=num_labels,
)
print(f"✅ Model loaded with {num_labels} output classes")

# ─── STEP 7: Define metrics ───────────────────────────────────────────────────
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds  = pred.predictions.argmax(-1)
    acc    = accuracy_score(labels, preds)
    f1     = f1_score(labels, preds, average='weighted')
    return { 'accuracy': acc, 'f1': f1 }

# ─── STEP 8: Training arguments ──────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir='./model_output',
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=10,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
     eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='accuracy',
)

# ─── STEP 9: Train ───────────────────────────────────────────────────────────
print("\n🏋️  Starting training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()
print("\n✅ Training complete!")

# ─── STEP 10: Save the model ──────────────────────────────────────────────────
model.save_pretrained('./trained_model')
tokenizer.save_pretrained('./trained_model')
print("💾 Model saved to ./trained_model")

# ─── STEP 11: Final evaluation ───────────────────────────────────────────────
results = trainer.evaluate()
print(f"\n📊 Final Results:")
print(f"   Accuracy: {results['eval_accuracy']:.2%}")
print(f"   F1 Score: {results['eval_f1']:.2%}")
print("\n🎉 Your Menya Rwanda AI model is ready!")
model.save_pretrained("trained_model")
tokenizer.save_pretrained("trained_model")