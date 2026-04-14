import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# 1. Load Your Custom Dataset
print("Loading custom dataset...")
df = pd.read_csv("final_dataset.csv")

# Convert the Pandas spreadsheet into a Hugging Face Dataset format
hf_dataset = Dataset.from_pandas(df)

# Split the data: 80% for training the model, 20% for testing its accuracy
dataset = hf_dataset.train_test_split(test_size=0.2, seed=42)

# 2. Load the Tokenizer
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. Tokenize the Data
def tokenize_function(examples):
    # This chops your headlines into numbers and makes them all the same length
    return tokenizer(examples["text"], padding="max_length", truncation=True)

print("Tokenizing data (this takes a moment)...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 4. Load the AI Brain
# We specify num_labels=2 because our data has exactly two options: 0 (News) or 1 (Clickbait)
print("Loading DistilBERT model...")
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 5. Set the Training Rules
training_args = TrainingArguments(
    output_dir="./my_clickbait_model",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3, # It will read your dataset 3 times to learn the patterns
    fp16=True,
)

# 6. Build the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)

# 7. Start the Machine Learning!
print("Starting training! Keep an eye on the progress bar...")
trainer.train()

# 8. Save Your Custom Model
trainer.save_model("./my_clickbait_model")
tokenizer.save_pretrained("./my_clickbait_model") # Save the tokenizer so it remembers the vocabulary
print("Boom! Training complete. Your custom AI is saved in the './my_clickbait_model' folder.")