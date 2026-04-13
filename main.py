from transformers import BertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

# 加载预训练模型
model = BertForSequenceClassification.from_pretrained("bert-base-uncased")

# 加载数据集
dataset = load_dataset("imdb")


# 设置训练参数
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    evaluation_strategy="epoch",
)


# 创建Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
)


# 开始微调
trainer.train()
