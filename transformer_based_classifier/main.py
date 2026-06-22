

# train.py
import torch
from torch import optim
from dataloader import create_train_loader, PAD_ID
from transformer.TransformerClassifier import TransformerClassifier
from train_utils import train_one_epoch, test

# 1) 数据
train_loader, vocab_size, num_classes, meta = create_train_loader(
    jsonl_path="training-data.jsonl",
    batch_size=32, max_len=256, min_freq=1, shuffle=True
)

print('数据加载完成')
# 2) 模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TransformerClassifier(
    vocab_size=vocab_size, d_model=256, N=4, heads=4,
    num_classes=num_classes, pad_idx=PAD_ID, dropout=0.1
).to(device)

# 3) 优化器
optimizer = optim.AdamW(model.parameters(), lr=3e-4)

# 4) 训练若干轮（如需测试，传入 test_loader 即可）
# 4) 训练若干轮（如需测试，传入 test_loader 即可）
for epoch in range(5):
    train_metrics = train_one_epoch(
        model, train_loader, optimizer, device,
        log_every=1,           # ★ 每个 batch 打一次
        epoch_idx=epoch    # ★ 带上 epoch 编号
    )
    print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f} "
          f"train_acc={train_metrics['acc']:.4f}", flush=True)

    # ★ 每个 epoch 保存一次 checkpoint
    ckpt_path = f"model_epoch{epoch}.ckpt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}", flush=True)


# 如果你有一个单独的测试集 DataLoader，直接：
# test_metrics = test(model, test_loader, device)
# print(f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['acc']:.4f}")
















