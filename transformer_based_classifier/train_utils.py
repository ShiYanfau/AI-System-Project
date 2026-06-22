# train_utils.py
import torch
from torch import nn

def _batch_to_device(batch, device):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)
    return input_ids, attention_mask, labels

@torch.no_grad()
def test(model, data_loader, device=None, criterion=None):
    """
    测试/评估函数：返回 {"loss": 平均loss, "acc": 准确率}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    total_loss, total_correct, total_count = 0.0, 0, 0
    for batch in data_loader:
        input_ids, attention_mask, labels = _batch_to_device(batch, device)
        logits = model(input_ids, attention_mask)              # (B, C)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)

    avg_loss = total_loss / max(total_count, 1)
    acc = total_correct / max(total_count, 1)
    return {"loss": avg_loss, "acc": acc}

# train_utils.py
# train_utils.py
def train_one_epoch(model, data_loader, optimizer, device=None, criterion=None,
                    max_grad_norm=None, log_every=50, epoch_idx=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    total_loss, total_correct, total_count = 0.0, 0, 0
    total_steps = len(data_loader)

    for step, batch in enumerate(data_loader, start=1):
        input_ids, attention_mask, labels = _batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_count += bs

        # ★ 每 log_every 个 batch 打一次；把 epoch 带上
        if log_every and (step % log_every == 0):
            if epoch_idx is not None:
                print(f"epoch={epoch_idx} batch={step}/{total_steps} loss={loss.item():.4f}", flush=True)
            else:
                print(f"batch={step}/{total_steps} loss={loss.item():.4f}", flush=True)

    avg_loss = total_loss / max(total_count, 1)
    acc = total_correct / max(total_count, 1)
    return {"loss": avg_loss, "acc": acc}
