# dataloader.py
# 只返回训练 DataLoader 的极简实现

import json
import re
from collections import Counter
from typing import List, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader
import xml.etree.ElementTree as ET

# ---------- 特殊符号 ----------
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1

# ---------- MathML 轻量分词 ----------
def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag

def _clean_op_text(s: str) -> str:
    return re.sub(r"\s+", "", s) if s else ""

def tokenize_mathml(xml_str: str) -> List[str]:
    toks: List[str] = []
    if not xml_str or "<" not in xml_str:
        return toks
    try:
        root = ET.fromstring(xml_str)
    except Exception:
        # 解析失败：退化为标签名序列
        tags = re.findall(r"</?([a-zA-Z][a-zA-Z0-9]*)\b", xml_str)
        return [t.lower() for t in tags]

    def walk(node: ET.Element):
        tag = _strip_ns(node.tag).lower()
        toks.append(tag)
        text = (node.text or "").strip()
        if tag == "mi":
            toks.append("<ID>")
        elif tag == "mn":
            toks.append("<NUM>")
        elif tag == "mo":
            op = _clean_op_text(text)
            if op:
                toks.append(op)
        for ch in list(node):
            walk(ch)

    walk(root)
    return toks

# ---------- 读数据 / 词表 / 标签 ----------
def read_jsonl(path: str) -> List[Dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def build_vocab(all_token_lists: List[List[str]], min_freq: int = 1) -> Dict[str, int]:
    c = Counter()
    for t in all_token_lists: c.update(t)
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for tok, cnt in sorted(c.items(), key=lambda x: (-x[1], x[0])):
        if cnt >= min_freq and tok not in (PAD_TOKEN, UNK_TOKEN):
            vocab[tok] = len(vocab)
    return vocab

def build_label_map(items: List[Dict]) -> Dict[str, int]:
    labels = sorted({it["classification"] for it in items if "classification" in it})
    return {lab: i for i, lab in enumerate(labels)}

def tokens_of_item(it: Dict) -> List[str]:
    toks: List[str] = []
    for fml in it.get("formulas", []) or []:
        toks.extend(tokenize_mathml(fml))
    return toks

def numericalize(toks: List[str], vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(t, UNK_ID) for t in toks]

def pad_or_trunc(ids: List[int], max_len: int) -> List[int]:
    return (ids[:max_len]) if len(ids) >= max_len else ids + [PAD_ID] * (max_len - len(ids))

# ---------- Dataset ----------
class MathFormulaDataset(Dataset):
    def __init__(self, items: List[Dict], vocab: Dict[str, int],
                 label2id: Optional[Dict[str, int]], max_len: int = 256):
        self.samples = []
        self.max_len = max_len
        self.vocab = vocab
        self.label2id = label2id
        for it in items:
            toks = tokens_of_item(it)
            if not toks:  # 跳过无公式样本
                continue
            ids = pad_or_trunc(numericalize(toks, vocab), max_len)
            label_id = self.label2id[it["classification"]] if (self.label2id and "classification" in it) else None
            self.samples.append((ids, label_id))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        ids, label_id = self.samples[idx]
        input_ids = torch.tensor(ids, dtype=torch.long)
        attention_mask = input_ids != PAD_ID  # BoolTensor
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if label_id is not None:
            out["label"] = torch.tensor(label_id, dtype=torch.long)
        return out

# ---------- 只创建训练 DataLoader ----------
def create_train_loader(
    jsonl_path: str,
    batch_size: int = 32,
    max_len: int = 256,
    min_freq: int = 1,
    shuffle: bool = True,
):
    """返回：train_loader, vocab_size, num_classes, meta(dict: token2id/label2id/id2label,pad_idx)"""
    items = read_jsonl(jsonl_path)

    token_lists = [tokens_of_item(it) for it in items]
    keep = [i for i, t in enumerate(token_lists) if t]
    items = [items[i] for i in keep]
    token_lists = [token_lists[i] for i in keep]

    token2id = build_vocab(token_lists, min_freq=min_freq)
    label2id = build_label_map(items) if any("classification" in it for it in items) else None
    id2label = {v: k for k, v in (label2id or {}).items()}

    train_ds = MathFormulaDataset(items, token2id, label2id, max_len=max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    vocab_size = len(token2id)
    num_classes = len(label2id) if label2id else 0
    meta = {"token2id": token2id, "label2id": label2id, "id2label": id2label, "pad_idx": PAD_ID}
    return train_loader, vocab_size, num_classes, meta

__all__ = [
    "create_train_loader",
    "PAD_TOKEN", "UNK_TOKEN", "PAD_ID", "UNK_ID",
]





