


# predict_example_test.py
import argparse, json, gzip, torch
from dataloader import create_train_loader, PAD_ID   # 复用词表/标签构建
import dataloader as dl                              # 复用 tokenize/numericalize 等
from transformer.TransformerClassifier import TransformerClassifier

def read_jsonl_any(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    else:
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="model_epoch80.ckpt")
    ap.add_argument("--train", required=True, help="training-data.jsonl")
    ap.add_argument("--test",  required=True, help="example-test-data.jsonl")
    ap.add_argument("--out",   default="my-results.json")
    ap.add_argument("--max_len", type=int, default=256)

    # 与训练保持一致（如与你的 ckpt 不同，请相应修改）
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--N",       type=int, default=4)
    ap.add_argument("--heads",   type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    args = ap.parse_args()

    # 1) 用训练集复原 token2id / label2id
    train_loader, vocab_size, num_classes, meta = create_train_loader(
        jsonl_path=args.train, batch_size=1, max_len=args.max_len, min_freq=1, shuffle=False
    )
    token2id  = meta["token2id"]
    id2label  = meta["id2label"]

    # 2) 构建模型并加载权重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerClassifier(
        vocab_size=len(token2id),
        d_model=args.d_model, N=args.N, heads=args.heads,
        num_classes=len(id2label), pad_idx=PAD_ID, dropout=args.dropout
    ).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # 3) 读取测试集并推理
    items = read_jsonl_any(args.test)
    results = {}
    with torch.no_grad():
        for it in items:
            pid = it.get("id")  # e.g., "paper0001"
            toks = dl.tokens_of_item(it)  # 复用你的 tokenizer
            ids  = dl.numericalize(toks, token2id)
            ids  = dl.pad_or_trunc(ids, args.max_len)
            input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)   # (1, L)
            attention = (input_ids != PAD_ID)                                            # (1, L) bool
            logits = model(input_ids, attention)                                         # (1, C)
            pred_id = int(logits.argmax(-1).item())
            results[pid] = id2label[pred_id]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved predictions to {args.out}")

if __name__ == "__main__":
    main()



