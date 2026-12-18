"""English SMS classification: shared preprocessing, training and inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import re
from urllib.request import urlopen
import zipfile

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, average_precision_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DIGEST = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
SEED, LENGTH, BATCH, EPOCHS = 42, 64, 64, 18
OUT = Path("results")


def tokenize(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]", text.lower())
    return ["NUM" if t.isdigit() else t for t in tokens]


def dataset():
    path = Path("data/sms.zip")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != DIGEST:
            raise ValueError("Unexpected UCI archive. Check the dataset version.")
        path.write_bytes(blob)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Invalid data/sms.zip")
    with zipfile.ZipFile(path) as archive:
        rows = archive.read("SMSSpamCollection").decode("utf-8").splitlines()
    unique, counts = {}, Counter()
    for line_no, row in enumerate(rows, 1):
        label, text = row.split("\t", 1)
        counts[label] += 1
        key = tuple(tokenize(text))
        y = {"ham": 0, "spam": 1}[label]
        if not key or (key in unique and unique[key][0] != y):
            raise ValueError(f"Invalid or conflicting sample at line {line_no}")
        unique.setdefault(key, (y, line_no))
    return list(unique), np.array(list(unique.values())), counts


def split(y):
    # Stratify twice to approximate an 80/10/10 split.
    train, rest = train_test_split(np.arange(len(y)), test_size=0.2,
                                   random_state=SEED, stratify=y)
    dev, test = train_test_split(rest, test_size=0.5, random_state=SEED,
                                 stratify=y[rest])
    return train, dev, test


def encode(words, vocab):
    ids = [vocab.get(w, 1) for w in words[:LENGTH]]
    return ids + [0] * (LENGTH - len(ids))


class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 64, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(64, 64, k) for k in (2, 3, 4))
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(192, 1))

    def forward(self, x):
        h = self.embedding(x).transpose(1, 2)
        features = [layer(h).relu().amax(dim=2) for layer in self.convs]
        return self.head(torch.cat(features, dim=1)).squeeze(1)


def metrics(y, score, threshold=0.5):
    pred = score >= threshold
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(accuracy=float((y == pred).mean()), precision=float(p),
                recall=float(r), f1=float(f), ap=float(average_precision_score(y, score)),
                matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def tune(y, score):
    # Prefer the threshold closest to 0.5 when validation F1 ties.
    curve = []
    for j in range(5, 96):
        t = j / 100
        pred = score >= t
        f = 2 * int(y[pred].sum()) / int(y.sum() + pred.sum())
        curve.append([t, f])
    return max(curve, key=lambda pair: (pair[1], -abs(pair[0] - 0.5)))[0], curve


@torch.no_grad()
def scores(model, x):
    model.eval()
    return torch.cat([model(batch).sigmoid() for batch in x.split(256)]).cpu().numpy()


def fit_cnn(size, x, y, tr, va, weight):
    # Same initialization, minibatch order and dropout seed in both runs.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = TextCNN(size).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=x.device))
    target = torch.tensor(y, device=x.device, dtype=torch.float32)
    history, best = [], -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), device=x.device)
        for idx in torch.as_tensor(np.random.permutation(tr), device=x.device).split(BATCH):
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), target[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            dev_loss = loss_fn(model(x[va]), target[va]).item()
        val = metrics(y[va], scores(model, x[va]))
        history.append(dict(epoch=epoch, loss=total.item()/len(tr),
                            val_loss=dev_loss, val_f1=val["f1"]))
        if val["f1"] > best:
            best, chosen = val["f1"], epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, dict(weight=weight, history=history, epoch=chosen,
                       params=sum(p.numel() for p in model.parameters()))


def train():
    OUT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    words, info, raw = dataset()
    y, lines = info.T
    tr, va, te = split(y)
    freq = Counter(w for i in tr for w in words[i])
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, n in freq.most_common():
        if n >= 2:
            vocab[word] = len(vocab)
    x = torch.tensor([encode(s, vocab) for s in words], device=device)
    report = dict(raw=raw, vocab=len(vocab), seed=SEED, data={}, models={},
                  python=platform.python_version(), torch=str(torch.__version__),
                  numpy=np.__version__, sklearn=sklearn.__version__,
                  platform=platform.platform(),
                  device=torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    for name, ids in zip(("train", "dev", "test"), (tr, va, te)):
        report["data"][name] = dict(counts=np.bincount(y[ids]).tolist(),
                                    truncated=sum(len(words[i]) > LENGTH for i in ids))
    print(report, flush=True)
    # Baseline uses the same tokens, including punctuation, and the same length limit.
    docs = [" ".join(s[:LENGTH]) for s in words]
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None,
                                 lowercase=False, ngram_range=(1, 2), min_df=2)
    vectorizer.fit([docs[i] for i in tr])
    z = vectorizer.transform(docs)
    lr = LogisticRegression(C=4, class_weight="balanced", max_iter=1000)
    lr.fit(z[tr], y[tr])
    models = {"lr": lr}
    report["models"]["lr"] = {"features": z.shape[1]}
    for name, weight in [("cnn", 1.0), ("weighted", float((y[tr] == 0).sum()/y[tr].sum()))]:
        models[name], report["models"][name] = fit_cnn(len(vocab), x, y, tr, va, weight)

    def predict(name, ids):
        if name == "lr":
            return lr.predict_proba(z[ids])[:, 1]
        return scores(models[name], x[ids])

    for name, m in report["models"].items():
        val = predict(name, va)
        t, m["curve"] = tune(y[va], val)
        m.update(threshold=t, dev=metrics(y[va], val, t), dev_default=metrics(y[va], val))
    chosen = max(("cnn", "weighted"), key=lambda n: report["models"][n]["dev"]["f1"])
    report["selected"] = chosen
    torch.save(dict(vocab=vocab, model=models[chosen].state_dict(),
                    threshold=report["models"][chosen]["threshold"]), OUT / "model.pt")
    # Evaluate on the held-out test split only after all choices are fixed.
    columns = [lines[te], y[te]]
    for name, m in report["models"].items():
        test = predict(name, te)
        columns.append(test)
        m.update(test=metrics(y[te], test, m["threshold"]), test_default=metrics(y[te], test))
        print(name, m.get("epoch"), m["threshold"], m["dev"]["f1"], m["test"])
    np.savetxt(OUT/"predictions.csv", np.column_stack(columns), delimiter=",",
               header="source_line,label,lr,cnn,weighted", comments="", fmt=["%d", "%d"]+["%.12g"]*3)
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Selected CNN:", chosen)


def infer(text):
    data = torch.load(OUT/"model.pt", map_location="cpu", weights_only=True)
    model = TextCNN(len(data["vocab"]))
    model.load_state_dict(data["model"])
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Provide an English SMS.")
    score = scores(model, torch.tensor([encode(tokens, data["vocab"])]))[0]
    print("spam" if score >= data["threshold"] else "ham",
          f"score={score:.5f} threshold={data['threshold']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", help="Classify an English SMS after training")
    args = parser.parse_args()
    if args.predict is None:
        train()
    else:
        infer(args.predict)
