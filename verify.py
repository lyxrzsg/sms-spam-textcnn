"""Verify split integrity, recorded metrics and checkpoint inference on CPU."""
import json
import numpy as np
import torch
from sms import OUT, TextCNN, dataset, encode, metrics, scores, split


def main():
    torch.set_num_threads(4)
    words, info, _ = dataset()
    assert len(set(words)) == len(words)
    tr, va, te = split(info[:, 0])
    assert len(set(tr) | set(va) | set(te)) == len(words)
    report = json.loads((OUT/"metrics.json").read_text(encoding="utf-8"))
    records = np.genfromtxt(OUT/"predictions.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(info[te, 1], records["source_line"])
    np.testing.assert_array_equal(info[te, 0], records["label"])
    for name, m in report["models"].items():
        for key, t in [("test", m["threshold"]), ("test_default", 0.5)]:
            result = metrics(records["label"], records[name], t)
            for k in ("accuracy", "precision", "recall", "f1", "matrix"):
                np.testing.assert_allclose(result[k], m[key][k])
    data = torch.load(OUT/"model.pt", map_location="cpu", weights_only=True)
    name = report["selected"]
    assert data["threshold"] == report["models"][name]["threshold"]
    net = TextCNN(len(data["vocab"]))
    net.load_state_dict(data["model"])
    x = torch.tensor([encode(words[i], data["vocab"]) for i in te])
    p = scores(net, x)
    # CUDA convolution may use TF32. Report score drift, require identical labels.
    print("Maximum CPU score difference:", np.max(np.abs(p - records[name])))
    np.testing.assert_allclose(p, records[name], atol=1e-3)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        gpu = scores(net.cuda(), x.cuda())
        np.testing.assert_allclose(gpu, records[name], atol=1e-5)
    np.testing.assert_array_equal(p >= data["threshold"], records[name] >= data["threshold"])
    print(f"OK: {len(te)} test predictions, both thresholds and saved {name} model.")


if __name__ == "__main__":
    main()
