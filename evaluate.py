"""Reproduce the report using only the ten local pairs and the supplied model."""
from test import Test
import numpy as np


def evaluate():
    lab = Test()
    model = lab.model
    with np.load(lab.root / "demo_data/reference.npz") as ref:
        for kind, vectors in (("image", lab.images), ("text", lab.texts)):
            print(kind, "max abs error", abs(vectors - ref[kind + "_embeddings"]).max())
    tokens = model.preprocess_text([r["text"] for r in lab.gallery[:2]])
    changed = tokens.copy()
    for row in changed:
        row[row.tolist().index(49407)+1:] = 49407
    delta = abs(model.text_encoder(tokens) - model.text_encoder(changed)).max()
    print("post-EOT perturbation", delta)
    assert delta < 1e-5
    for field in ("text", "caption", "headline"):
        texts = lab.texts if field == "text" else model.encode_text([r[field] for r in lab.gallery])
        scores = model.similarity(lab.images, texts)
        print(field, "loss", model.contrastive_loss(lab.images, texts))
        if field == "text":
            print("cyclic shift loss", model.contrastive_loss(lab.images, np.concatenate([texts[1:], texts[:1]])))
            np.savetxt("scores.csv", scores, delimiter=",", fmt="%.7f")
        for name, matrix in (("I2T", scores), ("T2I", scores.T)):
            ranks, margins = [], []
            for i, row in enumerate(matrix):
                order = model.rank(row).tolist()
                ranks.append(order.index(i) + 1)
                margins.append(float(row[i]) - max(float(row[j]) for j in order if j != i))
                if ranks[-1] > 1:
                    print(name, i+1, "best", order[0]+1, row[order[0]], "target", row[i])
            print(name, "R1/R3", ranks.count(1), sum(r <= 3 for r in ranks),
                  "mean margin", sum(margins)/len(ranks), "min", min(margins), margins.index(min(margins))+1)


if __name__ == "__main__":
    evaluate()
