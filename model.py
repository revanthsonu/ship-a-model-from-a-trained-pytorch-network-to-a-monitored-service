"""
Ship a Model: From a Trained PyTorch Network to a Monitored Service

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - set_seed
# ---- provided: the delivery data (do not edit)
import numpy as np

FEATURES = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]


def load_deliveries(n=2400, seed=11, winter=0.0):
    """Past deliveries: six numbers per order, and 1 if it arrived late, 0 if on time.

    winter between 0 and 1 makes traffic heavier and rain more common, and rain matters more,
    the way it does in a winter month.
    """
    rs = np.random.RandomState(seed)
    distance = rs.gamma(2.0, 2.5, size=n)
    items = rs.randint(1, 12, size=n).astype(float)
    hour = rs.randint(8, 23, size=n).astype(float)
    rating = np.clip(rs.normal(4.6, 0.3, size=n), 1.0, 5.0)
    traffic = np.clip(rs.normal(0.4 + 0.3 * winter, 0.2, size=n), 0.0, 2.0)
    rain = (rs.rand(n) < 0.15 + 0.35 * winter).astype(float)
    rush = ((hour >= 17) & (hour <= 19)).astype(float)
    z = (-3.4 + 0.28 * distance + 0.06 * items + 1.4 * rush + 2.0 * traffic
         + (0.6 + 2.4 * winter) * rain - 1.2 * (rating - 4.6))
    late = (rs.rand(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.int64)
    X = np.column_stack([distance, items, hour, rating, traffic, rain]).astype(np.float32)
    return X, late
# ---- end provided


import random
import torch


def set_seed(seed):
    """Seed Python's random, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Step 2 - make_loader
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X, y, batch_size=64, seed=0, shuffle=True):
    """DataLoader over float32 X and int64 y, shuffled by its own seeded generator."""
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype= torch.int64),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g)

# Step 3 - DeliveryNet
import torch
import torch.nn as nn


class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std, then returns 2 logits."""

    def __init__(self, mean, std, hidden=32):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).detach().clone().flatten()
        std = torch.as_tensor(std, dtype=torch.float32).detach().clone().flatten()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        n_features = mean.numel()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.layers((x - self.mean) / self.std)

# Step 4 - train_model
import numpy as np
import torch
from torch import nn


def train_model(X, y, seed=0, epochs=8, lr=1e-2, batch_size=64, hidden=32):
    """Seeded training of a DeliveryNet; returns (model, per-epoch mean losses)."""
    set_seed(seed)

    # Keep X's own dtype so the buffers match X.mean(axis=0) / X.std(axis=0) exactly.
    X_np = np.asarray(X)
    mean = torch.as_tensor(X_np.mean(axis=0))
    std = torch.as_tensor(np.maximum(X_np.std(axis=0), 1e-6))

    model = DeliveryNet(mean, std, hidden)

    loader = make_loader(X, y, batch_size, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    epoch_losses = []
    for _ in range(epochs):
        model.train()
        total_loss, n_seen = 0.0, 0
        for xb, yb in loader:
            xb = torch.as_tensor(xb)
            yb = torch.as_tensor(yb, dtype=torch.long)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

            bs = xb.shape[0]
            total_loss += loss.item() * bs
            n_seen += bs
        epoch_losses.append(total_loss / n_seen)

    return model, epoch_losses

# Step 5 - predict_proba
import numpy as np
import torch


def predict_proba(model, X):
    """Probability of class 1 for each row, as a NumPy array, in eval mode without gradients."""
    model.eval()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1)[:, 1]
    return probs.numpy()

# Step 6 - validate_request
def validate_request(payload):
    """(row, []) for a valid request, (None, errors) otherwise."""
    import numbers

    # (name, low, high, must_be_whole), in the required check/row order
    fields = [
        ("distance_km",   0, 100, False),
        ("items",         1,  50, True),
        ("hour",          0,  23, True),
        ("driver_rating", 1,   5, False),
        ("traffic_index", 0,   2, False),
        ("rain",          0,   1, True),
    ]

    errors = []
    row = []

    for name, lo, hi, whole in fields:
        v = payload.get(name)
        if v is None:
            errors.append(f"missing: {name}")
        elif not isinstance(v, numbers.Real) or isinstance(v, bool):
            errors.append(f"not a number: {name}")
        elif whole and not (isinstance(v, numbers.Integral) or float(v).is_integer()):
            errors.append(f"not a whole number: {name}")
        elif not (lo <= v <= hi):
            errors.append(f"out of range: {name}")
        else:
            row.append(float(v))

    known = {name for name, *_ in fields}
    for key in sorted((k for k in payload if k not in known), key=str):
        errors.append(f"unknown field: {key}")

    if errors:
        return None, errors
    return row, []

# Step 7 - save_artifact
import io
import torch


def save_artifact(model, metadata):
    """Bytes holding the state dict, the hidden width and the metadata."""
    from torch import nn

    first_linear = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
    if first_linear is None:
        raise ValueError("model has no nn.Linear layer to read the hidden width from")

    artifact = {
        "state_dict": model.state_dict(),
        "hidden": int(first_linear.out_features),
        "metadata": dict(metadata),
    }

    buffer = io.BytesIO()
    torch.save(artifact, buffer)
    return buffer.getvalue()

# Step 8 - load_artifact
import io
import torch


def load_artifact(blob):
    """Rebuild a DeliveryNet from save_artifact bytes; return (model in eval mode, metadata)."""
    import io
    import torch

    artifact = torch.load(io.BytesIO(blob), weights_only=True)
    state = artifact["state_dict"]

    model = DeliveryNet(state["mean"], state["std"], artifact["hidden"])
    model.load_state_dict(state)  # strict=True: fails loudly on any key or shape mismatch
    model.eval()

    return model, artifact["metadata"]

# Step 9 - export_model
import io
import torch


def export_model(model, example_input):
    """Trace the model in eval mode and return TorchScript bytes."""
    import io
    import numpy as np
    import torch

    model.eval()
    if not isinstance(example_input, torch.Tensor):
        example_input = torch.as_tensor(np.asarray(example_input, dtype=np.float32))

    with torch.no_grad():
        traced = torch.jit.trace(model, example_input)

    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    return buffer.getvalue()

# Step 10 - batch_predict
import numpy as np
import torch


def batch_predict(model, rows, max_batch=32):
    """Late-delivery probability for each row, using as few forward passes as possible."""
    import numpy as np
    import torch

    if max_batch < 1:
        raise ValueError("max_batch must be at least 1")
    if len(rows) == 0:
        return [], 0

    X = np.asarray(rows, dtype=np.float32)
    model.eval()

    probs = []
    calls = 0
    with torch.no_grad():
        for start in range(0, len(X), max_batch):
            chunk = torch.from_numpy(X[start:start + max_batch])
            p = torch.softmax(model(chunk), dim=1)[:, 1]
            probs.extend(p.tolist())
            calls += 1

    return probs, calls

# Step 11 - quantize_weights
import copy
import torch
from torch import nn


def quantize_weights(model, bits=8):
    """Copy of the model with per-row symmetric weight quantization, plus storage sizes."""
    import copy
    import torch
    from torch import nn

    if bits < 2:
        raise ValueError("bits must be at least 2 (bits=1 gives L=0)")
    L = 2 ** (bits - 1) - 1

    qmodel = copy.deepcopy(model)

    n_weights = n_biases = n_rows = 0
    with torch.no_grad():
        for m in qmodel.modules():
            if not isinstance(m, nn.Linear):
                continue
            W = m.weight
            max_abs = W.abs().amax(dim=1, keepdim=True)          # one value per output row
            scale = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs / L)
            W.copy_(torch.clamp(torch.round(W / scale), -L, L) * scale)

            n_weights += W.numel()
            n_rows += W.shape[0]
            if m.bias is not None:
                n_biases += m.bias.numel()

    float_bytes = 4 * (n_weights + n_biases)
    quantized_bytes = (n_weights * bits) // 8 + 4 * n_rows + 4 * n_biases
    size = {
        "float_bytes": float_bytes,
        "quantized_bytes": quantized_bytes,
        "ratio": round(float_bytes / quantized_bytes, 2) if quantized_bytes else 0.0,
    }
    return qmodel, size

# Step 12 - drift_report
import numpy as np


def drift_report(reference, live, names, bins=10, threshold=0.2):
    """Per-column PSI between training (reference) and live inputs."""
    import numpy as np

    ref = np.asarray(reference, dtype=float)
    liv = np.asarray(live, dtype=float)
    if ref.ndim == 1:
        ref = ref[:, None]
    if liv.ndim == 1:
        liv = liv[:, None]

    eps = 1e-6
    psi, drifted = {}, []

    for j, name in enumerate(names):
        r, l = ref[:, j], liv[:, j]
        uniq = np.unique(r)

        if len(uniq) <= bins:
            # One bucket per distinct reference value + one for unseen live values.
            r_counts = np.array([(r == u).sum() for u in uniq] + [0])
            l_counts = np.array([(l == u).sum() for u in uniq] + [(~np.isin(l, uniq)).sum()])
        else:
            edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
            inner = edges[1:-1]
            n_buckets = len(inner) + 1
            # side="right": a value equal to an inner edge goes to the bucket on its right;
            # below-min lands in bucket 0, above-max in the last bucket.
            r_counts = np.bincount(np.searchsorted(inner, r, side="right"), minlength=n_buckets)
            l_counts = np.bincount(np.searchsorted(inner, l, side="right"), minlength=n_buckets)

        r_share = np.clip(r_counts / max(len(r), 1), eps, None)
        l_share = np.clip(l_counts / max(len(l), 1), eps, None)
        value = float(np.sum((l_share - r_share) * np.log(l_share / r_share)))

        psi[name] = round(value, 4)
        if value > threshold:
            drifted.append(name)

    return {"psi": psi, "drifted": drifted}

# Step 13 - shadow_compare
import numpy as np


def shadow_compare(prod_probs, cand_probs, labels, min_labeled=200, min_gain=0.01, threshold=0.5):
    """Decide promote / reject / hold for a candidate from a shadow run."""
    import numpy as np

    prod = np.asarray(prod_probs, dtype=float)
    cand = np.asarray(cand_probs, dtype=float)
    y = np.asarray(labels, dtype=float)          # None -> nan as well
    if not (len(prod) == len(cand) == len(y)):
        raise ValueError("prod_probs, cand_probs and labels must have the same length")

    prod_pred = (prod >= threshold).astype(int)
    cand_pred = (cand >= threshold).astype(int)

    agreement = float((prod_pred == cand_pred).mean()) if len(prod) else None

    known = ~np.isnan(y)
    labeled = int(known.sum())

    result = {
        "agreement": agreement,
        "labeled": labeled,
        "prod_accuracy": None,
        "cand_accuracy": None,
    }

    if labeled < min_labeled:
        result["decision"] = "hold"
        return result

    y_known = y[known].astype(int)
    prod_acc = float((prod_pred[known] == y_known).mean())
    cand_acc = float((cand_pred[known] == y_known).mean())
    result["prod_accuracy"] = prod_acc
    result["cand_accuracy"] = cand_acc

    # Small tolerance so an exact gain of min_gain isn't lost to float error (e.g. 0.72 - 0.71).
    result["decision"] = "promote" if cand_acc - prod_acc >= min_gain - 1e-12 else "reject"
    return result

