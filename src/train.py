import copy
import random
import time

import numpy as np
import torch
from torch import nn

from .evaluate import compute_metrics, predict_proba

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU,
               "leaky_relu": nn.LeakyReLU, "elu": nn.ELU, "linear": nn.Identity}
OPTIMIZERS = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam,
              "rmsprop": torch.optim.RMSprop}

DEFAULTS = {"hidden": [], "activation": "relu", "init": "xavier", "dropout": 0.0,
            "optimizer": "adam", "lr": 0.001, "batch_size": 256,
            "max_epochs": 100, "patience": 10, "l1": 0.0, "l2": 0.0, "seed": 42}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_weights(layer, method):
    if method == "random":
        nn.init.normal_(layer.weight, std=0.05)
    elif method == "xavier":
        nn.init.xavier_uniform_(layer.weight)
    elif method == "he":
        nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    elif method == "zero":
        nn.init.zeros_(layer.weight)
    else:
        raise ValueError(f"Unknown init: {method}")
    nn.init.zeros_(layer.bias)


def build_model(n_features, hidden, activation, init, dropout):
    layers, size = [], n_features
    for width in hidden:
        linear = nn.Linear(size, width)
        init_weights(linear, init)
        layers += [linear, ACTIVATIONS[activation]()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        size = width
    output = nn.Linear(size, 1)    
    init_weights(output, init)
    layers.append(output)
    return nn.Sequential(*layers)


def train_model(model, data, cfg, device):
    X = torch.tensor(data["X_train"], device=device)
    y = torch.tensor(data["y_train"], device=device)
    X_val = torch.tensor(data["X_val"], device=device)
    y_val = torch.tensor(data["y_val"], device=device)

    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = OPTIMIZERS[cfg["optimizer"]](model.parameters(), lr=cfg["lr"],
                                       weight_decay=cfg["l2"])
    history = {"train_loss": [], "val_loss": []}
    best_loss, best_epoch, best_state = float("inf"), 0, None
    start = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(X), device=device)
        for i in range(0, len(X), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            loss = loss_fn(model(X[idx]).squeeze(1), y[idx])
            if cfg["l1"] > 0:
                loss = loss + cfg["l1"] * sum(
                    p.abs().sum() for p in model.parameters() if p.dim() > 1)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()   
        with torch.no_grad():
            train_loss = loss_fn(model(X).squeeze(1), y).item()
            val_loss = loss_fn(model(X_val).squeeze(1), y_val).item()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
            break       

    duration = time.time() - start
    if cfg["patience"] and best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch, duration


def run_experiment(data, device="cpu", **changes):
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown settings: {unknown}")
    cfg = {**DEFAULTS, **changes}
    set_seed(cfg["seed"])
    model = build_model(data["X_train"].shape[1], cfg["hidden"],
                        cfg["activation"], cfg["init"], cfg["dropout"])
    history, best_epoch, duration = train_model(model, data, cfg, device)

    probs = predict_proba(model, data["X_val"], device)
    kept = best_epoch if cfg["patience"] else len(history["val_loss"])
    row = {**changes,
           "n_params": sum(p.numel() for p in model.parameters()),
           "best_epoch": best_epoch,
           "train_loss": history["train_loss"][kept - 1],
           "val_loss": history["val_loss"][kept - 1],
           **compute_metrics(data["y_val"], probs),
           "time_s": round(duration, 1)}
    return model, history, row