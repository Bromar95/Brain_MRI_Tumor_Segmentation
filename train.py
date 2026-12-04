"""Training and evaluation loops for the U-Net."""
import time

import numpy as np
import torch
from tqdm import tqdm

from logger import Logger
from utils import dsc_per_volume


def evaluate(model, loader, loss_fn, device):
    """Run the model over a loader in order.
    Return mean loss, mean Dice per patient, and the prediction and truth for each slice."""
    model.eval()
    preds, trues, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            losses.append(loss_fn(y_pred, y).item())
            preds.extend(y_pred.cpu().numpy())
            trues.extend(y.cpu().numpy())
    scores = dsc_per_volume(preds, trues, loader.dataset.patient_slice_index)
    return float(np.mean(losses)), float(np.mean(scores)), preds, trues


def train_model(model, train_loader, valid_loader, loss_fn, device, epochs=10, lr=1e-4,
                checkpoint_path="outputs/unet.pt", log_path="outputs/history.csv"):
    """Train with Adam. After each epoch, score the validation patients and save the
    model whenever mean validation Dice improves. Ends with the best model loaded."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    logger = Logger(log_path)
    best_dsc = -1.0

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        train_losses = []
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_loss, val_dsc, _, _ = evaluate(model, valid_loader, loss_fn, device)
        saved = val_dsc > best_dsc
        if saved:
            best_dsc = val_dsc
            torch.save(model.state_dict(), checkpoint_path)

        logger.log(epoch=epoch, train_loss=float(np.mean(train_losses)), val_loss=val_loss,
                   val_dsc=val_dsc, minutes=(time.time() - start) / 60, saved=saved)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model