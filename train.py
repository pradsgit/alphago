import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split


def train(net, dataset, epochs=10, batch_size=128, lr=1e-3,
          val_split=0.1, checkpoint_dir='checkpoints', device=None):
    """
    Train AlphaGoNet on a GoDataset.

    Saves best model checkpoint based on validation loss.
    Returns dict of training history.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    net = net.to(device)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ── train / val split ─────────────────────────────────────────────────────
    val_size   = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    history   = {'train_loss': [], 'val_loss': [], 'policy_acc': []}
    best_val  = float('inf')

    for epoch in range(epochs):
        # ── training ──────────────────────────────────────────────────────────
        net.train()
        train_loss = 0.0

        for x, move_idx, z in train_loader:
            x, move_idx, z = x.to(device), move_idx.to(device), z.to(device)

            policy_logits, value = net(x)

            p_loss = F.cross_entropy(policy_logits, move_idx)
            v_loss = F.mse_loss(value.squeeze(1), z)
            loss   = p_loss + v_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── validation ────────────────────────────────────────────────────────
        val_loss, policy_acc = evaluate(net, val_loader, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['policy_acc'].append(policy_acc)

        print(f"epoch {epoch+1:3d}/{epochs} | "
              f"train {train_loss:.4f} | "
              f"val {val_loss:.4f} | "
              f"policy acc {policy_acc:.3f}")

        # ── checkpoint ────────────────────────────────────────────────────────
        if val_loss < best_val:
            best_val = val_loss
            path     = os.path.join(checkpoint_dir, 'best.pt')
            torch.save({'epoch': epoch, 'model': net.state_dict(),
                        'val_loss': val_loss}, path)

    return history


def evaluate(net, loader, device):
    """
    Compute val loss and policy accuracy without updating weights.
    Returns (val_loss, policy_accuracy).
    """
    net.eval()
    total_loss    = 0.0
    correct       = 0
    total         = 0

    with torch.no_grad():
        for x, move_idx, z in loader:
            x, move_idx, z = x.to(device), move_idx.to(device), z.to(device)

            policy_logits, value = net(x)

            p_loss = F.cross_entropy(policy_logits, move_idx)
            v_loss = F.mse_loss(value.squeeze(1), z)
            total_loss += (p_loss + v_loss).item()

            preds   = policy_logits.argmax(dim=1)
            correct += (preds == move_idx).sum().item()
            total   += len(move_idx)

    return total_loss / len(loader), correct / total


def load_checkpoint(net, path, device=None):
    """Load a saved checkpoint into net."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device)
    net.load_state_dict(checkpoint['model'])
    print(f"loaded checkpoint from epoch {checkpoint['epoch']+1}, "
          f"val_loss={checkpoint['val_loss']:.4f}")
    return net
