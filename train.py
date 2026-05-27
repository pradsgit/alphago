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

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_set, batch_size=batch_size,
                              num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = torch.amp.GradScaler()
    history   = {'train_loss': [], 'val_loss': [], 'policy_acc': []}
    best_val  = float('inf')

    use_amp = device.type == 'cuda'

    for epoch in range(epochs):
        # ── training ──────────────────────────────────────────────────────────
        net.train()
        train_loss = 0.0

        for x, move_idx, z in train_loader:
            x, move_idx, z = x.to(device), move_idx.to(device), z.to(device)

            optimizer.zero_grad()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                 enabled=use_amp):
                policy_logits, value = net(x)
                p_loss = F.cross_entropy(policy_logits, move_idx)
                v_loss = F.mse_loss(value.squeeze(1), z)
                loss   = p_loss + v_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        scheduler.step()

        # ── validation ────────────────────────────────────────────────────────
        val_loss, policy_acc = evaluate(net, val_loader, device, use_amp)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['policy_acc'].append(policy_acc)

        print(f"epoch {epoch+1:3d}/{epochs} | "
              f"train {train_loss:.4f} | "
              f"val {val_loss:.4f} | "
              f"policy acc {policy_acc:.3f} | "
              f"lr {scheduler.get_last_lr()[0]:.2e}")

        # ── checkpoint ────────────────────────────────────────────────────────
        if val_loss < best_val:
            best_val = val_loss
            path     = os.path.join(checkpoint_dir, 'best.pt')
            torch.save({'epoch': epoch, 'model': net.state_dict(),
                        'val_loss': val_loss}, path)

    return history


def evaluate(net, loader, device, use_amp=False):
    """
    Compute val loss and policy accuracy without updating weights.
    Returns (val_loss, policy_accuracy).
    """
    net.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for x, move_idx, z in loader:
            x, move_idx, z = x.to(device), move_idx.to(device), z.to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                 enabled=use_amp):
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
