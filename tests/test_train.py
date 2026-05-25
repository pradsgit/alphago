import os
import torch
import pytest
from torch.utils.data import DataLoader
from model import AlphaGoNet
from data import GoDataset
from train import train, evaluate, load_checkpoint


@pytest.fixture
def net():
    return AlphaGoNet(board_size=9)


@pytest.fixture
def small_net():
    return AlphaGoNet(board_size=5, filters=16, num_blocks=2)


@pytest.fixture
def tiny_dataset():
    """Small synthetic dataset for fast testing."""
    import numpy as np
    examples = []
    board = np.zeros((9, 9), dtype=np.int8)
    for i in range(20):
        examples.append((board, 1, i % 82, 1.0))
    return GoDataset(examples)


@pytest.fixture
def small_dataset():
    import numpy as np
    examples = []
    board = np.zeros((5, 5), dtype=np.int8)
    for i in range(50):
        z = 1.0 if i % 2 == 0 else -1.0
        examples.append((board, 1, i % 26, z))
    return GoDataset(examples)


# ── evaluate ──────────────────────────────────────────────────────────────────

class TestEvaluate:
    def test_returns_loss_and_accuracy(self, net, tiny_dataset):
        loader = DataLoader(tiny_dataset, batch_size=4)
        device = torch.device('cpu')
        loss, acc = evaluate(net, loader, device)
        assert isinstance(loss, float)
        assert isinstance(acc, float)

    def test_loss_is_positive(self, net, tiny_dataset):
        loader = DataLoader(tiny_dataset, batch_size=4)
        loss, _ = evaluate(net, loader, torch.device('cpu'))
        assert loss > 0

    def test_accuracy_in_range(self, net, tiny_dataset):
        loader = DataLoader(tiny_dataset, batch_size=4)
        _, acc = evaluate(net, loader, torch.device('cpu'))
        assert 0.0 <= acc <= 1.0

    def test_net_stays_in_eval_mode(self, net, tiny_dataset):
        loader = DataLoader(tiny_dataset, batch_size=4)
        evaluate(net, loader, torch.device('cpu'))
        assert not net.training


# ── train ─────────────────────────────────────────────────────────────────────

class TestTrain:
    def test_returns_history(self, small_net, small_dataset, tmp_path):
        history = train(small_net, small_dataset, epochs=2,
                        batch_size=8, checkpoint_dir=str(tmp_path))
        assert 'train_loss' in history
        assert 'val_loss' in history
        assert 'policy_acc' in history

    def test_history_length_matches_epochs(self, small_net, small_dataset, tmp_path):
        history = train(small_net, small_dataset, epochs=3,
                        batch_size=8, checkpoint_dir=str(tmp_path))
        assert len(history['train_loss']) == 3

    def test_loss_decreases_over_epochs(self, small_net, small_dataset, tmp_path):
        history = train(small_net, small_dataset, epochs=5,
                        batch_size=8, lr=1e-2, checkpoint_dir=str(tmp_path))
        # loss should generally decrease — first epoch higher than last
        assert history['train_loss'][0] >= history['train_loss'][-1]

    def test_checkpoint_saved(self, small_net, small_dataset, tmp_path):
        train(small_net, small_dataset, epochs=2,
              batch_size=8, checkpoint_dir=str(tmp_path))
        assert os.path.exists(os.path.join(tmp_path, 'best.pt'))

    def test_weights_change_after_training(self, small_net, small_dataset, tmp_path):
        params_before = [p.clone() for p in small_net.parameters()]
        train(small_net, small_dataset, epochs=2,
              batch_size=8, checkpoint_dir=str(tmp_path))
        params_after = list(small_net.parameters())
        changed = any(not torch.equal(b, a)
                      for b, a in zip(params_before, params_after))
        assert changed


# ── load_checkpoint ───────────────────────────────────────────────────────────

class TestLoadCheckpoint:
    def test_loads_saved_checkpoint(self, small_net, small_dataset, tmp_path):
        train(small_net, small_dataset, epochs=2,
              batch_size=8, checkpoint_dir=str(tmp_path))
        ckpt_path = os.path.join(tmp_path, 'best.pt')

        # load into a fresh network
        new_net = AlphaGoNet(board_size=5, filters=16, num_blocks=2)
        load_checkpoint(new_net, ckpt_path)

        # compare new_net weights against saved state dict directly
        saved = torch.load(ckpt_path, map_location='cpu')['model']
        for key, param in new_net.named_parameters():
            assert torch.equal(param, saved[key])
