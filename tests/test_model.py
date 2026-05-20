import numpy as np
import torch
import pytest
from model import AlphaGoNet, ResidualBlock, board_to_tensor


@pytest.fixture
def net():
    return AlphaGoNet(board_size=9, in_channels=3, filters=64, num_blocks=5)


@pytest.fixture
def empty_board():
    return np.zeros((9, 9), dtype=np.int8)


@pytest.fixture
def sample_board():
    board = np.zeros((9, 9), dtype=np.int8)
    board[4, 4] = 1    # black stone
    board[2, 2] = -1   # white stone
    return board


# ── board_to_tensor ───────────────────────────────────────────────────────────

class TestBoardToTensor:
    def test_output_shape(self, sample_board):
        t = board_to_tensor(sample_board, current_player=1)
        assert t.shape == (3, 9, 9)

    def test_my_stones_plane(self, sample_board):
        t = board_to_tensor(sample_board, current_player=1)
        assert t[0, 4, 4] == 1.0   # black stone at (4,4)
        assert t[0, 2, 2] == 0.0   # white stone not in my plane

    def test_opponent_stones_plane(self, sample_board):
        t = board_to_tensor(sample_board, current_player=1)
        assert t[1, 2, 2] == 1.0   # white stone at (2,2)
        assert t[1, 4, 4] == 0.0   # black stone not in opponent plane

    def test_color_plane_black(self, sample_board):
        t = board_to_tensor(sample_board, current_player=1)
        assert torch.all(t[2] == 1.0)

    def test_color_plane_white(self, sample_board):
        t = board_to_tensor(sample_board, current_player=-1)
        assert torch.all(t[2] == 0.0)

    def test_planes_flip_when_player_changes(self, sample_board):
        t_black = board_to_tensor(sample_board, current_player=1)
        t_white = board_to_tensor(sample_board, current_player=-1)
        # my stones and opponent stones swap
        assert torch.equal(t_black[0], t_white[1])
        assert torch.equal(t_black[1], t_white[0])

    def test_empty_board_planes_are_zero(self, empty_board):
        t = board_to_tensor(empty_board, current_player=1)
        assert torch.all(t[0] == 0.0)
        assert torch.all(t[1] == 0.0)

    def test_output_is_float32(self, sample_board):
        t = board_to_tensor(sample_board, current_player=1)
        assert t.dtype == torch.float32


# ── ResidualBlock ─────────────────────────────────────────────────────────────

class TestResidualBlock:
    def test_output_shape_matches_input(self):
        block = ResidualBlock(filters=64)
        x = torch.randn(2, 64, 9, 9)
        out = block(x)
        assert out.shape == x.shape

    def test_works_with_different_filter_sizes(self):
        for filters in [32, 64, 128]:
            block = ResidualBlock(filters=filters)
            x = torch.randn(1, filters, 9, 9)
            out = block(x)
            assert out.shape == x.shape

    def test_output_is_not_identical_to_input(self):
        block = ResidualBlock(filters=64)
        x = torch.randn(1, 64, 9, 9)
        out = block(x)
        assert not torch.equal(out, x)


# ── AlphaGoNet ────────────────────────────────────────────────────────────────

class TestAlphaGoNet:
    def test_policy_output_shape(self, net, sample_board):
        x = board_to_tensor(sample_board, 1).unsqueeze(0)
        policy, _ = net(x)
        assert policy.shape == (1, 82)

    def test_value_output_shape(self, net, sample_board):
        x = board_to_tensor(sample_board, 1).unsqueeze(0)
        _, value = net(x)
        assert value.shape == (1, 1)

    def test_value_in_range(self, net, sample_board):
        x = board_to_tensor(sample_board, 1).unsqueeze(0)
        _, value = net(x)
        assert -1.0 <= value.item() <= 1.0

    def test_batch_input(self, net, sample_board):
        x = board_to_tensor(sample_board, 1).unsqueeze(0).repeat(4, 1, 1, 1)
        policy, value = net(x)
        assert policy.shape == (4, 82)
        assert value.shape == (4, 1)

    def test_different_boards_produce_different_outputs(self, net):
        board1 = np.zeros((9, 9), dtype=np.int8)
        board2 = np.zeros((9, 9), dtype=np.int8)
        board2[4, 4] = 1
        x1 = board_to_tensor(board1, 1).unsqueeze(0)
        x2 = board_to_tensor(board2, 1).unsqueeze(0)
        policy1, value1 = net(x1)
        policy2, value2 = net(x2)
        assert not torch.equal(policy1, policy2)

    def test_network_learns_on_backward_pass(self, net, sample_board):
        x = board_to_tensor(sample_board, 1).unsqueeze(0)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        policy1, value1 = net(x)
        loss = value1.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        policy2, value2 = net(x)
        assert not torch.equal(value1, value2)

    def test_works_with_small_board(self):
        small_net = AlphaGoNet(board_size=5, in_channels=3, filters=32, num_blocks=2)
        board = np.zeros((5, 5), dtype=np.int8)
        x = board_to_tensor(board, 1).unsqueeze(0)
        policy, value = small_net(x)
        assert policy.shape == (1, 26)   # 25 moves + pass
        assert value.shape == (1, 1)
