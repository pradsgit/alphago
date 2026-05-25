import os
import torch
import pytest
import tempfile
from data import sgf_coord_to_move, move_to_idx, parse_sgf, replay_game, GoDataset


# ── helpers ───────────────────────────────────────────────────────────────────

def write_sgf(content, tmp_path):
    path = os.path.join(tmp_path, 'test.sgf')
    with open(path, 'w') as f:
        f.write(content)
    return path


SAMPLE_SGF = "(;GM[1]SZ[9]KM[6.5]RE[B+3.5];B[ee];W[ef];B[ff];W[fg];B[gf])"
SAMPLE_SGF_WHITE_WINS = "(;GM[1]SZ[9]KM[6.5]RE[W+2.5];B[ee];W[ef];B[ff])"
SAMPLE_SGF_WRONG_SIZE = "(;GM[1]SZ[19]RE[B+3.5];B[ee];W[ef])"
SAMPLE_SGF_PASS = "(;GM[1]SZ[9]RE[B+1];B[ee];W[];B[ff])"


# ── sgf_coord_to_move ─────────────────────────────────────────────────────────

class TestSgfCoordToMove:
    def test_center(self):
        assert sgf_coord_to_move('ee') == (4, 4)

    def test_corner(self):
        assert sgf_coord_to_move('aa') == (0, 0)

    def test_pass_empty(self):
        assert sgf_coord_to_move('') == 'pass'

    def test_pass_tt(self):
        assert sgf_coord_to_move('tt') == 'pass'

    def test_col_row_order(self):
        # SGF is [col][row] → (row, col)
        assert sgf_coord_to_move('ab') == (1, 0)


# ── move_to_idx ───────────────────────────────────────────────────────────────

class TestMoveToIdx:
    def test_corner(self):
        assert move_to_idx((0, 0)) == 0

    def test_center(self):
        assert move_to_idx((4, 4)) == 40

    def test_last(self):
        assert move_to_idx((8, 8)) == 80

    def test_pass(self):
        assert move_to_idx('pass') == 81

    def test_row_major(self):
        assert move_to_idx((1, 0)) == 9
        assert move_to_idx((0, 1)) == 1


# ── parse_sgf ─────────────────────────────────────────────────────────────────

class TestParseSgf:
    def test_parses_moves(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, _ = parse_sgf(path)
        assert len(moves) == 5

    def test_black_wins(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        _, result = parse_sgf(path)
        assert result == 1

    def test_white_wins(self, tmp_path):
        path = write_sgf(SAMPLE_SGF_WHITE_WINS, tmp_path)
        _, result = parse_sgf(path)
        assert result == -1

    def test_wrong_size_skipped(self, tmp_path):
        path = write_sgf(SAMPLE_SGF_WRONG_SIZE, tmp_path)
        moves, result = parse_sgf(path, size=9)
        assert moves == []
        assert result == 0

    def test_player_order(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, _ = parse_sgf(path)
        assert moves[0][0] == 1    # black first
        assert moves[1][0] == -1   # white second

    def test_pass_move_parsed(self, tmp_path):
        path = write_sgf(SAMPLE_SGF_PASS, tmp_path)
        moves, _ = parse_sgf(path)
        assert moves[1][1] == 'pass'   # white passed


# ── replay_game ───────────────────────────────────────────────────────────────

class TestReplayGame:
    def test_returns_examples(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, result = parse_sgf(path)
        examples = replay_game(moves, result)
        assert len(examples) == 5

    def test_example_structure(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, result = parse_sgf(path)
        examples = replay_game(moves, result)
        board, player, move_idx, z = examples[0]
        assert board.shape == (9, 9)
        assert player in (1, -1)
        assert 0 <= move_idx <= 81
        assert z in (1.0, -1.0)

    def test_black_wins_z_for_black(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, result = parse_sgf(path)
        examples = replay_game(moves, result)
        board, player, move_idx, z = examples[0]
        assert player == 1   # black to move
        assert z == 1.0      # black won

    def test_white_wins_z_for_black(self, tmp_path):
        path = write_sgf(SAMPLE_SGF_WHITE_WINS, tmp_path)
        moves, result = parse_sgf(path)
        examples = replay_game(moves, result)
        board, player, move_idx, z = examples[0]
        assert player == 1    # black to move
        assert z == -1.0      # white won, bad for black


# ── GoDataset ─────────────────────────────────────────────────────────────────

class TestGoDataset:
    @pytest.fixture
    def dataset(self, tmp_path):
        path = write_sgf(SAMPLE_SGF, tmp_path)
        moves, result = parse_sgf(path)
        examples = replay_game(moves, result)
        return GoDataset(examples)

    def test_length(self, dataset):
        assert len(dataset) == 5

    def test_item_shapes(self, dataset):
        x, move_idx, z = dataset[0]
        assert x.shape == (3, 9, 9)
        assert move_idx.shape == ()
        assert z.shape == ()

    def test_x_dtype(self, dataset):
        x, _, _ = dataset[0]
        assert x.dtype == torch.float32

    def test_move_idx_dtype(self, dataset):
        _, move_idx, _ = dataset[0]
        assert move_idx.dtype == torch.long

    def test_z_dtype(self, dataset):
        _, _, z = dataset[0]
        assert z.dtype == torch.float32

    def test_z_values_are_valid(self, dataset):
        for i in range(len(dataset)):
            _, _, z = dataset[i]
            assert z.item() in (1.0, -1.0)
