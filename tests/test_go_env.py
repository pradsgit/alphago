import numpy as np
import pytest
from go_env import GoEnv


@pytest.fixture
def env():
    return GoEnv(size=9)


# ── board setup ───────────────────────────────────────────────────────────────

class TestReset:
    def test_board_is_empty(self, env):
        assert np.all(env.board == 0)

    def test_board_shape(self, env):
        assert env.board.shape == (9, 9)

    def test_black_goes_first(self, env):
        assert env.current_player == 1

    def test_no_captures_at_start(self, env):
        assert env.captured[1] == 0
        assert env.captured[-1] == 0


# ── get_neighbors ─────────────────────────────────────────────────────────────

class TestNeighbors:
    def test_center_has_four_neighbors(self, env):
        assert len(env.get_neighbors(4, 4)) == 4

    def test_corner_has_two_neighbors(self, env):
        assert len(env.get_neighbors(0, 0)) == 2

    def test_edge_has_three_neighbors(self, env):
        assert len(env.get_neighbors(0, 4)) == 3

    def test_neighbors_are_adjacent(self, env):
        neighbors = env.get_neighbors(4, 4)
        assert (3, 4) in neighbors
        assert (5, 4) in neighbors
        assert (4, 3) in neighbors
        assert (4, 5) in neighbors


# ── get_group ─────────────────────────────────────────────────────────────────

class TestGetGroup:
    def test_single_stone(self, env):
        env.board[4, 4] = 1
        group = env.get_group(4, 4)
        assert group == {(4, 4)}

    def test_connected_stones(self, env):
        env.board[4, 4] = 1
        env.board[4, 5] = 1
        env.board[4, 6] = 1
        group = env.get_group(4, 4)
        assert group == {(4, 4), (4, 5), (4, 6)}

    def test_does_not_include_opponent(self, env):
        env.board[4, 4] = 1
        env.board[4, 5] = -1  # white next to black
        group = env.get_group(4, 4)
        assert (4, 5) not in group

    def test_empty_intersection_returns_empty(self, env):
        group = env.get_group(4, 4)
        assert group == set()

    def test_l_shaped_group(self, env):
        env.board[4, 4] = 1
        env.board[4, 5] = 1
        env.board[5, 5] = 1
        group = env.get_group(4, 4)
        assert group == {(4, 4), (4, 5), (5, 5)}


# ── get_liberties ─────────────────────────────────────────────────────────────

class TestGetLiberties:
    def test_center_stone_has_four_liberties(self, env):
        env.board[4, 4] = 1
        libs = env.get_liberties(4, 4)
        assert len(libs) == 4

    def test_corner_stone_has_two_liberties(self, env):
        env.board[0, 0] = 1
        libs = env.get_liberties(0, 0)
        assert len(libs) == 2

    def test_liberties_reduced_by_opponent(self, env):
        env.board[4, 4] = 1
        env.board[4, 5] = -1  # white blocks one liberty
        libs = env.get_liberties(4, 4)
        assert len(libs) == 3

    def test_connected_group_shares_liberties(self, env):
        env.board[4, 4] = 1
        env.board[4, 5] = 1
        libs = env.get_liberties(4, 4)
        # two stones share liberties, not double counted
        assert len(libs) == 6

    def test_zero_liberties_when_surrounded(self, env):
        env.board[4, 4] = 1
        env.board[3, 4] = -1
        env.board[5, 4] = -1
        env.board[4, 3] = -1
        env.board[4, 5] = -1
        libs = env.get_liberties(4, 4)
        assert len(libs) == 0
