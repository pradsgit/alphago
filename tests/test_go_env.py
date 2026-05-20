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


# ── step ──────────────────────────────────────────────────────────────────────

class TestStep:
    def test_stone_placed_on_board(self, env):
        env.step((4, 4))
        assert env.board[4, 4] == 1

    def test_player_switches_after_move(self, env):
        env.step((4, 4))
        assert env.current_player == -1

    def test_player_switches_after_pass(self, env):
        env.step('pass')
        assert env.current_player == -1

    def test_single_pass_does_not_end_game(self, env):
        _, done = env.step('pass')
        assert not done

    def test_two_consecutive_passes_ends_game(self, env):
        env.step('pass')
        _, done = env.step('pass')
        assert done

    def test_non_consecutive_passes_do_not_end_game(self, env):
        env.step('pass')
        env.step((4, 4))   # black passed, white plays
        _, done = env.step('pass')
        assert not done

    def test_capture_single_stone(self, env):
        # surround white stone at (4,4) with black
        env.board[4, 4] = -1   # white at center
        env.board[3, 4] = 1    # black up
        env.board[5, 4] = 1    # black down
        env.board[4, 3] = 1    # black left
        # black plays last liberty
        env.step((4, 5))
        assert env.board[4, 4] == 0        # white captured
        assert env.captured[1] == 1        # black captured 1 stone

    def test_capture_group(self, env):
        # white group at (4,4) and (4,5)
        env.board[4, 4] = -1
        env.board[4, 5] = -1
        # surround the group
        env.board[3, 4] = 1
        env.board[3, 5] = 1
        env.board[5, 4] = 1
        env.board[5, 5] = 1
        env.board[4, 3] = 1
        # black fills last liberty
        env.step((4, 6))
        assert env.board[4, 4] == 0
        assert env.board[4, 5] == 0
        assert env.captured[1] == 2

    def test_suicide_is_illegal(self, env):
        # black stones surround center, white tries to play there
        env.board[3, 4] = 1
        env.board[5, 4] = 1
        env.board[4, 3] = 1
        env.board[4, 5] = 1
        env.current_player = -1   # white's turn
        with pytest.raises(ValueError, match="suicide"):
            env.step((4, 4))

    def test_suicide_undoes_board(self, env):
        env.board[3, 4] = 1
        env.board[5, 4] = 1
        env.board[4, 3] = 1
        env.board[4, 5] = 1
        env.current_player = -1
        with pytest.raises(ValueError):
            env.step((4, 4))
        assert env.board[4, 4] == 0   # board restored

    def test_ko_undoes_board(self, env):
        small = GoEnv(size=5)
        small.board[0, 0] = 1
        small.prev_board = small.board.copy()
        small.board[0, 0] = 0
        small.current_player = 1
        board_before = small.board.copy()
        with pytest.raises(ValueError):
            small.step((0, 0))
        assert np.array_equal(small.board, board_before)

    def test_ko_is_illegal(self, env):
        small = GoEnv(size=5)
        # prev_board = state before opponent's last move (black stone at (0,0))
        small.board[0, 0] = 1
        small.prev_board = small.board.copy()
        # opponent moved, removing that stone
        small.board[0, 0] = 0
        # black plays (0,0) → board matches prev_board → ko!
        small.current_player = 1
        with pytest.raises(ValueError, match="ko"):
            small.step((0, 0))


# ── get_legal_moves ───────────────────────────────────────────────────────────

class TestGetLegalMoves:
    def test_empty_board_has_all_moves_plus_pass(self, env):
        moves = env.get_legal_moves()
        assert 'pass' in moves
        assert len(moves) == 81 + 1   # all intersections + pass

    def test_occupied_intersection_not_legal(self, env):
        env.board[4, 4] = 1
        moves = env.get_legal_moves()
        assert (4, 4) not in moves

    def test_pass_always_legal(self, env):
        # fill almost entire board
        for r in range(9):
            for c in range(9):
                env.board[r, c] = 1
        moves = env.get_legal_moves()
        assert 'pass' in moves

    def test_suicide_move_not_legal(self, env):
        # surround (4,4) with black, white cannot play there
        env.board[3, 4] = 1
        env.board[5, 4] = 1
        env.board[4, 3] = 1
        env.board[4, 5] = 1
        env.current_player = -1
        moves = env.get_legal_moves()
        assert (4, 4) not in moves

    def test_ko_move_not_legal(self, env):
        small = GoEnv(size=5)
        small.board[0, 0] = 1
        small.prev_board = small.board.copy()
        small.board[0, 0] = 0
        small.current_player = 1
        moves = small.get_legal_moves()
        assert (0, 0) not in moves

    def test_capture_move_is_legal(self, env):
        # white surrounded on 3 sides, black fills last liberty
        env.board[4, 4] = -1
        env.board[3, 4] = 1
        env.board[5, 4] = 1
        env.board[4, 3] = 1
        # (4,5) is last liberty — black should be able to play there
        moves = env.get_legal_moves()
        assert (4, 5) in moves

    def test_legal_moves_do_not_modify_board(self, env):
        board_snapshot = env.board.copy()
        env.get_legal_moves()
        assert np.array_equal(env.board, board_snapshot)


# ── score ─────────────────────────────────────────────────────────────────────

class TestScore:
    def test_empty_board_is_neutral(self, env):
        black, white = env.score()
        assert black == 0 and white == 0

    def test_black_and_white_territory(self):
        # . . . . .   row 0: borders black wall only → black territory (5)
        # B B B B B   row 1: black wall
        # . . . . .   row 2: borders both walls → neutral (0)
        # W W W W W   row 3: white wall
        # . . . . .   row 4: borders white wall only → white territory (5)
        small = GoEnv(size=5)
        for c in range(5):
            small.board[1, c] = 1    # black wall
        for c in range(5):
            small.board[3, c] = -1   # white wall
        black, white = small.score()
        assert black == 5
        assert white == 5

    def test_neutral_territory_not_counted(self):
        small = GoEnv(size=5)
        for c in range(5):
            small.board[1, c] = 1
        for c in range(5):
            small.board[3, c] = -1
        black, white = small.score()
        # row 2 borders both colors → neutral, total should only be 10 not 15
        assert black + white == 10

    def test_captures_counted_in_score(self, env):
        env.captured[1] = 5   # black captured 5 white stones
        black, white = env.score()
        assert black == 5

    def test_black_wins(self, env):
        # black fills left half, white fills right half, black has more captures
        for r in range(9):
            env.board[r, 0] = 1
        env.captured[1] = 3
        black, white = env.score()
        assert black > white
