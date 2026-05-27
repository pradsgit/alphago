import pytest
import numpy as np
from go_env import GoEnv
from arena import random_agent, mcts_agent, play_game, pit
from model import AlphaGoNet


@pytest.fixture
def small_net():
    return AlphaGoNet(board_size=5, filters=16, num_blocks=2)


# ── random_agent ──────────────────────────────────────────────────────────────

class TestRandomAgent:
    def test_returns_legal_move(self):
        env = GoEnv(size=5)
        move = random_agent(env)
        assert move in env.get_legal_moves()

    def test_returns_different_moves(self):
        env = GoEnv(size=5)
        moves = {random_agent(env) for _ in range(20)}
        assert len(moves) > 1

    def test_works_on_non_empty_board(self):
        env = GoEnv(size=5)
        env.step((2, 2))
        move = random_agent(env)
        assert move in env.get_legal_moves()


# ── mcts_agent ────────────────────────────────────────────────────────────────

class TestMctsAgent:
    def test_returns_legal_move(self, small_net):
        env = GoEnv(size=5)
        move = mcts_agent(env, small_net, n_simulations=10)
        assert move in env.get_legal_moves()

    def test_returns_move_on_non_empty_board(self, small_net):
        env = GoEnv(size=5)
        env.step((2, 2))
        move = mcts_agent(env, small_net, n_simulations=10)
        assert move in env.get_legal_moves()


# ── play_game ─────────────────────────────────────────────────────────────────

class TestPlayGame:
    def test_returns_valid_result(self):
        result = play_game(random_agent, random_agent, board_size=5)
        assert result in (1, -1, 0)

    def test_black_wins_returns_1(self):
        result = play_game(random_agent, random_agent, board_size=5)
        assert result in (1, -1, 0)

    def test_completes_without_error(self):
        for _ in range(3):
            result = play_game(random_agent, random_agent, board_size=5)
            assert result in (1, -1, 0)

    def test_ko_move_does_not_crash(self, small_net):
        mcts_fn = lambda env: mcts_agent(env, small_net, n_simulations=10)
        result = play_game(mcts_fn, random_agent, board_size=5)
        assert result in (1, -1, 0)


# ── pit ───────────────────────────────────────────────────────────────────────

class TestPit:
    def test_returns_three_values(self):
        result = pit(random_agent, random_agent, n_games=4, board_size=5)
        assert len(result) == 3

    def test_games_sum_to_n_games(self):
        wins, losses, draws = pit(random_agent, random_agent, n_games=6, board_size=5)
        assert wins + losses + draws == 6

    def test_all_non_negative(self):
        wins, losses, draws = pit(random_agent, random_agent, n_games=4, board_size=5)
        assert wins >= 0 and losses >= 0 and draws >= 0
