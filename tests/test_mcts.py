import numpy as np
import torch
import pytest
from go_env import GoEnv
from model import AlphaGoNet
from mcts import MCTS, MCTSNode


@pytest.fixture
def net():
    return AlphaGoNet(board_size=9)


@pytest.fixture
def small_net():
    return AlphaGoNet(board_size=5)


@pytest.fixture
def env():
    return GoEnv(size=9)


@pytest.fixture
def small_env():
    return GoEnv(size=5)


@pytest.fixture
def mcts(net):
    return MCTS(net, c_puct=1.0, n_simulations=10, board_size=9)


@pytest.fixture
def small_mcts(small_net):
    return MCTS(small_net, c_puct=1.0, n_simulations=10, board_size=5)


# ── MCTSNode ──────────────────────────────────────────────────────────────────

class TestMCTSNode:
    def test_initial_stats_are_zero(self, env):
        node = MCTSNode(env.board, env.current_player)
        assert node.N == 0
        assert node.W == 0.0
        assert node.Q == 0.0

    def test_not_expanded_at_init(self, env):
        node = MCTSNode(env.board, env.current_player)
        assert not node.is_expanded

    def test_no_children_at_init(self, env):
        node = MCTSNode(env.board, env.current_player)
        assert len(node.children) == 0

    def test_not_terminal_at_start(self, env):
        node = MCTSNode(env.board, env.current_player, passes=0)
        assert not node.is_terminal

    def test_terminal_when_two_passes(self, env):
        node = MCTSNode(env.board, env.current_player, passes=2)
        assert node.is_terminal

    def test_puct_score_with_no_visits(self, env):
        node = MCTSNode(env.board, env.current_player, prior=0.5)
        score = node.puct_score(c_puct=1.0, parent_N=1)
        assert score == pytest.approx(0.0 + 1.0 * 0.5 * 1.0 / 1.0)

    def test_ucb_exploration_shrinks_with_visits(self, env):
        node = MCTSNode(env.board, env.current_player, prior=0.5)
        score_n0 = node.puct_score(c_puct=1.0, parent_N=10)
        node.N = 5
        score_n5 = node.puct_score(c_puct=1.0, parent_N=10)
        assert score_n0 > score_n5

    def test_best_child_picks_highest_ucb(self, env):
        parent = MCTSNode(env.board, env.current_player)
        parent.N = 1

        board = env.board.copy()
        child_a = MCTSNode(board, 1, prior=0.1)
        child_b = MCTSNode(board, 1, prior=0.8)   # higher prior
        child_c = MCTSNode(board, 1, prior=0.1)

        parent.children = {'a': child_a, 'b': child_b, 'c': child_c}
        assert parent.best_child(c_puct=1.0) is child_b


# ── MCTS.search ───────────────────────────────────────────────────────────────

class TestMCTSSearch:
    def test_returns_all_legal_moves(self, small_mcts, small_env):
        moves, pi = small_mcts.search(small_env)
        assert len(moves) == 26   # 25 intersections + pass

    def test_pi_sums_to_one(self, small_mcts, small_env):
        _, pi = small_mcts.search(small_env)
        assert pi.sum() == pytest.approx(1.0, abs=1e-5)

    def test_pi_all_non_negative(self, small_mcts, small_env):
        _, pi = small_mcts.search(small_env)
        assert np.all(pi >= 0)

    def test_most_visited_move_has_highest_pi(self, small_mcts, small_env):
        moves, pi = small_mcts.search(small_env)
        best_idx  = pi.argmax()
        assert pi[best_idx] == pi.max()

    def test_more_simulations_changes_distribution(self, small_net, small_env):
        mcts_few  = MCTS(small_net, n_simulations=5,  board_size=5)
        mcts_many = MCTS(small_net, n_simulations=50, board_size=5)
        _, pi_few  = mcts_few.search(small_env)
        _, pi_many = mcts_many.search(small_env)
        assert not np.allclose(pi_few, pi_many)

    def test_search_does_not_modify_env(self, small_mcts, small_env):
        board_before  = small_env.board.copy()
        player_before = small_env.current_player
        small_mcts.search(small_env)
        assert np.array_equal(small_env.board, board_before)
        assert small_env.current_player == player_before


# ── MCTS internals ────────────────────────────────────────────────────────────

class TestMCTSInternals:
    def test_expand_creates_children(self, small_mcts, small_env):
        node = MCTSNode(small_env.board, small_env.current_player)
        small_mcts._expand(node)
        assert len(node.children) == 26   # 25 + pass
        assert node.is_expanded

    def test_expand_priors_sum_to_one(self, small_mcts, small_env):
        node = MCTSNode(small_env.board, small_env.current_player)
        small_mcts._expand(node)
        total_prior = sum(c.prior for c in node.children.values())
        assert total_prior == pytest.approx(1.0, abs=1e-5)

    def test_expand_does_nothing_on_terminal(self, small_mcts, small_env):
        node = MCTSNode(small_env.board, small_env.current_player, passes=2)
        small_mcts._expand(node)
        assert len(node.children) == 0

    def test_evaluate_returns_scalar_in_range(self, small_mcts, small_env):
        node  = MCTSNode(small_env.board, small_env.current_player)
        value = small_mcts._evaluate(node)
        assert -1.0 <= value <= 1.0

    def test_backup_updates_n_w_q(self, small_mcts, small_env):
        root  = MCTSNode(small_env.board, small_env.current_player)
        child = MCTSNode(small_env.board, -1, parent=root)
        small_mcts._backup(child, 0.6)
        assert child.N == 1
        assert child.W == pytest.approx(0.6)
        assert child.Q == pytest.approx(0.6)

    def test_backup_flips_sign_at_parent(self, small_mcts, small_env):
        root  = MCTSNode(small_env.board, small_env.current_player)
        child = MCTSNode(small_env.board, -1, parent=root)
        small_mcts._backup(child, 0.6)
        assert root.W == pytest.approx(-0.6)
        assert root.Q == pytest.approx(-0.6)

    def test_backup_accumulates_across_simulations(self, small_mcts, small_env):
        root  = MCTSNode(small_env.board, small_env.current_player)
        child = MCTSNode(small_env.board, -1, parent=root)
        small_mcts._backup(child, 0.6)
        small_mcts._backup(child, 0.4)
        assert child.N == 2
        assert child.W == pytest.approx(1.0)
        assert child.Q == pytest.approx(0.5)

    def test_move_to_idx_pass(self, small_mcts):
        assert small_mcts._move_to_idx('pass') == 25   # 5*5

    def test_move_to_idx_corner(self, small_mcts):
        assert small_mcts._move_to_idx((0, 0)) == 0

    def test_move_to_idx_last(self, small_mcts):
        assert small_mcts._move_to_idx((4, 4)) == 24   # 5*5 - 1
