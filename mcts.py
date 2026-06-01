import numpy as np
import torch
from go_env import GoEnv
from model import board_to_tensor


class MCTSNode:
    def __init__(self, board, current_player, passes=0,
                 parent=None, move=None, prior=0.0, prev_board=None):
        self.board          = board.copy()
        self.current_player = current_player
        self.passes         = passes
        self.parent         = parent
        self.move           = move
        self.prior          = prior
        self.prev_board     = prev_board.copy() if prev_board is not None else None
        self.N              = 0
        self.Q              = 0.0
        self.children       = {} # { (2,3): MCTSNode(...), ...}  # a dict of legal move to mctsnode
        self.is_expanded    = False

    @property
    def is_terminal(self):
        return self.passes >= 2

    def puct_score(self, c_puct, parent_N):
        """Compute PUCT score from this node's perspective (called on child).

        Args:
            c_puct: exploration constant
            parent_N: visit count of the parent node

        Returns:
            Float score; higher is better for the parent to select this child
        """
        U = c_puct * self.prior * np.sqrt(parent_N) / (1 + self.N)
        return -self.Q + U  # Q is from child's (opponent's) perspective

    def best_child(self, c_puct):
        """Select the child with the highest PUCT score (called on parent).

        Args:
            c_puct: exploration constant

        Returns:
            MCTSNode with the highest PUCT score among children
        """
        return max(
            self.children.values(),
            key=lambda n: n.puct_score(c_puct, self.N)
        )


class MCTS:
    def __init__(self, net, c_puct=1.0, n_simulations=100, board_size=9):
        self.net           = net
        self.c_puct        = c_puct
        self.n_simulations = n_simulations
        self.board_size    = board_size
        self.device        = next(net.parameters()).device

    def search(self, env, add_noise=False):
        """Run MCTS from the given environment state.

        Args:
            env: GoEnv instance representing the current position
            add_noise: if True, add Dirichlet noise to root priors for exploration

        Returns:
            Tuple (moves, pi) where moves is a list of legal moves and pi is
            the normalized visit count distribution over those moves
        """
        root = MCTSNode(env.board, env.current_player, passes=env.passes,
                        prev_board=env.prev_board)
        self._expand(root)

        if add_noise:
            self._add_dirichlet_noise(root)

        for _ in range(self.n_simulations):
            self._simulate(root)

        moves  = list(root.children.keys())
        counts = np.array([root.children[m].N for m in moves], dtype=np.float32)
        pi     = counts / counts.sum()
        return moves, pi

    def _add_dirichlet_noise(self, node, alpha=0.3, epsilon=0.25):
        """Mix Dirichlet noise into root children priors for exploration.

        Args:
            node: root MCTSNode whose children priors will be perturbed
            alpha: Dirichlet concentration (0.3 suits 9x9 Go)
            epsilon: noise weight; prior = (1-ε)*policy + ε*noise
        """
        moves = list(node.children.keys())
        if not moves:
            return
        noise = np.random.dirichlet([alpha] * len(moves))
        for move, eta in zip(moves, noise):
            child = node.children[move]
            child.prior = (1 - epsilon) * child.prior + epsilon * eta

    def _simulate(self, root):
        node = root

        # ── selection: walk down until unexpanded or terminal ─────────────────
        while node.is_expanded and not node.is_terminal:
            node = node.best_child(self.c_puct)

        # ── expansion + evaluation ────────────────────────────────────────────
        if node.is_terminal:
            value = self._terminal_value(node)
        else:
            self._expand(node)
            value = self._evaluate(node)

        # ── backup ────────────────────────────────────────────────────────────
        self._backup(node, value)

    def _expand(self, node):
        if node.is_terminal:
            return

        # run policy network on this board position
        tensor = board_to_tensor(node.board, node.current_player).to(self.device)
        with torch.no_grad():
            policy_logits, _ = self.net(tensor.unsqueeze(0))

        # get legal moves and mask illegal ones before softmax
        env         = self._to_env(node)
        legal_moves = env.get_legal_moves()
        policy      = self._masked_softmax(policy_logits.squeeze(0), legal_moves)

        # create one child node per legal move
        for move in legal_moves:
            child_board, child_player, child_passes, child_prev = self._apply_move(node, move)
            idx = self._move_to_idx(move)
            node.children[move] = MCTSNode(
                child_board, child_player, passes=child_passes,
                parent=node, move=move, prior=policy[idx].item(),
                prev_board=child_prev
            )

        node.is_expanded = True

    def _evaluate(self, node):
        tensor = board_to_tensor(node.board, node.current_player).to(self.device)
        with torch.no_grad():
            _, value = self.net(tensor.unsqueeze(0))
        return value.item()

    def _terminal_value(self, node):
        env          = self._to_env(node)
        black, white = env.score()
        if black > white:
            result = 1.0
        elif white > black:
            result = -1.0
        else:
            result = 0.0
        return result if node.current_player == 1 else -result

    def _backup(self, node, value):
        while node is not None:
            node.N += 1
            node.Q += (value - node.Q) / node.N
            value   = -value
            node    = node.parent

    def _masked_softmax(self, logits, legal_moves):
        mask = torch.full(logits.shape, float('-inf'), device=logits.device)
        for move in legal_moves:
            idx       = self._move_to_idx(move)
            mask[idx] = logits[idx]
        return torch.softmax(mask, dim=0)

    def _move_to_idx(self, move):
        if move == 'pass':
            return self.board_size * self.board_size
        r, c = move
        return r * self.board_size + c

    def _apply_move(self, node, move):
        env = self._to_env(node)
        env.step(move)
        return env.board.copy(), env.current_player, env.passes, env.prev_board

    def _to_env(self, node):
        env                = GoEnv(size=self.board_size)
        env.board          = node.board.copy()
        env.current_player = node.current_player
        env.passes         = node.passes
        env.prev_board     = node.prev_board.copy() if node.prev_board is not None else None
        env.captured       = {1: 0, -1: 0}
        return env
