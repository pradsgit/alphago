import os
import numpy as np
import torch
from torch.utils.data import Dataset
from go_env import GoEnv
from model import board_to_tensor
from mcts import MCTS
from train import train_on_self_play, load_checkpoint
from arena import pit, mcts_agent, random_agent


def generate_game(net, board_size=9, n_simulations=100, temp_threshold=10):
    """Play one self-play game and collect training examples.

    Args:
        net: AlphaGoNet instance
        board_size: size of the Go board
        n_simulations: MCTS simulations per move
        temp_threshold: moves before this index use temperature sampling;
                        moves from this index onward are greedy

    Returns:
        List of (board, current_player, pi, z) tuples, one per move played
    """
    env       = GoEnv(size=board_size)
    mcts      = MCTS(net, c_puct=1.0, n_simulations=n_simulations, board_size=board_size)
    n_actions = board_size * board_size + 1
    examples  = []  # (board, current_player, pi) before outcome is known

    for move_num in range(board_size * board_size * 4):
        moves, counts = mcts.search(env, add_noise=True)

        # build full pi vector over all actions
        pi = np.zeros(n_actions, dtype=np.float32)
        for move, count in zip(moves, counts):
            pi[_move_to_idx(move, board_size)] = count
        pi /= pi.sum()

        examples.append((env.board.copy(), env.current_player, pi))

        # temperature: stochastic early, greedy late
        if move_num < temp_threshold:
            move = moves[np.random.choice(len(moves), p=counts / counts.sum())]
        else:
            move = moves[np.argmax(counts)]

        _, done = env.step(move)
        if done:
            break

    # score and flip z per player perspective
    black, white = env.score()
    white += 6.5  # komi
    if black > white:
        result = 1
    elif white > black:
        result = -1
    else:
        result = 0

    out = []
    for board, player, pi in examples:
        z = result if player == 1 else -result
        out.append((board, player, pi, z))
    return out


def _move_to_idx(move, board_size):
    if move == 'pass':
        return board_size * board_size
    r, c = move
    return r * board_size + c


class SelfPlayDataset(Dataset):
    def __init__(self, examples=None):
        """Wrap a list of self-play examples as a PyTorch Dataset.

        Args:
            examples: list of (board, current_player, pi, z) tuples
        """
        self.examples = examples or []

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        board, current_player, pi, z = self.examples[idx]
        x = board_to_tensor(board, current_player)
        return (
            x,
            torch.tensor(pi, dtype=torch.float32),
            torch.tensor(z, dtype=torch.float32),
        )

    def extend(self, new_examples):
        self.examples.extend(new_examples)


def self_play_loop(net, n_iterations=10, n_games_per_iter=25, n_simulations=100,
                   board_size=9, checkpoint_dir='checkpoints', device=None,
                   max_buffer=50_000, train_epochs=5, lr=1e-3):
    """Run the AlphaZero self-play training loop.

    Each iteration: generate games → train on buffer → save checkpoint → eval vs random.

    Args:
        net: AlphaGoNet instance
        n_iterations: number of generate-train cycles
        n_games_per_iter: self-play games to generate per iteration
        n_simulations: MCTS simulations per move
        board_size: size of the Go board
        checkpoint_dir: directory to write checkpoints
        device: torch device; inferred if None
        max_buffer: maximum number of positions to keep in replay buffer
        train_epochs: training epochs per iteration
        lr: learning rate
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    net = net.to(device)
    os.makedirs(checkpoint_dir, exist_ok=True)
    buffer = []

    for iteration in range(1, n_iterations + 1):
        print(f"\n── self-play iteration {iteration}/{n_iterations} ──")

        # ── generate games ────────────────────────────────────────────────────
        net.eval()
        for g in range(n_games_per_iter):
            examples = generate_game(net, board_size=board_size,
                                     n_simulations=n_simulations)
            buffer.extend(examples)
            print(f"  game {g+1}/{n_games_per_iter}: {len(examples)} positions  "
                  f"(buffer {len(buffer)})", end='\r')
        print()

        if len(buffer) > max_buffer:
            buffer = buffer[-max_buffer:]

        # ── train ─────────────────────────────────────────────────────────────
        dataset = SelfPlayDataset(buffer)
        print(f"training on {len(dataset)} positions...")
        train_on_self_play(net, dataset, epochs=train_epochs, batch_size=128,
                           lr=lr, checkpoint_dir=checkpoint_dir, device=device)

        # ── checkpoint ────────────────────────────────────────────────────────
        path = os.path.join(checkpoint_dir, f'selfplay_iter{iteration:03d}.pt')
        torch.save({'iteration': iteration, 'model': net.state_dict()}, path)
        print(f"saved {path}")

        # ── eval vs random ────────────────────────────────────────────────────
        print("evaluating vs random...")
        net.eval()
        mcts_fn  = lambda env: mcts_agent(env, net, n_simulations=n_simulations)
        pit(mcts_fn, random_agent, n_games=20, board_size=board_size)
