import os
import torch
import numpy as np
from go_env import GoEnv
from model import AlphaGoNet
from data import load_sgf_directory
from train import train, load_checkpoint
from mcts import MCTS
from arena import pit, mcts_agent, random_agent
from self_play import self_play_loop

# ── config ────────────────────────────────────────────────────────────────────

BOARD_SIZE      = 9
FILTERS         = 64
NUM_BLOCKS      = 5
EPOCHS          = 20
BATCH_SIZE      = 128
LR              = 1e-3
N_SIMULATIONS   = 200
DATA_DIR        = 'data/sgf'
CHECKPOINT_DIR  = 'checkpoints'
RESUME          = False    # set True to resume from checkpoint


# ── demo game ─────────────────────────────────────────────────────────────────

def play_game(net, board_size=9, n_simulations=50, max_moves=100):
    """Play a demo game between black and white using MCTS, printing the board after each move.

    Args:
        net: AlphaGoNet instance
        board_size: size of the Go board
        n_simulations: MCTS simulations per move
        max_moves: maximum moves before stopping
    """
    env  = GoEnv(size=board_size)
    mcts = MCTS(net, c_puct=1.0, n_simulations=n_simulations, board_size=board_size)
    net.eval()

    print("\n── demo game ──")
    env.render()

    for move_num in range(max_moves):
        moves, pi = mcts.search(env)
        move      = moves[pi.argmax()]

        player = 'Black' if env.current_player == 1 else 'White'
        print(f"move {move_num+1}: {player} plays {move}")

        try:
            _, done = env.step(move)
        except ValueError:
            _, done = env.step('pass')
        env.render()

        if done:
            break

    black, white = env.score()
    print(f"final score — black: {black}, white: {white}")
    print(f"winner: {'Black' if black > white else 'White' if white > black else 'Draw'}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    # ── data ──────────────────────────────────────────────────────────────────
    if not os.path.exists(DATA_DIR):
        print(f"data directory '{DATA_DIR}' not found.")
        print("create it and add .sgf files from https://www.gokgs.com/archives.jsp")
        return

    dataset = load_sgf_directory(DATA_DIR, size=BOARD_SIZE)
    if len(dataset) == 0:
        print("no valid games found in data directory.")
        return

    # ── model ─────────────────────────────────────────────────────────────────
    net = AlphaGoNet(
        board_size=BOARD_SIZE,
        filters=FILTERS,
        num_blocks=NUM_BLOCKS
    )

    if RESUME:
        ckpt = os.path.join(CHECKPOINT_DIR, 'best.pt')
        if os.path.exists(ckpt):
            load_checkpoint(net, ckpt, device)
        else:
            print(f"no checkpoint found at {ckpt}, starting fresh")

    # ── train ─────────────────────────────────────────────────────────────────
    history = train(
        net, dataset,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        checkpoint_dir=CHECKPOINT_DIR,
        device=device
    )

    # ── results ───────────────────────────────────────────────────────────────
    best_epoch = history['val_loss'].index(min(history['val_loss'])) + 1
    best_acc   = max(history['policy_acc'])
    print(f"\nbest val loss at epoch {best_epoch}")
    print(f"best policy accuracy: {best_acc:.3f}")

    # ── demo game ─────────────────────────────────────────────────────────────
    load_checkpoint(net, os.path.join(CHECKPOINT_DIR, 'best.pt'), device)
    play_game(net, board_size=BOARD_SIZE, n_simulations=N_SIMULATIONS)

    # ── vs random ─────────────────────────────────────────────────────────────
    print("\n── vs random player ──")
    mcts_fn  = lambda env: mcts_agent(env, net, n_simulations=N_SIMULATIONS)
    random_fn = random_agent
    pit(mcts_fn, random_fn, n_games=50, board_size=BOARD_SIZE)

    # ── self-play loop ────────────────────────────────────────────────────────
    print("\n── self-play loop ──")
    self_play_loop(
        net,
        n_iterations=20,
        n_games_per_iter=25,
        n_simulations=N_SIMULATIONS,
        board_size=BOARD_SIZE,
        checkpoint_dir=CHECKPOINT_DIR,
        device=device,
    )


if __name__ == '__main__':
    main()
