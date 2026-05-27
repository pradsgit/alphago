import random
import numpy as np
from go_env import GoEnv
from mcts import MCTS


def random_agent(env):
    """Pick a random legal move."""
    return random.choice(env.get_legal_moves())


def mcts_agent(env, net, n_simulations=100):
    """Pick best move via MCTS."""
    mcts = MCTS(net, n_simulations=n_simulations, board_size=env.size)
    moves, pi = mcts.search(env)
    return moves[pi.argmax()]


def play_game(black_fn, white_fn, board_size=9, max_moves=200):
    """
    Play one game between two agents.
    Returns 1 if black wins, -1 if white wins, 0 for draw.
    """
    env = GoEnv(size=board_size)
    agents = {1: black_fn, -1: white_fn}

    for _ in range(max_moves):
        agent = agents[env.current_player]
        move = agent(env)
        try:
            _, done = env.step(move)
        except ValueError:
            _, done = env.step('pass')
        if done:
            break

    black, white = env.score()
    white += 6.5  # komi
    if black > white:
        return 1
    elif white > black:
        return -1
    return 0


def pit(black_fn, white_fn, n_games=20, board_size=9):
    """
    Play n_games between two agents, alternating colors each game.
    Returns (black_wins, white_wins, draws) from black_fn's perspective.
    """
    wins = draws = losses = 0

    for i in range(n_games):
        # alternate colors to avoid bias
        if i % 2 == 0:
            result = play_game(black_fn, white_fn, board_size)
        else:
            result = -play_game(white_fn, black_fn, board_size)

        if result == 1:
            wins += 1
        elif result == -1:
            losses += 1
        else:
            draws += 1

        print(f"game {i+1}/{n_games} — {'win' if result==1 else 'loss' if result==-1 else 'draw'} "
              f"({wins}W/{losses}L/{draws}D)")

    win_rate = wins / n_games
    print(f"\nresult: {wins}W / {losses}L / {draws}D  —  win rate: {win_rate:.1%}")
    return wins, losses, draws
