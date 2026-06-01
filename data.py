import re
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from go_env import GoEnv
from model import board_to_tensor


def sgf_coord_to_move(coord, size=9):
    """Convert an SGF coordinate string to a board move.

    Args:
        coord: two-character string like 'ee', or '' / 'tt' for pass
        size: board size

    Returns:
        (row, col) tuple or 'pass'
    """
    if coord == '' or coord == 'tt':
        return 'pass'
    col = ord(coord[0]) - ord('a')
    row = ord(coord[1]) - ord('a')
    if 0 <= row < size and 0 <= col < size:
        return (row, col)
    return 'pass'


def move_to_idx(move, size=9):
    """Convert a move to a flat action index.

    Args:
        move: (row, col) tuple or 'pass'
        size: board size

    Returns:
        Integer in [0, size*size]; pass maps to size*size
    """
    if move == 'pass':
        return size * size
    r, c = move
    return r * size + c


def parse_sgf(filepath, size=9):
    """Parse an SGF file into moves and game result.

    Args:
        filepath: path to .sgf file
        size: expected board size; files with a different SZ[] are skipped

    Returns:
        Tuple (moves, result) where moves is a list of (player, move) tuples
        and result is +1 (black wins), -1 (white wins), or 0 (unknown)
    """
    with open(filepath, 'r', errors='replace') as f:
        content = f.read()

    # extract board size
    sz_match = re.search(r'SZ\[(\d+)\]', content)
    if sz_match and int(sz_match.group(1)) != size:
        return [], 0   # wrong board size, skip

    # extract result
    result = 0
    re_match = re.search(r'RE\[([^\]]+)\]', content)
    if re_match:
        result_str = re_match.group(1).upper()
        if result_str.startswith('B'):
            result = 1    # black wins
        elif result_str.startswith('W'):
            result = -1   # white wins

    # extract moves — B[xx] and W[xx]
    moves = []
    for match in re.finditer(r';([BW])\[([a-z]*)\]', content):
        player_char = match.group(1)
        coord       = match.group(2)
        player      = 1 if player_char == 'B' else -1
        move        = sgf_coord_to_move(coord, size)
        moves.append((player, move))

    return moves, result


def replay_game(moves, result, size=9):
    """Replay a parsed game and collect supervised training examples.

    Args:
        moves: list of (player, move) tuples from parse_sgf
        result: +1 if black wins, -1 if white wins
        size: board size

    Returns:
        List of (board, current_player, move_idx, z) tuples, one per legal move played
    """
    env      = GoEnv(size=size)
    examples = []

    for player, move in moves:
        if env.current_player != player:
            continue   # skip if player order mismatch

        board          = env.board.copy()
        current_player = env.current_player
        move_idx       = move_to_idx(move, size)

        try:
            _, done = env.step(move)
        except ValueError:
            break   # illegal move in SGF, stop replaying

        # z from perspective of current player
        z = result if current_player == 1 else -result
        examples.append((board, current_player, move_idx, z))

        if done:
            break

    return examples


class GoDataset(Dataset):
    def __init__(self, examples):
        """Wrap a list of supervised examples as a PyTorch Dataset.

        Args:
            examples: list of (board, current_player, move_idx, z) tuples
        """
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        board, current_player, move_idx, z = self.examples[idx]
        x = board_to_tensor(board, current_player)
        return (
            x,
            torch.tensor(move_idx, dtype=torch.long),
            torch.tensor(z, dtype=torch.float32)
        )


def load_sgf_directory(path, size=9, max_games=None):
    """Load all SGF files from a directory into a GoDataset.

    Args:
        path: directory containing .sgf files
        size: board size to filter for
        max_games: if set, load at most this many files

    Returns:
        GoDataset containing all positions from valid games
    """
    examples  = []
    sgf_files = [f for f in os.listdir(path) if f.endswith('.sgf')]

    if max_games:
        sgf_files = sgf_files[:max_games]

    for filename in sgf_files:
        filepath    = os.path.join(path, filename)
        moves, result = parse_sgf(filepath, size=size)

        if not moves or result == 0:
            continue   # skip games with no moves or unknown result

        game_examples = replay_game(moves, result, size=size)
        examples.extend(game_examples)

    print(f"loaded {len(sgf_files)} games → {len(examples)} positions")
    return GoDataset(examples)
