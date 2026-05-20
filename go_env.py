import numpy as np

class GoEnv:
    def __init__(self, size=9):
        self.size = size
        self.reset()

    def reset(self):
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        self.current_player = 1        # black goes first
        self.prev_board = None         # for ko rule
        self.passes = 0                # consecutive passes
        self.captured = {1: 0, -1: 0} # stones captured by each player
        return self.board.copy()

    def get_neighbors(self, row, col):
        """Return valid adjacent intersections."""
        neighbors = []
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
            r, c = row + dr, col + dc
            if 0 <= r < self.size and 0 <= c < self.size:
                neighbors.append((r, c))
        return neighbors

    def get_group(self, row, col):
        """
        Find all stones connected to (row, col) of the same color.
        Uses flood fill (BFS).
        Returns a set of (row, col) tuples.
        """
        color = self.board[row, col]
        if color == 0:
            return set()

        visited = set()
        queue = [(row, col)]

        while queue:
            r, c = queue.pop()
            if (r, c) in visited:
                continue
            visited.add((r, c))
            for nr, nc in self.get_neighbors(r, c):
                if (nr, nc) not in visited and self.board[nr, nc] == color:
                    queue.append((nr, nc))

        return visited

    def get_liberties(self, row, col):
        """
        Count liberties (empty adjacent intersections) for the group
        containing the stone at (row, col).
        """
        group = self.get_group(row, col)
        liberties = set()
        for r, c in group:
            for nr, nc in self.get_neighbors(r, c):
                if self.board[nr, nc] == 0:
                    liberties.add((nr, nc))
        return liberties

    def render(self):
        """Print the board to console."""
        symbols = {0: '.', 1: 'B', -1: 'W'}
        print('  ' + ' '.join(str(i) for i in range(self.size)))
        for r in range(self.size):
            row_str = str(r) + ' '
            row_str += ' '.join(symbols[self.board[r, c]] for c in range(self.size))
            print(row_str)
        print(f"Current player: {'Black' if self.current_player == 1 else 'White'}")
        print(f"Captured — Black: {self.captured[1]}, White: {self.captured[-1]}")
        print()
