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
            r, c = queue.pop() # pops from end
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

    def step(self, move):
        """
        Play a move. move = (row, col) or 'pass'.
        Returns (board, done).
        """
        # ── handle pass ───────────────────────────────────────────────────────
        if move == 'pass':
            self.passes += 1
            self.current_player *= -1
            done = self.passes >= 2
            return self.board.copy(), done

        self.passes = 0
        row, col = move
        board_before = self.board.copy()

        # ── place stone ───────────────────────────────────────────────────────
        self.board[row, col] = self.current_player
        opponent = -self.current_player

        # ── capture opponent groups with 0 liberties ──────────────────────────
        for nr, nc in self.get_neighbors(row, col):
            if self.board[nr, nc] == opponent:
                if len(self.get_liberties(nr, nc)) == 0:
                    captured_group = self.get_group(nr, nc)
                    for r, c in captured_group:
                        self.board[r, c] = 0
                    self.captured[self.current_player] += len(captured_group)

        # ── suicide check ─────────────────────────────────────────────────────
        if len(self.get_liberties(row, col)) == 0:
            self.board = board_before
            raise ValueError(f"Illegal move (suicide): {move}")

        # ── ko check: new board cannot equal state before opponent's last move ─
        if self.prev_board is not None and np.array_equal(self.board, self.prev_board):
            self.board = board_before
            raise ValueError(f"Illegal move (ko): {move}")

        self.prev_board = board_before
        self.current_player *= -1
        return self.board.copy(), False

    def get_legal_moves(self):
        """Return list of legal moves including 'pass'."""
        legal = []
        opponent = -self.current_player

        for r in range(self.size):
            for c in range(self.size):
                if self.board[r, c] != 0:
                    continue

                # temporarily place stone
                self.board[r, c] = self.current_player

                # capture any opponent groups with 0 liberties
                captured = []
                for nr, nc in self.get_neighbors(r, c):
                    if self.board[nr, nc] == opponent:
                        if len(self.get_liberties(nr, nc)) == 0:
                            group = self.get_group(nr, nc)
                            captured.extend(group)
                            for gr, gc in group:
                                self.board[gr, gc] = 0

                # check suicide
                suicide = len(self.get_liberties(r, c)) == 0

                # check ko
                ko = (self.prev_board is not None and
                      np.array_equal(self.board, self.prev_board))

                # undo temporary placement
                self.board[r, c] = 0
                for gr, gc in captured:
                    self.board[gr, gc] = opponent

                if not suicide and not ko:
                    legal.append((r, c))

        legal.append('pass')
        return legal

    def score(self):
        """
        Count territory using flood fill on empty regions.
        Returns (black_score, white_score).
        """
        visited = set()
        black_score = self.captured[1]
        white_score = self.captured[-1]

        for r in range(self.size):
            for c in range(self.size):
                if self.board[r, c] != 0 or (r, c) in visited:
                    continue

                # flood fill this empty region
                region = set()
                queue = [(r, c)]
                borders = set()

                while queue:
                    pr, pc = queue.pop()
                    if (pr, pc) in region:
                        continue
                    region.add((pr, pc))
                    for nr, nc in self.get_neighbors(pr, pc):
                        if self.board[nr, nc] == 0 and (nr, nc) not in region:
                            queue.append((nr, nc))
                        elif self.board[nr, nc] != 0:
                            borders.add(self.board[nr, nc])

                visited.update(region)

                if borders == {1}:           # only black borders
                    black_score += len(region)
                elif borders == {-1}:        # only white borders
                    white_score += len(region)
                # if both border → neutral, add nothing

        return black_score, white_score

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
