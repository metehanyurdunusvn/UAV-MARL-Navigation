import heapq
import math
import time
from collections import deque

# 8-directional movement (matches DQN agent action space)
MOVES_8 = [(0, 1), (0, -1), (1, 0), (-1, 0),
           (1, 1), (-1, -1), (1, -1), (-1, 1)]


class BFS:
    """
    Breadth-First Search on a 2-D grid.

    Guarantees the path with the fewest steps (unweighted).
    Uses 8-directional movement to match the DQN action space.
    Cells with value 1 are treated as obstacles; all other values are traversable.
    """

    def __init__(self, grid, start, target):
        self.grid   = grid
        self.start  = start
        self.target = target
        self.h      = grid.shape[0]
        self.w      = grid.shape[1]

    def _valid(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w and self.grid[r, c] != 1

    def solve(self):
        """
        Returns (path, nodes_explored, elapsed_seconds).
        path is an empty list when no solution exists.
        """
        t0 = time.perf_counter()

        if self.start == self.target:
            return [self.start], 0, 0.0

        queue   = deque([(self.start, [self.start])])
        visited = {self.start}
        nodes   = 0

        while queue:
            (r, c), path = queue.popleft()
            nodes += 1

            for dr, dc in MOVES_8:
                nr, nc = r + dr, c + dc
                if not self._valid(nr, nc):
                    continue
                npos = (nr, nc)
                if npos in visited:
                    continue
                new_path = path + [npos]
                if npos == self.target:
                    return new_path, nodes, time.perf_counter() - t0
                visited.add(npos)
                queue.append((npos, new_path))

        return [], nodes, time.perf_counter() - t0


class AStar:
    """
    A* Search on a 2-D grid with Euclidean distance heuristic.

    Diagonal moves cost √2, cardinal moves cost 1.0.
    Finds the geometrically shortest path, not just fewest steps.
    Cells with value 1 are treated as obstacles.
    """

    def __init__(self, grid, start, target):
        self.grid   = grid
        self.start  = start
        self.target = target
        self.h      = grid.shape[0]
        self.w      = grid.shape[1]

    def _valid(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w and self.grid[r, c] != 1

    def _heuristic(self, r, c):
        return math.sqrt((r - self.target[0]) ** 2 + (c - self.target[1]) ** 2)

    def solve(self):
        """
        Returns (path, nodes_explored, elapsed_seconds).
        path is an empty list when no solution exists.
        """
        t0 = time.perf_counter()

        if self.start == self.target:
            return [self.start], 0, 0.0

        h0   = self._heuristic(*self.start)
        # heap entries: (f, g, row, col, path)
        heap = [(h0, 0.0, self.start[0], self.start[1], [self.start])]
        best_g = {self.start: 0.0}
        nodes  = 0

        while heap:
            f, g, r, c, path = heapq.heappop(heap)
            nodes += 1

            if (r, c) == self.target:
                return path, nodes, time.perf_counter() - t0

            for dr, dc in MOVES_8:
                nr, nc = r + dr, c + dc
                if not self._valid(nr, nc):
                    continue
                step_cost = math.sqrt(2) if (dr != 0 and dc != 0) else 1.0
                ng   = g + step_cost
                npos = (nr, nc)
                if ng >= best_g.get(npos, float('inf')):
                    continue
                best_g[npos] = ng
                nf = ng + self._heuristic(nr, nc)
                heapq.heappush(heap, (nf, ng, nr, nc, path + [npos]))

        return [], nodes, time.perf_counter() - t0
