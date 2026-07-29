from cbs_star_with_heuristics import CBSStar
from cbs_with_heuristics import CBS
from utils import grid_graph

# 3x3 grid, but only the middle row is free:
#
# X X X
# A . B
# X X X
#
# Agents 0 and 1 must swap places, but there is no way to pass each other.

obstacles = {
    (0, 0), (1, 0), (2, 0),
    (0, 2), (1, 2), (2, 2),
}

graph = grid_graph(3, 3, obstacles=obstacles)

starts = {
    0: (0, 1),
    1: (2, 1),
}

goals = {
    0: (2, 1),
    1: (0, 1),
}

print("Running CBS-Star")
solver = CBSStar(
    graph,
    starts,
    goals,
    objective="SOC",
    max_runtime_sec=30
)

solution, info = solver.solve(verbose=True)

print("status:", info["status"])
print("CT expansions:", info["ct_expansions"])
print("merges:", info["merges"])
print("solution:", solution)

print("Running CBS")
regular_cbs = CBS(
    graph,
    starts,
    goals,
    objective="SOC",
    max_runtime_sec=30
)

solution, info = regular_cbs.solve(verbose=False)
print("Regular CBS")
print("status:", info["status"])
print("CT expansions:", info["ct_expansions"])
print("low-level calls:", info["low_level_calls"])
print("solution:", solution)