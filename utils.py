def grid_graph(width, height, obstacles=()):
    obstacles = set(obstacles)
    G = {}

    for x in range(width):
        for y in range(height):
            if (x, y) in obstacles:
                continue

            nbrs = []
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in obstacles:
                    nbrs.append((nx, ny))

            G[(x, y)] = nbrs

    return G

def print_solution(solver, solution):
    if solution is None:
        print("No solution")
        return

    print("Solution cost:", solver.solution_cost(solution))
    print("\nMeta-agent paths:")

    for m, path in sorted(solution.items(), key=lambda item: tuple(sorted(item[0]))):
        print(f"  meta-agent {sorted(m)}:")
        for t, q in enumerate(path):
            print(f"    t={t}: {q}")

    T = max(len(path) - 1 for path in solution.values())

    print("\nPer-agent timeline:")
    for a in solver.agents:
        locs = []
        for t in range(T + 1):
            locs.append(solver._loc_agent(solution, solution.keys(), a, t))
        print(f"  agent {a}: {locs}")
