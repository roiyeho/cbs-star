"""Deterministic smoke/regression tests; run python -m unittest discover -s tests."""
import heapq
import itertools
import random
import unittest

from cbs import CBS
from cbs_star import CBSStar
from mapf_algos.odrm_star import ODrMStar
from benchmark_movingai import individual_paths, validate_solution


def grid(w, h):
    vertices = {(x, y) for x in range(w) for y in range(h)}
    return {v: [u for u in sorted(vertices) if sum(abs(a-b) for a,b in zip(v,u)) == 1]
            for v in sorted(vertices)}


def cases():
    """Small connected examples with solvable and unsolvable assignments."""
    yield {'u': ['v'], 'v': ['u']}, {0:'u',1:'v'}, {0:'v',1:'u'}
    yield grid(3,1), {0:(0,0),1:(2,0)}, {0:(2,0),1:(0,0)}
    yield grid(3,1), {0:(0,0),1:(1,0)}, {0:(1,0),1:(2,0)}
    yield grid(2,2), {0:(0,0),1:(1,0),2:(1,1),3:(0,1)}, {0:(1,0),1:(0,0),2:(1,1),3:(0,1)}
    rng = random.Random(77)
    graph = grid(3,2)
    for count in (2, 3):
        for _ in range(10):
            starts = dict(enumerate(rng.sample(list(graph), count)))
            goals = dict(enumerate(rng.sample(list(graph), count)))
            yield graph, starts, goals


def oracle(graph, starts, goals, objective):
    """Dijkstra over tiny joint state spaces (SOC uses a goal-settlement mask)."""
    agents = sorted(starts)
    initial = tuple(starts[a] for a in agents)
    target = tuple(goals[a] for a in agents)
    initial_state = (initial, 0)
    best = {initial_state: 0}
    counter = itertools.count()
    queue = [(0,next(counter),initial_state)]
    full = (1 << len(agents)) - 1
    while queue:
        cost,_,state = heapq.heappop(queue)
        if cost != best[state]:
            continue
        positions, settled = state
        if positions == target and (objective != 'SOC' or settled == full):
            return cost
        successors = []
        if objective == 'SOC':
            # An agent may commit to never moving again at its goal, at zero cost.
            for i,p in enumerate(positions):
                if p == target[i] and not (settled >> i) & 1:
                    successors.append(((positions, settled | (1<<i)),0))
        choices = [[p] if (settled>>i)&1 else [p,*graph[p]] for i,p in enumerate(positions)]
        for new in itertools.product(*choices):
            if len(set(new)) != len(new):
                continue
            if any(new[i]==positions[j] and new[j]==positions[i] for i in range(len(new)) for j in range(i+1,len(new))):
                continue
            if objective == 'SOC':
                increment = len(agents)-settled.bit_count()
            elif objective == 'makespan':
                increment = 1
            else:
                increment = sum(not (p==q==g) for p,q,g in zip(positions,new,target))
            successors.append(((new,settled),increment))
        for nxt,delta in successors:
            value=cost+delta
            if value < best.get(nxt,float('inf')):
                best[nxt]=value
                heapq.heappush(queue,(value,next(counter),nxt))
    return None


class SolverTests(unittest.TestCase):
    def test_cbs_star_joint_oracle(self):
        for i,(graph,starts,goals) in enumerate(cases()):
            for objective in ('sum_of_loss','makespan','SOC'):
                with self.subTest(case=i,objective=objective):
                    expected=oracle(graph,starts,goals,objective)
                    solver=CBSStar(graph,starts,goals,objective=objective,max_runtime_sec=5)
                    solution,info=solver.solve()
                    self.assertNotEqual(info['status'],'timeout')
                    if expected is None:
                        self.assertIsNone(solution)
                        self.assertEqual(info['status'],'no_solution')
                    else:
                        self.assertIsNotNone(solution)
                        validate_solution({'starts':starts,'goals':goals},graph,'CBS*',solution)
                        self.assertEqual(solver.solution_cost(solution),expected)
                        self.assertEqual(info['final_cost'],expected)
                    self.assertLessEqual(info['merges'],len(starts)-1)

    def test_cbs_and_odrm_against_oracle(self):
        for i,(graph,starts,goals) in enumerate(cases()):
            expected=oracle(graph,starts,goals,'sum_of_loss')
            solvers=[('ODrM*',ODrMStar)]
            if expected is not None:  # Standard CBS cannot certify every infeasible instance.
                solvers.append(('CBS',CBS))
            for name,cls in solvers:
                with self.subTest(case=i,solver=name):
                    solver=cls(graph,starts,goals,objective='sum_of_loss',max_runtime_sec=5)
                    solution,info=solver.solve()
                    self.assertNotEqual(info['status'],'timeout')
                    if expected is None:
                        self.assertIsNone(solution)
                        self.assertEqual(info['status'],'no_solution')
                    else:
                        self.assertIsNotNone(solution)
                        self.assertEqual(validate_solution({'starts':starts,'goals':goals},graph,name,solution),expected)
                        self.assertEqual(info['final_cost'],expected)

if __name__=='__main__':
    unittest.main()
