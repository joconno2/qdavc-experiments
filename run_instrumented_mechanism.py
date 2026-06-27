"""
Mechanism instrumentation: log per-generation insertion-success rate, mutation
rate, and archive fill for the entry (Asym-1.2/1.5) on both domains.

Goal: show the success-signal that drives the 1/5th rule stays alive on TTP
(within-bin improvement headroom) but collapses on LogicPuzzles (8-bin archive
saturates), which is why rate adaptation helps on TTP and is inert on LP.

Output: results/mechanism_traces.json
  { "<domain>|<persona>": { "seed": [ {gen, rate, success_rate, num_feasible, changed}, ... ] } }
"""
import sys, os, json, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "framework"))
sys.path.insert(0, os.path.join(HERE, "algorithms"))
RESULTS_DIR = os.path.join(HERE, "results")
# TTP space reads ../ProblemSpaces/.../nextProblem.txt relative to framework/Tests
os.chdir(os.path.join(HERE, "framework", "Tests"))

from ProblemSpaces.TravelingThief.TTP_ProblemSpace import TTPProblemSpace
from ProblemSpaces.LogicPuzzles.LogicPuzzleSpace import LogicPuzzleSpace
from Personas.Exploratory import ExploratoryUser
from Personas.TwoForwardOneBack import TwoForOneBackUser
from Personas.Adaptive import AdaptiveUser
from Personas.Strict import StrictUser
from mvp24_asymmetric_adapt import AsymmetricAdaptElites

PERSONAS = {"Exploratory": ExploratoryUser, "Cycle": TwoForOneBackUser,
            "Adaptive": AdaptiveUser, "Strict": StrictUser}

# official params
N_GENS, POP, MEM, INTERVAL = 300, 200, 500, 50
DOM = {
    "TTP": (TTPProblemSpace, 0.5, 0.1),
    "LogicPuzzles": (LogicPuzzleSpace, 0.7, 0.5),
}


class InstrumentedEntry(AsymmetricAdaptElites):
    """Capture (rate, success_rate, fill, changed) per generation."""
    def set_up(self):
        super().set_up()
        self.trace = []

    def run_one_generation(self, cons_changed):
        # replicate parent but capture the success rate it computes internally
        if cons_changed:
            self.re_shuffle()
        self.infeasible_pop.sort(key=lambda x: x[0], reverse=True)
        new_infeasible = self.infeasible_pop[:self.elitism_num]
        successes = total = 0
        for _ in range(self.population_size // 2):
            c1 = self.select(); c2 = self.select()
            import random
            if random.random() < self.cross_over_rate:
                c1, c2 = self.problem_space.cross_over(c1, c2)
            c1 = self.problem_space.mutate(c1, self.current_rate)
            c2 = self.problem_space.mutate(c2, self.current_rate)
            s1 = self.place_in_bin(c1, new_infeasible)
            s2 = self.place_in_bin(c2, new_infeasible)
            successes += int(s1) + int(s2); total += 2
        sr = successes / total if total else 0.0
        if total > 0:
            if sr > self.target_success:
                self.current_rate = min(self.rate_max, self.current_rate * self.increase_factor)
            else:
                self.current_rate = max(self.rate_min, self.current_rate / self.decrease_factor)
        self.trace.append({"rate": round(self.current_rate, 4),
                           "success_rate": round(sr, 4),
                           "num_feasible": self.num_feasible,
                           "changed": bool(cons_changed)})
        self.infeasible_pop = new_infeasible
        return self.bins


def run_one(domain, persona, seed):
    import random, numpy.random as npr
    random.seed(seed); npr.seed(seed)
    cls, xo, mut = DOM[domain]
    ps = cls()
    user = PERSONAS[persona](ps)
    algo = InstrumentedEntry(ps, N_GENS, POP, MEM, xo, mut, user, INTERVAL,
                             increase_factor=1.2, decrease_factor=1.5)
    algo.run()
    return algo.trace


def main():
    seeds = list(range(3))
    out = {}
    for domain in DOM:
        for persona in ["Cycle", "Exploratory"]:
            key = f"{domain}|{persona}"
            out[key] = {}
            for s in seeds:
                tr = run_one(domain, persona, s)
                out[key][str(s)] = tr
            # quick summary: mean success rate in 2nd half (post warm-up)
            srs = [g["success_rate"] for s in seeds for g in out[key][str(s)][N_GENS//2:]]
            rates = [g["rate"] for s in seeds for g in out[key][str(s)][N_GENS//2:]]
            print(f"{key:26s} late success_rate mean={st.mean(srs):.3f}  late rate mean={st.mean(rates):.3f}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, "mechanism_traces.json"), "w"))
    print("wrote results/mechanism_traces.json")


if __name__ == "__main__":
    main()
