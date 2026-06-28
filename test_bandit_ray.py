#!/usr/bin/env python3
"""
Test Bandit-Experts on Ray cluster. 30 runs x 2 domains x 3 personas x 4 algorithms.
Each run is a Ray remote task. ~720 tasks across 300+ CPUs.
"""

import sys
import os
import json
import time

import numpy as np
from scipy import stats

# We need to ship the framework + algorithm code to workers via runtime_env
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMEWORK_DIR = os.path.join(PROJECT_DIR, "framework")
TESTS_DIR = os.path.join(FRAMEWORK_DIR, "Tests")

# Local imports for result processing only
sys.path.insert(0, FRAMEWORK_DIR)
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "algorithms"))

from aall_cluster import connect

import ray


@ray.remote(num_cpus=1)
def run_one(algo_name, domain_name, persona_name, run_id,
            framework_dir, tests_dir, algo_dir):
    """Run a single QDA-VC experiment on a Ray worker."""
    import sys
    import os

    # Set up paths on the worker
    sys.path.insert(0, framework_dir)
    sys.path.insert(0, tests_dir)
    sys.path.insert(0, algo_dir)
    os.chdir(tests_dir)

    # Import everything inside the worker
    from ProblemSpaces.TravelingThief.TTP_ProblemSpace import TTPProblemSpace
    from ProblemSpaces.LogicPuzzles.LogicPuzzleSpace import LogicPuzzleSpace
    from Personas.Exploratory import ExploratoryUser
    from Personas.TwoForwardOneBack import TwoForOneBackUser
    from Personas.Adaptive import AdaptiveUser
    from Algorithms.VCMapElites import VariableConstraintMapElites
    from mvp4_eggroll_lowrank import EGGROLLElites
    from mvp6_evict_restart import EvictRestartElites
    from mvp7_bandit_experts import BanditExpertElites

    algo_map = {
        "Baseline": (VariableConstraintMapElites, {}),
        "EGGROLL": (EGGROLLElites, {}),
        "Evict-Restart": (EvictRestartElites, {}),
        "Bandit-Experts": (BanditExpertElites, {}),
    }
    domain_map = {"TTP": TTPProblemSpace, "LogicPuzzles": LogicPuzzleSpace}
    persona_map = {
        "Exploratory": ExploratoryUser,
        "Cycle": TwoForOneBackUser,
        "Adaptive": AdaptiveUser,
    }

    try:
        algo_class, kwargs = algo_map[algo_name]
        ps = domain_map[domain_name]()
        user = persona_map[persona_name](ps)
        algo = algo_class(ps, 100, 50, 200, 0.7, 0.3, user, 10, **kwargs)
        algo.run()
        m = algo.measure_history
        qd = m.qd_score[-1] if m.qd_score else 0.0
        return {"algo": algo_name, "domain": domain_name, "persona": persona_name,
                "run": run_id, "qd": qd, "host": os.uname().nodename}
    except Exception as e:
        return {"algo": algo_name, "domain": domain_name, "persona": persona_name,
                "run": run_id, "qd": 0.0, "error": str(e),
                "host": os.uname().nodename}


def main():
    n_runs = 30

    algorithms = ["Baseline", "EGGROLL", "Evict-Restart", "Bandit-Experts"]
    domains = ["TTP", "LogicPuzzles"]
    personas = ["Exploratory", "Cycle", "Adaptive"]

    # Connect to cluster
    state, tunnel = connect(namespace="qdavc", verbose=True)
    cpus = ray.cluster_resources().get("CPU", 0)
    print(f"Connected: {cpus:.0f} CPUs")

    # Upload project code to cluster via runtime_env working_dir
    # Workers need: framework/, algorithms/, and the algorithm .py files
    ray_env = {
        "working_dir": PROJECT_DIR,
        "excludes": ["__pycache__", "*.json", "*.pyc", ".git",
                      "framework/.git", "framework/Tests/TTP",
                      "framework/Tests/LodeRunner",
                      "framework/Tests/LogicPuzzles",
                      "framework/Tests/Experiments",
                      "framework/Tests/BigTest"],
    }

    # Submit all tasks
    futures = []
    for algo in algorithms:
        for domain in domains:
            for persona in personas:
                for run_id in range(n_runs):
                    f = run_one.options(runtime_env=ray_env).remote(
                        algo, domain, persona, run_id,
                        "framework", os.path.join("framework", "Tests"),
                        "algorithms")
                    futures.append(f)

    total = len(futures)
    print(f"\nSubmitted {total} tasks")
    t0 = time.time()

    # Collect results
    all_data = {}
    done = 0
    for f in futures:
        result = ray.get(f, timeout=300)
        key = (result["domain"], result["algo"], result["persona"])
        if key not in all_data:
            all_data[key] = []
        all_data[key].append(result["qd"])
        done += 1
        if done % 100 == 0:
            elapsed = time.time() - t0
            print(f"  {done}/{total} ({done*100//total}%) [{elapsed:.0f}s]", flush=True)

    elapsed = time.time() - t0
    print(f"  {done}/{total} (100%) [{elapsed:.0f}s]\n")

    # Results
    for d in domains:
        print(f"--- {d} ---")
        print(f"{'Algorithm':<20} {'Persona':<12} {'Mean':>8} {'Std':>8} {'Med':>8}")
        print("-" * 60)
        for a in algorithms:
            for p in personas:
                qds = all_data.get((d, a, p), [0])
                print(f"{a:<20} {p:<12} {np.mean(qds):>8.1f} "
                      f"{np.std(qds,ddof=1):>8.1f} {np.median(qds):>8.1f}")
        print()

    # Stats
    print("=" * 80)
    print("Bandit-Experts vs each (Mann-Whitney U)")
    print("=" * 80)
    for d in domains:
        print(f"\n--- {d} ---")
        for comp in ["Baseline", "EGGROLL", "Evict-Restart"]:
            for p in personas:
                a = all_data.get((d, "Bandit-Experts", p), [0])
                b = all_data.get((d, comp, p), [0])
                ma, mb = np.mean(a), np.mean(b)
                U, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
                sig = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
                print(f"  Bandit vs {comp:<15} {p:<12} {ma:>8.0f} vs {mb:>8.0f}"
                      f"  p={pval:.4f} {sig}")

    # Grand total
    print("\n" + "=" * 50)
    print("GRAND TOTAL")
    for a in algorithms:
        t = sum(np.mean(all_data.get((d, a, p), [0]))
                for d in domains for p in personas)
        print(f"  {a:<20} {t:>10.1f}")

    with open("bandit_results.json", "w") as f:
        json.dump({f"{d}|{a}|{p}": v for (d, a, p), v in all_data.items()}, f, indent=2)
    print("\nSaved to bandit_results.json")


if __name__ == "__main__":
    main()
