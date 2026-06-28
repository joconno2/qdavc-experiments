#!/usr/bin/env python3
"""Test Bandit-Experts against EGGROLL, Evict-Restart, and baseline. 30 runs, 2 domains, parallel."""

import sys, os, json
from multiprocessing import Pool, cpu_count
import numpy as np
from scipy import stats

framework_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework")
tests_dir = os.path.join(framework_dir, "Tests")
sys.path.insert(0, framework_dir)
sys.path.insert(0, tests_dir)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "algorithms"))
os.chdir(tests_dir)

from ProblemSpaces.TravelingThief.TTP_ProblemSpace import TTPProblemSpace
from ProblemSpaces.LogicPuzzles.LogicPuzzleSpace import LogicPuzzleSpace
from Personas.Exploratory import ExploratoryUser
from Personas.TwoForwardOneBack import TwoForOneBackUser
from Personas.Adaptive import AdaptiveUser
from Algorithms.VCMapElites import VariableConstraintMapElites
from mvp4_eggroll_lowrank import EGGROLLElites
from mvp6_evict_restart import EvictRestartElites
from mvp7_bandit_experts import BanditExpertElites


def _run_one(args):
    algo_cls_name, domain_name, persona_name, run_id, kwargs = args
    os.chdir(tests_dir)

    algo_map = {
        "VariableConstraintMapElites": VariableConstraintMapElites,
        "EGGROLLElites": EGGROLLElites,
        "EvictRestartElites": EvictRestartElites,
        "BanditExpertElites": BanditExpertElites,
    }
    domain_map = {"TTP": TTPProblemSpace, "LogicPuzzles": LogicPuzzleSpace}
    persona_map = {
        "Exploratory": ExploratoryUser,
        "Cycle": TwoForOneBackUser,
        "Adaptive": AdaptiveUser,
    }

    try:
        ps = domain_map[domain_name]()
        user = persona_map[persona_name](ps)
        algo = algo_map[algo_cls_name](ps, 100, 50, 200, 0.7, 0.3, user, 10, **kwargs)
        algo.run()
        m = algo.measure_history
        return (algo_cls_name, domain_name, persona_name, run_id,
                m.qd_score[-1] if m.qd_score else 0.0)
    except Exception:
        return (algo_cls_name, domain_name, persona_name, run_id, 0.0)


def main():
    n_runs = 30
    n_workers = min(cpu_count(), 8)

    algorithms = [
        ("Baseline", "VariableConstraintMapElites", {}),
        ("EGGROLL", "EGGROLLElites", {}),
        ("Evict-Restart", "EvictRestartElites", {}),
        ("Bandit-Experts", "BanditExpertElites", {}),
    ]
    domains = ["TTP", "LogicPuzzles"]
    personas = ["Exploratory", "Cycle", "Adaptive"]

    tasks = []
    for aname, acls, akw in algorithms:
        for d in domains:
            for p in personas:
                for r in range(n_runs):
                    tasks.append((acls, d, p, r, akw))

    total = len(tasks)
    print(f"Bandit-Experts Test | {n_runs} runs | {len(domains)} domains | {n_workers} workers")
    print(f"Total tasks: {total}")
    print("=" * 70)

    # Name mapping for output
    cls_to_name = {v: k for k, v, _ in algorithms}

    all_data = {}
    done = 0
    with Pool(n_workers) as pool:
        for result in pool.imap_unordered(_run_one, tasks):
            acls, d, p, r, qd = result
            aname = cls_to_name[acls]
            key = (d, aname, p)
            if key not in all_data:
                all_data[key] = []
            all_data[key].append(qd)
            done += 1
            if done % (n_workers * 10) == 0:
                print(f"  {done}/{total} ({done*100//total}%)", flush=True)

    print(f"  {done}/{total} (100%)\n")

    # Results
    for d in domains:
        print(f"--- {d} ---")
        print(f"{'Algorithm':<20} {'Persona':<12} {'Mean':>8} {'Std':>8} {'Med':>8}")
        print("-" * 60)
        for aname, _, _ in algorithms:
            for p in personas:
                qds = all_data.get((d, aname, p), [0])
                print(f"{aname:<20} {p:<12} {np.mean(qds):>8.1f} {np.std(qds,ddof=1):>8.1f} {np.median(qds):>8.1f}")
        print()

    # Stats: Bandit vs each
    print("=" * 80)
    print("Bandit-Experts vs each (Mann-Whitney U)")
    print("=" * 80)
    for d in domains:
        print(f"\n--- {d} ---")
        for comp in ["Baseline", "EGGROLL", "Evict-Restart"]:
            for p in personas:
                a = all_data[(d, "Bandit-Experts", p)]
                b = all_data[(d, comp, p)]
                ma, mb = np.mean(a), np.mean(b)
                U, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
                sig = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
                print(f"  Bandit vs {comp:<15} {p:<12} {ma:>8.0f} vs {mb:>8.0f}  p={pval:.4f} {sig}")

    # Grand total
    print("\n" + "=" * 50)
    print("GRAND TOTAL")
    for aname, _, _ in algorithms:
        t = sum(np.mean(all_data.get((d, aname, p), [0])) for d in domains for p in personas)
        print(f"  {aname:<20} {t:>10.1f}")

    with open("bandit_results.json", "w") as f:
        json.dump({f"{d}|{a}|{p}": v for (d, a, p), v in all_data.items()}, f, indent=2)
    print("\nSaved to bandit_results.json")


if __name__ == "__main__":
    main()
