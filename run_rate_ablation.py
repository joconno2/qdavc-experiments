"""
Rate-response-to-change ablation (implicit vs explicit), controlled TTP instances.

Matrix:
  algos    : Shuffling, Asym(entry/NoReset), Reset, Boost, Sym
  domains  : TTP x 6 fixed instances + LogicPuzzles
  personas : Exploratory, Cycle, Adaptive, Strict
  seeds    : TTP 200, LP 100 (LP is ~20x slower and shows no rate effect)

Output: results/rate_ablation.json
  { "<domain>|<algo>|<persona>": [qd_per_seed...] }   # domain includes instance tag, e.g. TTP:n50_uncorr

Resumable: skips cells already present at full length. Atomic write-then-rename.
Run:  python run_rate_ablation.py --procs 60
"""
import sys, os, json, argparse, random, tempfile
import numpy.random as npr
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "framework"))
sys.path.insert(0, os.path.join(HERE, "algorithms"))
RESULTS = os.path.join(HERE, "results")
TESTS = os.path.join(HERE, "framework", "Tests")

N_GENS, POP, MEM, INTERVAL = 300, 200, 500, 50
TTP_INSTANCES = ["n50_bounded_strongly", "n50_uncorr_similar", "n50_uncorr",
                 "n150_strongly_bounded", "n150_uncorr_similar", "n150_uncorr"]
ALGOS = ["Shuffling", "Asym", "Reset", "Boost", "Sym"]
PERSONAS = ["Exploratory", "Cycle", "Adaptive", "Strict"]


def build_ps(domain, instance):
    os.chdir(TESTS)
    if domain == "TTP":
        import ProblemSpaces.TravelingThief.TTP_ProblemSpace as ttp
        ps = ttp.TTPProblemSpace.__new__(ttp.TTPProblemSpace)  # skip __init__ -> no rotating-file race
        path = "../ProblemSpaces/TravelingThief/%s.ttp" % instance
        ps.params, ps.nodes, ps.items = ttp.read_file(path)
        return ps, 0.5, 0.1
    else:
        from ProblemSpaces.LogicPuzzles.LogicPuzzleSpace import LogicPuzzleSpace
        return LogicPuzzleSpace(), 0.7, 0.5


def build_algo(name, ps, xo, mut, user):
    from Algorithms.Shuffling import Shuffling
    from mvp24_asymmetric_adapt import AsymmetricAdaptElites
    from mvp22_ultimate_hybrid import UltimateHybridElites
    from rate_policy_baselines import ResetOnChangeElites, BoostOnChangeElites
    a = dict(number_generations=N_GENS, population_size=POP, max_memory=MEM,
             cross_over_rate=xo, mutation_rate=mut, user=user, update_interval=INTERVAL)
    if name == "Shuffling":
        return Shuffling(ps, **a)
    if name == "Sym":
        return UltimateHybridElites(ps, **a)
    if name == "Asym":
        return AsymmetricAdaptElites(ps, increase_factor=1.2, decrease_factor=1.5, **a)
    if name == "Reset":
        return ResetOnChangeElites(ps, increase_factor=1.2, decrease_factor=1.5, **a)
    if name == "Boost":
        return BoostOnChangeElites(ps, increase_factor=1.2, decrease_factor=1.5, **a)
    if name.startswith("Fixed-"):
        rate = float(name.split("-")[1])
        a["mutation_rate"] = rate
        return UltimateHybridElites(ps, use_adaptive_rate=False, **a)
    raise ValueError(name)


def worker(task):
    domain, instance, algo_name, persona, seed = task
    import contextlib, io
    random.seed(seed); npr.seed(seed)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ps, xo, mut = build_ps(domain, instance)
            from Personas.Exploratory import ExploratoryUser
            from Personas.TwoForwardOneBack import TwoForOneBackUser
            from Personas.Adaptive import AdaptiveUser
            from Personas.Strict import StrictUser
            pm = {"Exploratory": ExploratoryUser, "Cycle": TwoForOneBackUser,
                  "Adaptive": AdaptiveUser, "Strict": StrictUser}
            user = pm[persona](ps)
            algo = build_algo(algo_name, ps, xo, mut, user)
            algo.run()
            qd = algo.measure_history.qd_score[-1] if algo.measure_history.qd_score else 0.0
    except Exception as e:
        return (domain, instance, algo_name, persona, seed, None, repr(e))
    return (domain, instance, algo_name, persona, seed, qd, None)


def key(domain, instance, algo, persona):
    dtag = "%s:%s" % (domain, instance) if domain == "TTP" else domain
    return "%s|%s|%s" % (dtag, algo, persona)


def main():
    global N_GENS, ALGOS, TTP_INSTANCES, PERSONAS
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=60)
    ap.add_argument("--ttp-seeds", type=int, default=200)
    ap.add_argument("--lp-seeds", type=int, default=100)
    ap.add_argument("--gens", type=int, default=N_GENS)       # smoke: lower it
    ap.add_argument("--algos", default=",".join(ALGOS))
    ap.add_argument("--instances", default=",".join(TTP_INSTANCES))
    ap.add_argument("--personas", default=",".join(PERSONAS))
    ap.add_argument("--domains", default="TTP,LogicPuzzles")
    ap.add_argument("--out", default=os.path.join(RESULTS, "rate_ablation.json"))
    args = ap.parse_args()

    N_GENS = args.gens
    ALGOS = args.algos.split(",")
    TTP_INSTANCES = args.instances.split(",")
    PERSONAS = args.personas.split(",")
    domains = args.domains.split(",")

    os.makedirs(RESULTS, exist_ok=True)
    # acc[key] = {seed: qd}; seed-indexed so completion order and resume are safe
    acc = {}
    if os.path.exists(args.out):
        for k, lst in json.load(open(args.out)).items():
            acc[k] = {i: v for i, v in enumerate(lst) if v is not None}

    cells = []
    for algo in ALGOS:
        for persona in PERSONAS:
            if "TTP" in domains:
                for inst in TTP_INSTANCES:
                    cells.append(("TTP", inst, algo, persona, args.ttp_seeds))
            if "LogicPuzzles" in domains:
                cells.append(("LogicPuzzles", None, algo, persona, args.lp_seeds))
    tasks = []
    for domain, inst, algo, persona, nseeds in cells:
        have = acc.get(key(domain, inst, algo, persona), {})
        for s in range(nseeds):
            if s not in have:
                tasks.append((domain, inst, algo, persona, s))

    print("cells=%d  pending_tasks=%d  procs=%d" % (len(cells), len(tasks), args.procs), flush=True)
    if not tasks:
        print("nothing to do"); return

    done = errors = 0
    with ProcessPoolExecutor(max_workers=args.procs) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            domain, instance, algo_name, persona, seed, qd, err = fut.result()
            done += 1
            if err:
                errors += 1
                if errors <= 10:
                    print("ERR %s/%s/%s/%s s%d: %s" % (domain, instance, algo_name, persona, seed, err), flush=True)
                continue
            acc.setdefault(key(domain, instance, algo_name, persona), {})[seed] = qd
            if done % 500 == 0:
                _flush(acc, args.out)
                print("  %d/%d done (%d err)" % (done, len(tasks), errors), flush=True)
    _flush(acc, args.out)
    print("FINISHED %d tasks, %d errors -> %s" % (done, errors, args.out), flush=True)


def _flush(acc, out):
    data = {}
    for k, sd in acc.items():
        n = max(sd) + 1 if sd else 0
        data[k] = [sd.get(i) for i in range(n)]
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.replace(tmp, out)


if __name__ == "__main__":
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass
    main()
