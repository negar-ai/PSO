import numpy as np
from cec2017.functions import all_functions
from pso_LRS import PSO

# ─────────────────────────────────────────────────────────────────
# SETTINGS — change these to adjust the experiment
# ─────────────────────────────────────────────────────────────────
N_RUNS       = 30       # Independent runs per function
N_VAR        = 10    # Dimensions: CEC2017 supports 10, 20, 30, 50, 100
N_PARTICLES  = 30      # Swarm size
MAX_ITER     = 1000      # Iterations per run
VAR_MIN      = -100     # CEC2017 always uses [-100, 100]
VAR_MAX      = 100

# ─────────────────────────────────────────────────────────────────
# WRAPPER
# CEC2017 expects shape (1, D) → returns array of shape (1,)
# Your PSO passes a flat 1D array → we reshape it inside the wrapper
# ─────────────────────────────────────────────────────────────────
def make_cec_func(f):
    def wrapper(x):
        return float(f(x.reshape(1, -1))[0])
    return wrapper


# ─────────────────────────────────────────────────────────────────
# MAIN EXPERIMENT LOOP
# ─────────────────────────────────────────────────────────────────
# Table header
header = f"{'Function':<12} {'Best':>15} {'Worst':>15} {'Mean':>15} {'Std':>15} {'Avg NFE':>10}"
separator = "-" * len(header)

print("=" * len(header))
print("  PSO LRS on CEC 2017 Benchmark Functions")
print(f"  Dimensions={N_VAR} | Particles={N_PARTICLES} | Iterations={MAX_ITER} | Runs={N_RUNS}")
print("=" * len(header))
print(header)
print(separator)

# Store all results for a summary at the end
all_results = []

for idx, raw_func in enumerate(all_functions):
    func_name = f"F{idx + 1}"
    obj_func  = make_cec_func(raw_func)
    run_costs = []

    print(f"  Running {func_name}...", end="\r")  # Live progress indicator

    for run in range(N_RUNS):
        pso = PSO(
            obj_func    = obj_func,
            n_var       = N_VAR,
            var_min     = VAR_MIN,
            var_max     = VAR_MAX,
            n_particles = N_PARTICLES,
            max_iter    = MAX_ITER,
            seed        = run,        # Different seed each run for fair stats
        )
        _, best_cost, nfe = pso.optimize(verbose=False)
        run_costs.append((best_cost, nfe))

    costs = [c for c, _ in run_costs]
    nfes  = [n for _, n in run_costs]

    best  = np.min(costs)
    worst = np.max(costs)
    mean  = np.mean(costs)
    std   = np.std(costs)
    avg_nfe = int(np.mean(nfes))

    all_results.append({
        "name": func_name, "best": best, "worst": worst,
        "mean": mean, "std": std, "avg_nfe": avg_nfe
    })

    print(f"{func_name:<12} {best:>15.4e} {worst:>15.4e} {mean:>15.4e} {std:>15.4e} {avg_nfe:>10}")

# ─────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────
print("=" * len(header))
print("\n  SUMMARY")
print(separator)

all_means = [r["mean"] for r in all_results]
best_func  = all_results[int(np.argmin(all_means))]["name"]
worst_func = all_results[int(np.argmax(all_means))]["name"]

print(f"  Overall best  performing function : {best_func}")
print(f"  Overall worst performing function : {worst_func}")
print(f"  Average mean cost across all functions : {np.mean(all_means):.4e}")
print("=" * len(header))
