from random import seed
import numpy as np


class PSO:
    def __init__(
        self,
        obj_func, # the function to minimize, takes a vector input and returns a scalar cost (Objective / fitness function)
        n_particles=30, # Swarm size, number of particles
        n_var=30, # Search space dimensions
        var_min=-10, # Minimum variable bound (Search space bounds)
        var_max=10, # Maximum variable bound (Search space bounds)
        max_iter=250, # Maximum number of iterations
        w_max=0.9, # Initial (max) inertia weight
        w_min=0.4, # Final (min) inertia weight
        c1=1.5, # Personal learning coefficient (Cognitive coefficient)
        c2=1.5, # Social learning coefficient   (Social coefficient)
        constraint_func=None, # Constraints
        penalty_factor=1e6, # Penalty method
        seed = None,

    ):
        if seed is not None:
            np.random.seed(seed)
        self.obj_func = obj_func  # Objective function to minimize
        self.n_particles = n_particles  # Number of particles
        self.n_var = n_var  # Number of variables
        self.var_min = var_min  # Minimum variable bound
        self.var_max = var_max  # Maximum variable bound
        self.max_iter = max_iter  # Maximum number of iterations
        self.w_max = w_max  # Initial (max) inertia weight
        self.w_min = w_min  # Final (min) inertia weight
        self.c1 = c1  # Personal learning coefficient
        self.c2 = c2  # Social learning coefficient
        self.constraint_func = constraint_func  # Returns list of constraint violations (>0 means violated)
        self.penalty_factor = penalty_factor  # Penalty multiplier for constraint violations
        self.v_max = 0.2 * (var_max - var_min) # Velocity Limits
        # newly added
        self.lrs = np.zeros(n_particles)


        # Initialization
        self.position = np.random.uniform(var_min, var_max, (n_particles, n_var)) # size (n_particles, n_var)
        self.velocity = np.zeros((n_particles, n_var)) # set initial velocity to zero
        self.personal_best_position = np.copy(self.position)
        self.personal_best_cost = np.full(n_particles, np.inf) # Output: [inf inf ... inf inf inf] (size n_particles)
        self.global_best_position = np.zeros(n_var) # Output: [0. 0. 0. ... 0. 0. 0.] (size n_var)
        self.nfe = 0 # counts how many times the objective function has been evaluated
        self.global_best_cost = np.inf # Output: inf (scalar)
        # newly added
        self.leader_position = np.copy(self.global_best_position) # new: trusted leader for velocity updates
        self.success_count = np.zeros(n_particles)
        self.last_improvement_magnitude = np.zeros(n_particles)
        self.last_improvement_iter = np.full(n_particles, -1)

    def __evaluate_fitness(self, x):
        """Evaluates fitness with optional penalty for constraint violations."""
        self.nfe += 1
        cost = self.obj_func(x)
        if self.constraint_func is not None:
            # Values > 0 mean violated, <= 0 mean satisfied
            violations = self.constraint_func(x)
            penalty = sum(max(0, v) for v in violations)
            cost += self.penalty_factor * penalty
        return cost

    def __inertia_weight(self, iter):
        """Linear decreasing inertia weight strategy."""
        return self.w_max - (self.w_max - self.w_min) * (iter / self.max_iter)

    # --- New: compute Leadership Reliability Score function ---
    def __compute_lrs(self, iter):
        """Combines success rate, magnitude, and recency into one LRS score per particle."""
        # 1. Success rate: fraction of iterations where this particle has improved
        success_rate = self.success_count / (iter + 1) # Avoid division by zero
        # 2. Recency: exponential decay since last improvement
        tau = 0.1 * self.max_iter
        staleness = iter - self.last_improvement_iter
        recency_score = np.exp(-staleness / tau)
        # 3. Magnitude: normalize relative to the largest magnitude seen this iteration
        max_mag = np.max(self.last_improvement_magnitude)
        if max_mag > 0:
            magnitude_score = self.last_improvement_magnitude / max_mag
        else:
            magnitude_score = np.zeros(self.n_particles)
        # weighted combination ( weights sum to 1)
        a, b, c = 0.4, 0.3, 0.3
        lrs = a * success_rate + b * recency_score + c * magnitude_score
        return lrs

    def optimize(self, verbose=True):
        """Main PSO loop. Returns best position and best cost."""
        for iter in range(self.max_iter):
            w = self.__inertia_weight(iter)  # Update inertia weight each iteration

            # Evaluate and update personal bests
            for i in range(self.n_particles):
                cost = self.__evaluate_fitness(self.position[i])
                if cost < self.personal_best_cost[i]:
                    # --- New: record the improvement before overwriting personal_best_cost ---
                    old_cost = self.personal_best_cost[i]
                    if np.isfinite(old_cost):
                        self.last_improvement_magnitude[i] = old_cost - cost
                    else:
                        self.last_improvement_magnitude[i] = 0.0 # first-ever improvement: no baseline yet
                    # self.last_improvement_magnitude[i] = self.personal_best_cost[i] - cost
                    self.success_count[i] += 1
                    self.last_improvement_iter[i] = iter

                    self.personal_best_cost[i] = cost
                    self.personal_best_position[i] = np.copy(self.position[i])
                    # --- New: compute this iteration's LRS scores ---
                    self.lrs = self.__compute_lrs(iter)
                    # --- New: select the trusted leader (quality + reliability) ---
                    min_cost = np.min(self.personal_best_cost)
                    max_cost = np.max(self.personal_best_cost)
                    finite_costs = self.personal_best_cost[np.isfinite(self.personal_best_cost)]

                    if len(finite_costs) == 0:
                        quality = np.zeros(self.n_particles)
                    else:
                        min_cost = finite_costs.min()
                        max_cost = finite_costs.max()

                        quality = np.zeros(self.n_particles)

                        if max_cost > min_cost:
                            quality[np.isfinite(self.personal_best_cost)] = (
                                max_cost - finite_costs
                            ) / (max_cost - min_cost)
                        else:
                            quality[np.isfinite(self.personal_best_cost)] = 1.0
                    alpha = 0.5
                    leader_score = alpha * quality + (1 - alpha) * self.lrs
                    leader_idx = np.argmax(leader_score)
                    self.leader_position = np.copy(self.personal_best_position[leader_idx])

            # Update global best
            current_best_cost = np.min(self.personal_best_cost)
            idx = np.argmin(self.personal_best_cost)
            if current_best_cost < self.global_best_cost:
                self.global_best_cost = current_best_cost
                self.global_best_position = np.copy(self.personal_best_position[idx])

            # Update velocity and position
            for i in range(self.n_particles):
                r1 = np.random.rand(self.n_var)
                r2 = np.random.rand(self.n_var)
                self.velocity[i] = (
                    w * self.velocity[i]
                    + self.c1 * r1 * (self.personal_best_position[i] - self.position[i])
                    + self.c2 * r2 * (self.leader_position - self.position[i]) # New : change global_best_position to leader_position
                )
                self.velocity[i] = np.clip(
                    self.velocity[i],
                    -self.v_max,
                    self.v_max
                )  # Clamp velocity to limits
                self.position[i] += self.velocity[i]

                # Clamp position to bounds
                self.position[i] = np.clip(self.position[i], self.var_min, self.var_max)

            if verbose:
                print(f"Iteration {iter + 1}: Best Cost = {self.global_best_cost:.6f}")
                print(f"Iteration {iter + 1}: LRS = {self.lrs}")


        return self.global_best_position, self.global_best_cost, self.nfe

    # print(f"Success counts: {PSO.success_count}")
    # print(f"Last improvement magnitudes: {PSO.last_improvement_magnitude}")
    # print(f"Last improvement iterations: {PSO.last_improvement_iter}")
if __name__ == "__main__":
    # ─────────────────────────────────────────────
    # Problem 1: Linear objective with constraints
    # Minimize: f(x1, x2) = 2*x1 + 3*x2
    # Subject to:
    #   x1 + x2 >= 4      → -(x1+x2-4) <= 0
    #   x1 - x2 <= 2      → x1-x2-2 <= 0
    #   x1, x2 in [0, 10]
    # Analytical optimum: x1=3, x2=1 → f=9
    # ─────────────────────────────────────────────

    n_runs = 30
    results = []

    # for run in range(n_runs):
    #     pso = PSO(...)
    #     best_pos, best_cost = pso.optimize(verbose=False)
    #     results.append(best_cost)

    def linear_obj(x):
        return 2 * x[0] + 3 * x[1]


    def linear_constraints(x):
        return [
            -(x[0] + x[1] - 4),  # x1 + x2 >= 4  →  violation if x1+x2 < 4
            x[0] - x[1] - 2,  # x1 - x2 <= 2  →  violation if x1-x2 > 2
        ]

    print("=" * 50)
    print("Problem 1: Linear Optimization")
    print("=" * 50)
    for run in range(n_runs):
        pso_linear = PSO(
            obj_func=linear_obj,
            n_var=2,
            var_min=0,
            var_max=10,
            max_iter=200,
            n_particles=30,
            constraint_func=linear_constraints,
            seed=run
            )
        best_pos, best_cost, nfe = pso_linear.optimize(verbose=False)
        # print(pso_linear.success_count)
        # print(pso_linear.last_improvement_magnitude)
        # print(pso_linear.last_improvement_iter)
        results.append(best_cost)
    print("Mean:", np.mean(results))
    print("Std :", np.std(results))
    print("Best:", np.min(results))
    print("Worst:", np.max(results))


    print(f"Best Position : x1={best_pos[0]:.6f}, x2={best_pos[1]:.6f}")
    print(f"Best Cost : {best_cost:.6f}")


    # ─────────────────────────────────────────────
    # Problem 2: Non-linear objective with constraints
    # Minimize: f(x,y) = (1-x)^2 + 100*(y - x^2)^2  (Rosenbrock)
    # Subject to:
    #   x^2 + y^2 <= 2    →  x^2+y^2-2 <= 0
    #   x + y >= 0        →  -(x+y) <= 0
    #   x, y in [-1.5, 1.5]
    # Analytical optimum: x=1, y=1 → f=0
    # ─────────────────────────────────────────────
    def nonlinear_obj(x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


    def nonlinear_constraints(x):
        return [
            x[0] ** 2 + x[1] ** 2 - 2,  # x^2 + y^2 <= 2
            -(x[0] + x[1]),  # x + y >= 0
        ]



    print("\n" + "=" * 50)
    print("Problem 2: Non-linear Optimization (Rosenbrock)")
    print("=" * 50)
    pso_nonlinear = PSO(
        obj_func=nonlinear_obj,
        n_var=2,
        var_min=-1.5,
        var_max=1.5,
        max_iter=400,
        n_particles=50,
        constraint_func=nonlinear_constraints,
    )
    best_pos, best_cost, nfe = pso_nonlinear.optimize(verbose=False)
    print(f"Best Position : x={best_pos[0]:.6f}, y={best_pos[1]:.6f}")
    print(f"Best Cost  : {best_cost:.6f}")
    print(f"Number of Function Evaluations: {nfe}")