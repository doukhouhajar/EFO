import numpy as np


class Particle:
    def __init__(self, dim, bounds):
        self.position = np.random.uniform(bounds[:, 0], bounds[:, 1])
        self.best_position = self.position.copy()
        self.fitness = -np.inf
        self.best_fitness = -np.inf


class EFO:
    def __init__(self, objective_func, bounds, num_particles=10, max_iter=30):
        self.objective_func = objective_func
        self.bounds = np.array(bounds)
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.particles = [Particle(len(bounds), self.bounds) for _ in range(num_particles)]
        self.global_best_position = None
        self.global_best_fitness = -np.inf
        self.fitness_history = []
        self.alpha = 1.0  # force électrostatique initiale

    def optimize(self):
        for iteration in range(self.max_iter):
            iteration_scores = []

            # Évaluer chaque particule
            for particle in self.particles:
                score = self.objective_func(particle.position)
                particle.fitness = score
                iteration_scores.append(score)

                if score > particle.best_fitness:
                    particle.best_fitness = score
                    particle.best_position = particle.position.copy()

                if score > self.global_best_fitness:
                    self.global_best_fitness = score
                    self.global_best_position = particle.position.copy()

            # HMM smoothing sur score global
            self.fitness_history.append(self.global_best_fitness)
            smoothed_fitness = hmm_smoothing(self.fitness_history)

            # Logique floue pour adapter alpha
            self.alpha = fuzzy_force_adjustment(self.fitness_history)

            # Mise à jour des positions selon forces
            for i, p1 in enumerate(self.particles):
                net_force = np.zeros_like(p1.position)
                for j, p2 in enumerate(self.particles):
                    if i != j:
                        dist = np.linalg.norm(p1.position - p2.position)
                        if dist > 1e-8:
                            direction = (p2.position - p1.position) / dist
                            force = (p2.fitness - p1.fitness) / dist**2
                            net_force += self.alpha * force * direction

                p1.position += net_force
                p1.position = np.clip(p1.position, self.bounds[:, 0], self.bounds[:, 1])

            print(f"[Itération {iteration+1}] Smoothed Fitness: {smoothed_fitness:.4f} | Alpha: {self.alpha:.2f}")

        return self.global_best_position, self.global_best_fitness




def hmm_smoothing(history, window=3):
    if len(history) < window:
        return history[-1]
    return np.mean(history[-window:])


def fuzzy_force_adjustment(fitness_history):
    if len(fitness_history) < 2:
        return 1.0
    delta = fitness_history[-1] - fitness_history[-2]
    if delta > 0.01:
        return 0.9  # Convergence → réduire la force
    elif delta < -0.01:
        return 1.2  # Divergence → augmenter la force
    else:
        return 1.0  # Stable → pas de changement
