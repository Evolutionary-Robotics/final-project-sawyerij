import numpy as np
import matplotlib.pyplot as plt
import time


class Microbial():
    def __init__(self, popsize, fitness_function, genesize, demesize, recomb_prob, mutatprob, tournaments):
        self.popsize = popsize
        self.ff = fitness_function
        self.genesize = genesize
        self.mutatprob = mutatprob
        self.tournaments = tournaments
        self.recomb_prob = recomb_prob
        self.generations = int(tournaments / popsize)
        self.pop = np.random.rand(popsize, genesize) * 2 - 1
        self.fitness = np.zeros(self.popsize)
        self.demesize = demesize

        # variables to keep track of progress over time
        self.fitness_history = np.zeros((self.generations, self.popsize))
        self.best_history = np.zeros(self.generations)
        self.avg_history = np.zeros(self.generations)

        self.gen = 0
        self.best_final = None

    def showFitness(self):
        plt.plot(self.best_history)
        plt.plot(self.avg_history)
        plt.xlabel("Generations")
        plt.ylabel("Fitness")
        plt.title("Best and average fitness")
        plt.show()
        return self.best_history

    def fit_stats(self):
        bestind = self.pop[np.argmax(self.fitness)]
        bestfit = np.max(self.fitness)
        avgfit = np.mean(self.fitness)
        self.avg_history[self.gen] = avgfit
        self.best_history[self.gen] = bestfit
        return avgfit, bestfit, bestind

    def run(self):
        # start looping through the number of generations
        print("----- Beginning Run -----")
        for g in range(self.generations):
            start_time = time.time()
            bestfit_overall = 0.0
            self.gen = g
            for idx, ind in enumerate(self.pop):
                fit = self.ff(ind)
                self.fitness[idx] = fit
            self.fitness_history[g] = self.fitness
            self.fit_stats()

            for i in range(1, self.popsize):
                bestfit = -1
                winner = -1
                loser = -1
                a = np.random.randint(0, self.popsize - 1)
                b = np.random.randint(a - self.demesize, a + self.demesize - 1) % self.popsize
                while b == a:
                    b = np.random.randint(0, self.popsize)

                fit_a = self.fitness[a]
                fit_b = self.fitness[b]

                if fit_a > fit_b:
                    winner = a
                    loser = b
                    bestfit = fit_a
                else:
                    winner = b
                    loser = a
                    bestfit = fit_b

                if bestfit > bestfit_overall:
                    bestfit_overall = bestfit

                for i in range(self.genesize):
                    if np.random.random() < self.recomb_prob:
                        self.pop[loser][i] = self.pop[winner][i]

                self.pop[loser] += np.random.normal(0.0, self.mutatprob, size=self.genesize)
                self.pop[loser] = np.clip(self.pop[loser], -1, 1)

            best_idx = np.argmax(self.fitness)
            self.best_final = self.pop[best_idx].copy()

            self.best_history[g] = bestfit_overall
            end_time = time.time()
            print(f"Generation [{g + 1}/{self.generations}]: best fit={bestfit_overall} avg fit={np.mean(self.fitness)} Time elapsed: {end_time - start_time}")


class ParallelHillClimber():
    def __init__(self, popsize, fitness_function, genesize, mutatprob, generations):
        self.popsize = popsize
        self.ff = fitness_function          # pointer to fitness function
        self.genesize = genesize            # How many genes does each genotype have?
        self.mutatprob = mutatprob          # how big do we want each step to be?
        self.generations = generations      # how many steps do we want the hill climber to take

        # initialize the climber at random
        self.pop = np.random.rand(popsize, genesize) * 2 - 1
        # calculate their fitness
        self.fitness = self.ff(self.pop)

        # variables to keep track of progress over time
        self.best_final = []
        self.fitness_history = np.zeros((generations, popsize))
        self.fitness_history[0] = self.fitness

    # method that runs the search
    def run(self):
        # start looping through the number of generations
        for i in range(1, self.generations):
            # create an offspring
            new_pop = self.pop + np.random.normal(0.0, self.mutatprob, size=(self.popsize, self.genesize))
            new_pop = np.clip(new_pop, -1, 1)
            new_fitness = self.ff(new_pop)

            for j in range(self.popsize):
                if new_fitness[j] >= self.fitness[j]:
                    self.pop[j] = new_pop[j]
                    self.fitness[j] = new_fitness[j]

            best_idx = np.argmax(self.fitness)
            self.best_final = self.pop[best_idx].copy()

            self.fitness_history[i] = self.fitness


class HillClimber():
    def __init__(self, fitness_function, genesize, mutatprob, generations):
        self.ff = fitness_function          # pointer to fitness function
        self.genesize = genesize            # How many genes does each genotype have?
        self.mutatprob = mutatprob          # how big do we want each step to be?
        self.generations = generations      # how many steps do we want the hill climber to take

        # initialize the climber at random
        self.ind = np.random.rand(genesize) * 2 - 1
        # calculate their fitness
        self.fitness = fitness_function(self.ind)

        # variables to keep track of progress over time
        self.fitness_history = np.zeros(generations)
        self.fitness_history[0] = self.fitness

    # method that runs the search
    def run(self):
        # start looping through the number of generations
        for i in range(1, self.generations):
            # create an offspring
            new_ind = self.ind + np.random.normal(0.0, self.mutatprob, size=self.genesize)
            new_ind = np.clip(new_ind, -1, 1)
            new_fitness = self.ff(new_ind)
            if new_fitness >= self.fitness:
                self.ind = new_ind
                self.fitness = new_fitness

            self.fitness_history[i] = self.fitness
