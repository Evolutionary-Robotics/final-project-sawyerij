from braitenberg import Vehicle
import neural_net as nn
import eas
import numpy as np
import sys
from datetime import datetime
from sim_utils import save_run_data, save_many_run_data


class Point2D:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def touching(self, rad, p2):
        dist = np.sqrt((self.x - p2.x)**2 + (self.y - p2.y)**2)
        return dist < rad


GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)

BOX_LEFT = 0
BOX_RIGHT = 200
BOX_TOP = 200
BOX_BOTTOM = 0

BOX_WIDTH = BOX_RIGHT - BOX_LEFT
BOX_HEIGHT = BOX_TOP - BOX_BOTTOM

positions = [
    [
        Point2D(BOX_LEFT + BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT + 3*BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT + BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - 3*BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT + 3*BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - 3*BOX_HEIGHT/4),
    ],
]

angles = [
    np.pi/4,
    -np.pi/4
]


def is_in_bounds(point):
    return (BOX_LEFT <= point.x <= BOX_RIGHT and
            BOX_BOTTOM <= point.y <= BOX_TOP)


def dist(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)


def create_feedforward_controller(genome, units_per_layer):
    controller = nn.fnn(units_per_layer)
    controller.set_weights(genome)
    return controller


def create_ctrnn_controller(genome, ctrnn_size, input_size, output_size):
    controller = nn.ctrnn(ctrnn_size, input_size, output_size)
    controller.setParameters(genome, WeightRange=10.0, BiasRange=10.0,
                             TimeConstMin=0.1, TimeConstMax=5.0)
    controller.initializeState(np.zeros(ctrnn_size))
    return controller


def evaluate_individual(controller, controller_type, duration, dt=float(1/60)):
    vehicle = Vehicle(GREEN, controller, controller_type=controller_type, radius=18)
    box_bounds = (BOX_LEFT, BOX_RIGHT, BOX_TOP, BOX_BOTTOM)

    all_fitnesses = []
    for idx, p in enumerate(positions):
        # Reset for each starting position
        t = 0
        fitness = 0.0
        vehicle.reset_state(p[0].x, p[0].y, angles[0])
        prev_x, prev_y = vehicle.x, vehicle.y

        while t < duration:
            prev_x, prev_y = vehicle.x, vehicle.y
            vehicle.sense(box_bounds)
            vehicle.think(dt)
            vehicle.move(dt)

            speed = np.sqrt(vehicle.dx**2 + vehicle.dy**2)

            # Check bounds
            if is_in_bounds(Point2D(vehicle.x, vehicle.y)):
                in_bounds = True
                # reward movement
                start = p[0]
                end = Point2D(vehicle.x, vehicle.y)

                net_displacement = dist(start, end)
                fitness += 0.2 * net_displacement
            else:
                in_bounds = False

            # reward reaching target speed
            fitness += min(speed / 10.0, 1.0)

            # penalty for leaving bounds
            if not in_bounds:
                fitness -= 5.0

            # slight penalty for being too slow
            if speed < 3:
                fitness -= 0.01

            all_fitnesses.append(fitness)

            t += dt

    return np.mean(all_fitnesses)


def calculate_ctrnn_genome_size(ctrnn_size, input_size, output_size):
    weights = ctrnn_size * ctrnn_size
    sensor_weights = input_size * ctrnn_size
    motor_weights = ctrnn_size * output_size
    biases = ctrnn_size
    time_constants = ctrnn_size

    return weights + sensor_weights + motor_weights + biases + time_constants


def run_simulation_feedforward(duration, units_per_layer, generations=100, popsize=20,
                               demesize=5, recomb_prob=0.5, mutate_prob=0.1, dt=float(1/60)):
    genesize = np.sum(np.multiply(units_per_layer[1:], units_per_layer[:-1])) + np.sum(units_per_layer[1:])

    def wrapped_eval(genome, *_):
        controller = create_feedforward_controller(genome, units_per_layer)
        return evaluate_individual(controller, 'feedforward', duration, dt)

    ea = eas.Microbial(popsize, wrapped_eval, genesize, demesize, recomb_prob, mutate_prob, generations*popsize)
    ea.run()

    return ea


def run_simulation_ctrnn(duration, ctrnn_size, input_size, output_size,
                         generations=100, popsize=20, demesize=5,
                         recomb_prob=0.5, mutate_prob=0.1, dt=float(1/60)):
    genesize = calculate_ctrnn_genome_size(ctrnn_size, input_size, output_size)

    def wrapped_eval(genome, *_):
        controller = create_ctrnn_controller(genome, ctrnn_size, input_size, output_size)
        return evaluate_individual(controller, 'ctrnn', duration, dt)

    ea = eas.Microbial(popsize, wrapped_eval, genesize, demesize, recomb_prob, mutate_prob, generations*popsize)
    ea.run()

    return ea


def t1_feedforward(duration, save_data=True, output_dir='data'):
    units_per_layer = [4, 12, 2]
    ea = run_simulation_feedforward(duration, units_per_layer)

    overall_best_genome = ea.best_final
    overall_best_fitness = ea.best_history[-1] if len(ea.best_history) > 0 else 0.0

    avg_fit = np.mean(ea.avg_history)
    mean_best = np.mean(ea.best_history)

    print("\n" + "="*60)
    print("RESULTS (FEEDFORWARD NN - SINGLE RUN)")
    print("="*60)
    print(f"Generations: {ea.generations}")
    print(f"\nAverage fitness: {avg_fit:.4f}")
    print(f"Mean of best fitness: {mean_best:.4f}")
    print(f"\nFinal best fitness: {overall_best_fitness:.4f}")

    if save_data:
        metadata = save_run_data(
            ea=ea,
            generations=ea.generations,
            popsize=ea.popsize,
            demesize=ea.demesize,
            recomb_prob=ea.recomb_prob,
            mutate_prob=ea.mutatprob,
            units_per_layer=units_per_layer,
            duration=duration,
            overall_best_genome=overall_best_genome,
            overall_best_fitness=overall_best_fitness,
            output_dir=output_dir,
            controller_type='feedforward'
        )

    return ea, overall_best_genome, overall_best_fitness


def t1_ctrnn(duration, ctrnn_size=10, save_data=True, output_dir='data'):
    input_size = 4
    output_size = 2

    ea = run_simulation_ctrnn(duration, ctrnn_size, input_size, output_size)

    overall_best_genome = ea.best_final
    overall_best_fitness = ea.best_history[-1] if len(ea.best_history) > 0 else 0.0

    avg_fit = np.mean(ea.avg_history)
    mean_best = np.mean(ea.best_history)

    print("\n" + "="*60)
    print("RESULTS (CTRNN - SINGLE RUN)")
    print("="*60)
    print(f"CTRNN Size: {ctrnn_size}")
    print(f"Generations: {ea.generations}")
    print(f"\nAverage fitness: {avg_fit:.4f}")
    print(f"Mean of best fitness: {mean_best:.4f}")
    print(f"\nFinal best fitness: {overall_best_fitness:.4f}")

    if save_data:
        metadata = save_run_data(
            ea=ea,
            generations=ea.generations,
            popsize=ea.popsize,
            demesize=ea.demesize,
            recomb_prob=ea.recomb_prob,
            mutate_prob=ea.mutatprob,
            units_per_layer=[input_size, ctrnn_size, output_size],
            duration=duration,
            overall_best_genome=overall_best_genome,
            overall_best_fitness=overall_best_fitness,
            output_dir=output_dir,
            controller_type='ctrnn',
            ctrnn_size=ctrnn_size
        )

    return ea, overall_best_genome, overall_best_fitness


def t1m_feedforward(duration, save_data=True, runs=5, generations=20, popsize=20,
                    demesize=15, recomb_prob=0.5, mutate_prob=0.10):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"data/feedforward_{runs}_runs_{timestamp}"
    units_per_layer = [4, 10, 2]

    all_best_fits = []
    all_best_genomes = []
    all_avg_fits = []
    all_best_histories = []
    all_final_populations = []

    print(f"\n{'='*60}")
    print(f"RUNNING {runs} FEEDFORWARD NN SIMULATIONS")
    print(f"{'='*60}\n")

    for i in range(runs):
        print(f"Run {i + 1}/{runs}...")

        ea = run_simulation_feedforward(duration, units_per_layer, generations, popsize,
                                        demesize, recomb_prob, mutate_prob)

        overall_best_genome = ea.best_final
        overall_best_fitness = ea.best_history[-1] if len(ea.best_history) > 0 else 0.0

        final_generation_fitness = ea.fitness_history[-popsize:] if len(ea.fitness_history) >= popsize else ea.fitness_history

        all_best_fits.append(overall_best_fitness)
        all_best_genomes.append(overall_best_genome)
        all_avg_fits.append(ea.avg_history)
        all_best_histories.append(ea.best_history)
        all_final_populations.append(final_generation_fitness)

        print(f"  Best fitness: {overall_best_fitness:.4f}")
        print(f"  Mean fitness: {np.mean(ea.avg_history):.4f}\n")

    overall_best_fitness = np.max(all_best_fits)
    best_run_idx = np.argmax(all_best_fits)
    mean_best_fitness = np.mean(all_best_fits)
    std_best_fitness = np.std(all_best_fits)

    print("\n" + "="*60)
    print("RESULTS ACROSS ALL RUNS (FEEDFORWARD NN)")
    print("="*60)
    print(f"Number of runs: {runs}")
    print(f"Generations per run: {generations}")
    print(f"Population size: {popsize}")
    print(f"\nBest fitness: {overall_best_fitness:.4f} (run {best_run_idx + 1})")
    print(f"Mean best fitness: {mean_best_fitness:.4f}")
    print(f"Std best fitness: {std_best_fitness:.4f}")

    if save_data:
        metadata = save_many_run_data(
            all_best_genomes=all_best_genomes,
            all_best_fits=all_best_fits,
            all_avg_fits=all_avg_fits,
            all_best_histories=all_best_histories,
            all_final_populations=all_final_populations,
            generations=generations,
            popsize=popsize,
            demesize=demesize,
            recomb_prob=recomb_prob,
            mutate_prob=mutate_prob,
            units_per_layer=units_per_layer,
            duration=duration,
            output_dir=output_dir,
            controller_type='feedforward'
        )

    return all_best_genomes, all_best_fits, all_avg_fits, all_best_histories


def t1m_ctrnn(duration, ctrnn_size=10, save_data=True, runs=5, generations=20,
              popsize=60, demesize=15, recomb_prob=0.5, mutate_prob=0.1):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"data/ctrnn_{runs}_runs_{timestamp}"
    input_size = 4
    output_size = 2

    all_best_fits = []
    all_best_genomes = []
    all_avg_fits = []
    all_best_histories = []
    all_final_populations = []

    print(f"\n{'='*60}")
    print(f"RUNNING {runs} CTRNN SIMULATIONS")
    print(f"{'='*60}\n")

    for i in range(runs):
        print(f"Run {i + 1}/{runs}...")

        ea = run_simulation_ctrnn(duration, ctrnn_size, input_size, output_size,
                                  generations, popsize, demesize, recomb_prob, mutate_prob)

        overall_best_genome = ea.best_final
        overall_best_fitness = ea.best_history[-1] if len(ea.best_history) > 0 else 0.0

        final_generation_fitness = ea.fitness_history[-popsize:] if len(ea.fitness_history) >= popsize else ea.fitness_history

        all_best_fits.append(overall_best_fitness)
        all_best_genomes.append(overall_best_genome)
        all_avg_fits.append(ea.avg_history)
        all_best_histories.append(ea.best_history)
        all_final_populations.append(final_generation_fitness)

        print(f"  Best fitness: {overall_best_fitness:.4f}")
        print(f"  Mean fitness: {np.mean(ea.avg_history):.4f}\n")

    overall_best_fitness = np.max(all_best_fits)
    best_run_idx = np.argmax(all_best_fits)
    mean_best_fitness = np.mean(all_best_fits)
    std_best_fitness = np.std(all_best_fits)

    print("\n" + "="*60)
    print("RESULTS ACROSS ALL RUNS (CTRNN)")
    print("="*60)
    print(f"Number of runs: {runs}")
    print(f"CTRNN Size: {ctrnn_size}")
    print(f"Generations per run: {generations}")
    print(f"Population size: {popsize}")
    print(f"\nBest fitness: {overall_best_fitness:.4f} (run {best_run_idx + 1})")
    print(f"Mean best fitness: {mean_best_fitness:.4f}")
    print(f"Std best fitness: {std_best_fitness:.4f}")

    if save_data:
        metadata = save_many_run_data(
            all_best_genomes=all_best_genomes,
            all_best_fits=all_best_fits,
            all_avg_fits=all_avg_fits,
            all_best_histories=all_best_histories,
            all_final_populations=all_final_populations,
            generations=generations,
            popsize=popsize,
            demesize=demesize,
            recomb_prob=recomb_prob,
            mutate_prob=mutate_prob,
            units_per_layer=[input_size, ctrnn_size, output_size],
            duration=duration,
            output_dir=output_dir,
            controller_type='ctrnn',
            ctrnn_size=ctrnn_size
        )

    return all_best_genomes, all_best_fits, all_avg_fits, all_best_histories


def main(duration=10):
    args = sys.argv
    argc = len(args)
    if argc < 2:
        print("Usage: python sim.py <test_type>")
        print("  -t1fnn: Run single test with feedforward NN")
        print("  -t1ctrnn: Run single test with CTRNN")
        print("  -t1mfnn: Run multiple tests with feedforward NN")
        print("  -t1mctrnn: Run multiple tests with CTRNN")
        exit(1)

    tests = {
        "-t1fnn": t1_feedforward,
        "-t1ctrnn": t1_ctrnn,
        "-t1mfnn": t1m_feedforward,
        "-t1mctrnn": t1m_ctrnn,
    }

    if args[1] in tests:
        tests[args[1]](duration)
    else:
        print(f"Unknown test: {args[1]}")
        print("Available tests:", ", ".join(tests.keys()))


if __name__ == "__main__":
    main()
