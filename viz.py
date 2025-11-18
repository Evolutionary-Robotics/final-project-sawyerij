import neural_net as nn
from braitenberg import Vehicle
from sim import Point2D
import pygame
import matplotlib.pyplot as plt
import numpy as np
import sys
import json
from glob import glob


GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)

BOX_LEFT = 200
BOX_RIGHT = 400
BOX_BOTTOM = 400
BOX_TOP = 200

BOX_WIDTH = BOX_RIGHT - BOX_LEFT
BOX_HEIGHT = BOX_BOTTOM - BOX_TOP

positions = [
    [
        Point2D(BOX_LEFT*2 + BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT*2 + 3*BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT*2 + BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - 3*BOX_HEIGHT/4),
    ],
    [
        Point2D(BOX_LEFT*2 + 3*BOX_WIDTH/4, BOX_BOTTOM + BOX_TOP - 3*BOX_HEIGHT/4),
    ],
]

angles = [
    [
        np.pi/4,
        -3*np.pi/4
    ],
    [
        3*np.pi/4,
        -np.pi/4
    ]
]

def calculate_ctrnn_genome_size(ctrnn_size, input_size, output_size):
    weights = ctrnn_size * ctrnn_size
    sensor_weights = input_size * ctrnn_size
    motor_weights = ctrnn_size * output_size
    biases = ctrnn_size
    time_constants = ctrnn_size

    return weights + sensor_weights + motor_weights + biases + time_constants


def visualize_genome(timestamp, nn_type, duration=10, units_per_layer=[4, 10, 2], dt=float(1/60)):
    filename = f"data/best_genome_{timestamp}.npy"
    genome = np.load(filename)

    pygame.init()
    width, height = (800, 800)
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"Genome Visualization - {timestamp}")
    clock = pygame.time.Clock()
    c1 = None
    if nn_type == "fnn":
        c1 = nn.fnn(units_per_layer)
        c1.set_weights(genome)
    f1 = Vehicle(GREEN, c1, controller_type="feedforward", radius=18)
    if nn_type == "ctrnn":
        ctrnn_size = 5
        input_size = 4
        output_size = 2
        c1 = nn.ctrnn(ctrnn_size, input_size, output_size)
        c1.setParameters(genome, WeightRange=10.0, BiasRange=10.0,
                         TimeConstMin=0.1, TimeConstMax=5.0)
        c1.initializeState(np.zeros(ctrnn_size))
        f1 = Vehicle(GREEN, c1, controller_type="ctrnn", radius=18)

    for p in positions:
        f1.x, f1.y, f1.o = (p[0].x, p[0].y, angles[0][0])
        f1.dx = f1.dy = f1.ax = f1.ay = 0.0

        ACTUAL_BOX_BOTTOM = BOX_TOP
        ACTUAL_BOX_TOP = BOX_BOTTOM
        box_bounds = (BOX_LEFT, BOX_RIGHT, ACTUAL_BOX_TOP, ACTUAL_BOX_BOTTOM)

        t = 0
        running = True
        while running and t < duration:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            f1.sense(box_bounds)
            f1.think()
            f1.move(dt)

            speed = np.sqrt(f1.dx**2 + f1.dy**2)

            screen.fill((255, 255, 255))  # White background

            pygame.draw.rect(screen, (200, 200, 200), (200, 200, BOX_WIDTH, BOX_HEIGHT), 2)

            vehicle_x = f1.x - BOX_LEFT
            vehicle_y = f1.y - BOX_TOP

            pygame.draw.circle(screen, GREEN,
                               (int(vehicle_x), int(vehicle_y)),
                               int(f1.radius))

            end_x = vehicle_x + np.cos(f1.o) * f1.radius
            end_y = vehicle_y + np.sin(f1.o) * f1.radius
            pygame.draw.line(screen, (0, 0, 0),
                             (vehicle_x, vehicle_y),
                             (end_x, end_y), 3)

            pygame.display.flip()
            clock.tick(60)

            t += dt

    pygame.quit()
    print(f"Simulation completed. Total time: {t:.2f}s")


def plot_fitness(timestamp=None):
    data_dir = 'candidate_run'

    max_fitness = np.load(f"{data_dir}/175831_175921/fnn/max_fitness_{timestamp}.npy")
    mean_fitness = np.load(f"{data_dir}/175831_175921/fnn/mean_fitness_{timestamp}.npy")

    generations = np.arange(len(max_fitness))

    plt.plot(generations, max_fitness, label="Max Fitness", color="blue", linewidth=2)
    plt.plot(generations, mean_fitness, label="Mean Fitness", color="red", linewidth=2)

    plt.title(f"Fitness Over Generations (Pop={20}, Gens={100})")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def main():
    if len(sys.argv) < 3:
        print("Usage: python visualize.py -t1 [timestamp]")
        print("If timestamp is omitted, plots the most recent run")
        return

    if sys.argv[1] == "-t1":
        timestamp = sys.argv[2] if len(sys.argv) > 2 else None
        plot_fitness(timestamp)
    if sys.argv[1] == "-v":
        timestamp = sys.argv[2] if len(sys.argv) > 2 else None
        nn_type = sys.argv[3] if len(sys.argv) > 3 else None
        visualize_genome(timestamp, nn_type)

    else:
        print(f"Unknown test: {sys.argv[1]}")


if __name__ == "__main__":
    main()
