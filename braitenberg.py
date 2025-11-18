import numpy as np


class Vehicle:

    def __init__(self, color, nn_controller, controller_type='feedforward', radius=20, mass=1):
        # Position and orientation
        self.x = 0.0
        self.y = 0.0
        self.o = 0.0

        # Physics properties
        self.radius = radius
        self.mass = mass
        self.dx = 0.0  # velocity x
        self.dy = 0.0  # velocity y
        self.ax = 0.0  # acceleration x
        self.ay = 0.0  # acceleration y
        self.friction = 0.7

        self.color = color

        self.leftmotor = 0.0
        self.rightmotor = 0.0

        self.velgain = 1 / 30.0
        self.turngain = 1 / 40.0
        self.sensorgain = 1 / 20.0
        self.motor_force_scale = 1000.0  # Scale motor output to force magnitude

        self.controller = nn_controller
        self.controller_type = controller_type.lower()

        if self.controller_type not in ['feedforward', 'ctrnn']:
            print("invalid controller type")

        # Sensor positioning
        self.angleoffset = np.pi / 4
        self.rs_x = self.x + self.radius * np.cos(self.o + self.angleoffset)
        self.rs_y = self.y + self.radius * np.sin(self.o + self.angleoffset)
        self.ls_x = self.x + self.radius * np.cos(self.o - self.angleoffset)
        self.ls_y = self.y + self.radius * np.sin(self.o - self.angleoffset)

        # Box edge sensors
        self.left_edge_sensor = 0.0
        self.right_edge_sensor = 0.0
        self.top_edge_sensor = 0.0
        self.bottom_edge_sensor = 0.0

    def apply_force(self, fx, fy):
        self.ax += fx / self.mass
        self.ay += fy / self.mass

    def apply_motor_forces(self):
        turn_rate = self.turngain * (self.leftmotor - self.rightmotor)
        forward_vel = self.velgain * (self.rightmotor + self.leftmotor)

        self.o += turn_rate + np.random.normal(0, 0.010)

        force_magnitude = forward_vel * self.motor_force_scale
        fx = force_magnitude * np.cos(self.o)
        fy = force_magnitude * np.sin(self.o)

        self.apply_force(fx, fy)

    def move(self, dt=np.float64(1/60)):
        friction_force_x = -self.friction * self.dx * self.mass
        friction_force_y = -self.friction * self.dy * self.mass
        self.apply_force(friction_force_x, friction_force_y)

        self.dx += self.ax * dt
        self.dy += self.ay * dt

        self.x += self.dx * dt
        self.y += self.dy * dt

        self.ax = 0.0
        self.ay = 0.0

        self.rs_x = self.x + self.radius * np.cos(self.o + self.angleoffset)
        self.rs_y = self.y + self.radius * np.sin(self.o + self.angleoffset)
        self.ls_x = self.x + self.radius * np.cos(self.o - self.angleoffset)
        self.ls_y = self.y + self.radius * np.sin(self.o - self.angleoffset)

    def sense(self, box_bounds):
        BOX_LEFT, BOX_RIGHT, BOX_TOP, BOX_BOTTOM = box_bounds
        max_dist = max(BOX_RIGHT - BOX_LEFT, BOX_TOP - BOX_BOTTOM)

        dist_to_left = self.x - BOX_LEFT
        dist_to_right = BOX_RIGHT - self.x
        dist_to_top = BOX_TOP - self.y
        dist_to_bottom = self.y - BOX_BOTTOM

        self.left_edge_sensor = np.clip(dist_to_left / max_dist, 0, 1)
        self.right_edge_sensor = np.clip(dist_to_right / max_dist, 0, 1)
        self.top_edge_sensor = np.clip(dist_to_top / max_dist, 0, 1)
        self.bottom_edge_sensor = np.clip(dist_to_bottom / max_dist, 0, 1)

    def think(self, dt=np.float64(1/60)):
        inputs = np.array([
            self.left_edge_sensor,
            self.right_edge_sensor,
            self.top_edge_sensor,
            self.bottom_edge_sensor
        ])

        if self.controller_type == 'feedforward':
            out = self.controller.forward(inputs)
            out += np.random.normal(0, 1e-3, 2)
            self.leftmotor = np.float64(out[0][0]) + np.random.normal(0, 0.01)
            self.rightmotor = np.float64(out[0][1]) + np.random.normal(0, 0.01)

        elif self.controller_type == 'ctrnn':
            self.controller.step(dt, inputs)
            motor_outputs = self.controller.out()

            motor_outputs += np.random.normal(0, 1e-3, 2)

            self.leftmotor = np.float64(motor_outputs[0])
            self.rightmotor = np.float64(motor_outputs[1])

        self.apply_motor_forces()

    def reset_state(self, x, y, orientation):
        """Reset vehicle position, orientation, and physics state."""
        self.x = x
        self.y = y
        self.o = orientation
        self.dx = 0.0
        self.dy = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.leftmotor = 0.0
        self.rightmotor = 0.0

        if self.controller_type == 'ctrnn':
            self.controller.initializeState(np.zeros(self.controller.Size))

    def collide(self, other):
        """Handle collision with another vehicle using momentum exchange."""
        dx = other.x - self.x
        dy = other.y - self.y
        distance = np.sqrt(dx**2 + dy**2)
        radius_sum = (self.radius + other.radius) * 2

        if distance < radius_sum and distance > 0:
            nx = dx / distance
            ny = dy / distance

            dvx = self.dx - other.dx
            dvy = self.dy - other.dy

            dvn = dvx * nx + dvy * ny

            if dvn > 0:
                return

            impulse = (2 * dvn) / (1/self.mass + 1/other.mass)

            self.dx -= impulse * nx / self.mass
            self.dy -= impulse * ny / self.mass
            other.dx += impulse * nx / other.mass
            other.dy += impulse * ny / other.mass

            overlap = radius_sum - distance
            self.x -= nx * overlap / 2
            self.y -= ny * overlap / 2
            other.x += nx * overlap / 2
            other.y += ny * overlap / 2
