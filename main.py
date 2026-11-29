from manim import *
import numpy as np
from scipy.integrate import solve_ivp

# Constants
g = 9.8  # Gravitational acceleration (m/s^2)
k = 19.6  # Spring Constant (N/m)
l0 = 1  # Natural spring length (m)
m = 0.5  # Mass of object (kg)
spring_freq_squared = k / m
pendulum_freq_squared = g / l0
lambda_ = spring_freq_squared / pendulum_freq_squared

duration = 50


def derivatives(t_now, r_now):

    x, y, vel_x, vel_y = r_now

    accel_x = -spring_freq_squared*x + (g*lambda_*x)/np.sqrt(x*x+y*y)
    accel_y = -g - y*spring_freq_squared + (g*lambda_*y)/np.sqrt(x*x+y*y)

    return np.array([vel_x, vel_y, accel_x, accel_y])


def calculate():

    start = (0.001, -0.8)

    r_init = np.array([*start, 0, 0])
    r_soln = solve_ivp(derivatives, [0.0, duration], r_init, max_step=0.05, rtol=1e-9, atol=1e-9)

    return r_soln


class ElasticPendulum(Scene):
    def construct(self):

        # Get solution path
        array = calculate()

        x_vals, y_vals = array.y[0], array.y[1]
        path_points = list(zip(x_vals, y_vals))

        # Convert to Manim points (x, y, 0)
        manim_points = [2*np.array([x, y, 0]) for x, y in path_points]

        # Create and add the path as a VMobject
        path = VMobject(color=YELLOW)
        path.set_points_as_corners(manim_points)

        ball = Circle(radius=0.2)
        line = Line(np.array([0, 0, 0]), ball.get_center())
        tail = TracedPath(ball.get_center, dissipating_time=2.0, stroke_width=1)

        ball.add_updater(lambda ball: ball.move_to(path.get_end()))
        line.add_updater(lambda line: line.put_start_and_end_on(np.array([0, 0, 0]), path.get_end()))
        self.add(line, ball, tail)

        path.set_opacity(0)
        self.play(Create(path, rate_func=linear), run_time=duration)

        # Hold on screen
        self.wait(3)
