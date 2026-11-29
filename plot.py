import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

g = 9.8  # Gravitational acceleration (m/s^2)
k = 19.6  # Spring Constant (N/m)
l0 = 1  # Natural spring length (m)
m = 0.5  # Mass of object (kg)
spring_freq_squared = k / m
pendulum_freq_squared = g / l0
lambda_ = spring_freq_squared / pendulum_freq_squared


def derivatives(t_now, r_now):

    x, y, vel_x, vel_y = r_now

    accel_x = -spring_freq_squared*x + (g*lambda_*x)/np.sqrt(x*x+y*y)
    accel_y = -g - y*spring_freq_squared + (g*lambda_*y)/np.sqrt(x*x+y*y)

    return np.array([vel_x, vel_y, accel_x, accel_y])


if __name__ == "__main__":

    start = (0, -1)

    r_init = np.array([*start, 2, 2])
    r_soln = solve_ivp(derivatives, [0.0, 100], r_init, max_step=0.05, rtol=1e-9, atol=1e-9)

    plt.plot(r_soln.y[0], r_soln.y[1], label="x vs y")
    plt.scatter(*start, label="Start")

    plt.xlabel("$x$")
    plt.ylabel("$y$")

    plt.legend()
    plt.show()

    kinetic_energy = [0.5*m*(r_soln.y[2][t]**2+r_soln.y[3][t]**2) for t in range(0, len(r_soln.t))]
    potential_energy = [0.5 * k * (np.sqrt(r_soln.y[0][t]**2+r_soln.y[1][t]**2)-l0)**2 + m*g*r_soln.y[1][t] for t in range(0, len(r_soln.t))]
    total_energy = - np.array(kinetic_energy) - np.array(potential_energy)

    plt.plot(r_soln.t, potential_energy, label="Potential E")
    plt.plot(r_soln.t, kinetic_energy, label="Kinetic E")
    plt.plot(r_soln.t, total_energy, label="Total E")

    plt.legend()
    plt.show()
