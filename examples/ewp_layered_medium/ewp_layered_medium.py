import logging

import numpy as np

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.pstdElastic2D import pstdElastic2D
from kwave.options.simulation_options import SimulationOptions, SimulationType
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.utils.mapgen import make_circle, make_disc


# simulation settings
DATA_CAST = "single"

# define grid
grid_size_points = Vector([128, 128])                           # [grid points]
grid_spacing_meters = Vector([0.1e-3, 0.1e-3])                  # [m]

kgrid = kWaveGrid(grid_size_points, grid_spacing_meters)

# define the properties of the upper layer of the propagation medium
medium = kWaveMedium(sound_speed=None)
medium.sound_speed_compression = 1500*np.ones(grid_size_points)   # [m/s]
medium.sound_speed_shear = np.zeros(grid_size_points)             # [m/s]
medium.density = 1000*np.ones(grid_size_points)                    # [kg/m^3]

# define the properties of the lower layer of the propagation medium
print(grid_size_points.x//2)
medium.sound_speed_compression[grid_size_points.x//2::, :] = 2000  # [m/s]
medium.sound_speed_shear[grid_size_points.x//2::, :] = 800         # [m/s]
medium.density[grid_size_points.x//2::, :] = 1200                  # [kg/m^3]

# define the absorption properties
medium.alpha_coeff_compression = 0.1                           # [dB/(MHz^2 cm)]
medium.alpha_coeff_shear = 0.5                                 # [dB/(MHz^2 cm)]

# create the time array
cfl = 0.1                                                      # Courant-Friedrichs-Lewy number
t_end = 8e-6                                                   # [s]
kgrid.makeTime(np.max(medium.sound_speed_compression), cfl, t_end)

# create initial pressure distribution using makeDisc
disc_magnitude = 5                                             # [Pa]
disc_x_pos = 30                                               # [grid points]
disc_y_pos = 64                                               # [grid points]
disc_radius = 5                                               # [grid points]
source = kSource()
source.p0 = disc_magnitude * make_disc(
    grid_size_points,
    Vector([disc_x_pos, disc_y_pos]),
    disc_radius
)

# define a centered circular sensor
sensor = kSensor()
sensor.mask = make_circle(grid_size_points, grid_size_points/2, 20)

# define a custom display mask showing the position of the interface from
# the fluid side
display_mask = np.zeros(grid_size_points)
display_mask[grid_size_points.x//2 - 1, :] = 1

# define simulation options
simulation_options = SimulationOptions(
    simulation_type=SimulationType.ELASTIC,
    pml_inside=False,
    pml_size=Vector([10, 10]),
    data_cast=DATA_CAST,
    data_recast=True,
    save_to_disk=True
)

sensor_data = pstdElastic2D(
    medium=medium,
    kgrid=kgrid,
    source=source,
    sensor=sensor,
    simulation_options=simulation_options,
    execution_options=SimulationExecutionOptions(is_gpu_simulation=True),
)