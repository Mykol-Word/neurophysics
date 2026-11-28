import torch
import torch.nn as nn


# should match main.js
MAX_RADIUS = 1.2
MAX_MASS = 10.0
SPEED_SCALE = 0.05

PAIR_DISTANCE = 2 * MAX_RADIUS + 1.7

POSITION_SCALE = 10.0
GRAVITY_SCALE = 0.1
FRICTION_SCALE = 0.001

# A.x, A.y, A.vx, A.vy, A.radius, A.mass, A.bounciness, A.ray_right, A.ray_left, A.ray_up, A.ray_down,
# B.x, B.y, B.vx, B.vy, B.radius, B.mass, B.bounciness, B.ray_right, B.ray_left, B.ray_up, B.ray_down,
# relative_x, relative_y, gravity, friction
NUM_INPUTS = 26

# A.vx, A.vy, B.vx, B.vy
NUM_OUTPUTS = 4


class PairModel(nn.Module):

    def __init__(self, scale=1):
        super().__init__()

        hidden_size = 16 * scale

        self.network = nn.Sequential(
            nn.Linear(NUM_INPUTS, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, NUM_OUTPUTS),
        )

    def forward(self, pairs):
        velocity_A = pairs[:, 2:4]
        velocity_B = pairs[:, 13:15]

        # scale everything to be roughly between -1 and 1 so the network trains well
        scaled = pairs.clone()
        scaled[:, 0:2] /= POSITION_SCALE  # A position
        scaled[:, 2:4] /= SPEED_SCALE     # A velocity
        scaled[:, 4] /= MAX_RADIUS        # A radius
        scaled[:, 5] /= MAX_MASS          # A mass
        scaled[:, 7:11] /= POSITION_SCALE # A rays
        scaled[:, 11:13] /= POSITION_SCALE # B position
        scaled[:, 13:15] /= SPEED_SCALE   # B velocity
        scaled[:, 15] /= MAX_RADIUS       # B radius
        scaled[:, 16] /= MAX_MASS         # B mass
        scaled[:, 18:22] /= POSITION_SCALE # B rays
        scaled[:, 22:24] /= PAIR_DISTANCE # relative position
        scaled[:, 24] /= GRAVITY_SCALE    # gravity
        scaled[:, 25] /= FRICTION_SCALE   # friction

        # the network predicts the change in velocity
        change = self.network(scaled) * SPEED_SCALE

        velocities_before = torch.cat([velocity_A, velocity_B], dim=1)

        return velocities_before + change
