import torch
import torch.nn as nn


# should match main.js
MAX_RADIUS = 1.2
MAX_MASS = 10.0
SPEED_SCALE = 0.05

PAIR_DISTANCE = 2 * MAX_RADIUS

GRAVITY_SCALE = 0.1
FRICTION_SCALE = 0.001

# A.vx, A.vy, A.radius, A.mass, A.bounciness, B.vx, B.vy, B.radius, B.mass, B.bounciness, relative_x, relative_y, gravity, friction
NUM_INPUTS = 14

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
        velocity_A = pairs[:, 0:2]
        velocity_B = pairs[:, 5:7]

        # scale everything to be roughly between -1 and 1 so the network trains well
        scaled = pairs.clone()
        scaled[:, 0:2] /= SPEED_SCALE     # A velocity
        scaled[:, 2] /= MAX_RADIUS        # A radius
        scaled[:, 3] /= MAX_MASS          # A mass
        scaled[:, 5:7] /= SPEED_SCALE     # B velocity
        scaled[:, 7] /= MAX_RADIUS        # B radius
        scaled[:, 8] /= MAX_MASS          # B mass
        scaled[:, 10:12] /= PAIR_DISTANCE # relative position
        scaled[:, 12] /= GRAVITY_SCALE    # gravity
        scaled[:, 13] /= FRICTION_SCALE   # friction

        # the network predicts the change in velocity
        change = self.network(scaled) * SPEED_SCALE

        velocities_before = torch.cat([velocity_A, velocity_B], dim=1)

        return velocities_before + change
