import torch
import torch.nn as nn


# should match src/ball_inputs.js
MAX_RADIUS = 1.2
MAX_MASS = 10.0
SPEED_SCALE = 0.05
STEP_MS = 1000 / 60
MOVE_SCALE = SPEED_SCALE * STEP_MS
KEEP_SCALE = 0.01 # friction takes at most about 1% of the velocity a step

MAX_NEIGHBORS = 6
NEIGHBOR_GAP = 1.0
NEIGHBOR_REACH = 2 * MAX_RADIUS + NEIGHBOR_GAP
RAY_REACH = 3

# ball: vx, vy, radius, mass, bounciness, ray right, left, up, down, gravity, friction
# neighbor: relative x, y, vx, vy, gap, own radius, mass, bounciness, its radius, mass, bounciness, is real
BALL_SIZE = 11
NEIGHBOR_SIZE = 12
NUM_INPUTS = BALL_SIZE + MAX_NEIGHBORS * NEIGHBOR_SIZE
NUM_OUTPUTS = 4 # new vx, vy, moved x, y

# so every value is roughly between -1 and 1
BALL_SCALES = [SPEED_SCALE, SPEED_SCALE, MAX_RADIUS, MAX_MASS, 1,
               RAY_REACH, RAY_REACH, RAY_REACH, RAY_REACH, 0.1, 0.001]
NEIGHBOR_SCALES = [NEIGHBOR_REACH, NEIGHBOR_REACH, SPEED_SCALE, SPEED_SCALE, NEIGHBOR_GAP,
                   MAX_RADIUS, MAX_MASS, 1, MAX_RADIUS, MAX_MASS, 1]
OUTPUT_SCALES = [SPEED_SCALE, SPEED_SCALE, MOVE_SCALE, MOVE_SCALE]


# swap the left and right rays and flip every x value
def mirror_columns():
    order = list(range(NUM_INPUTS))
    order[5], order[6] = 6, 5

    signs = [1.0] * NUM_INPUTS
    signs[0] = -1.0
    for start in range(BALL_SIZE, NUM_INPUTS, NEIGHBOR_SIZE):
        signs[start] = signs[start + 2] = -1.0

    return order, signs


def make_network(num_inputs, hidden_size, num_outputs):
    return nn.Sequential(
        nn.Linear(num_inputs, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, num_outputs),
    )


# each neighbor becomes a push, the pushes are added up, then the ball network decides how the ball moves
class BallModel(nn.Module):

    def __init__(self, scale=1):
        super().__init__()
        hidden_size = 16 * scale

        self.neighbor_network = make_network(NEIGHBOR_SIZE - 1, hidden_size, hidden_size)
        self.ball_network = make_network(BALL_SIZE + hidden_size, hidden_size, NUM_OUTPUTS + 2) # + keep x, y

        order, signs = mirror_columns()
        self.register_buffer("ball_scales", torch.tensor(BALL_SCALES))
        self.register_buffer("neighbor_scales", torch.tensor(NEIGHBOR_SCALES))
        self.register_buffer("output_scales", torch.tensor(OUTPUT_SCALES))
        self.register_buffer("mirror_order", torch.tensor(order))
        self.register_buffer("mirror_signs", torch.tensor(signs))
        self.register_buffer("output_mirror", torch.tensor([-1.0, 1.0, -1.0, 1.0]))

    # average with the mirror image so left and right are treated exactly the same
    def forward(self, balls):
        mirrored = self.predict(balls[:, self.mirror_order] * self.mirror_signs) * self.output_mirror
        return (self.predict(balls) + mirrored) / 2

    def predict(self, balls):
        ball = balls[:, :BALL_SIZE]
        neighbors = balls[:, BALL_SIZE:].reshape(-1, MAX_NEIGHBORS, NEIGHBOR_SIZE)
        is_real = neighbors[:, :, -1:]

        pushes = self.neighbor_network(neighbors[:, :, :-1] / self.neighbor_scales) * is_real
        output = self.ball_network(torch.cat([ball / self.ball_scales, pushes.sum(dim=1)], dim=1))

        change = output[:, :NUM_OUTPUTS] * self.output_scales
        keep = 1 + output[:, NUM_OUTPUTS:] * KEEP_SCALE

        velocity = ball[:, 0:2]
        new_velocity = velocity * keep + change[:, 0:2]
        moved = velocity * STEP_MS + change[:, 2:4]

        return torch.cat([new_velocity, moved], dim=1)
