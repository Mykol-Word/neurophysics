import torch
import torch.nn as nn


# should match main.js and src/ball_inputs.js
MAX_RADIUS = 1.2
MAX_MASS = 10.0
SPEED_SCALE = 0.05
STEP_MS = 1000 / 60

POSITION_SCALE = 10.0
GRAVITY_SCALE = 0.1
FRICTION_SCALE = 0.001

MAX_NEIGHBORS = 6
NEIGHBOR_GAP = 1.0
NEIGHBOR_REACH = 2 * MAX_RADIUS + NEIGHBOR_GAP

# x, y, vx, vy, radius, mass, bounciness, ray right, ray left, ray up, ray down, gravity, friction
BALL_SIZE = 13

# relative x, y, vx, vy, gap, own radius, mass, bounciness, its radius, mass, bounciness, 1 (0 for an empty slot)
NEIGHBOR_SIZE = 12

NUM_INPUTS = BALL_SIZE + MAX_NEIGHBORS * NEIGHBOR_SIZE

# new vx, vy, then how far the ball moved x, y
NUM_OUTPUTS = 4
MOVE_SCALE = SPEED_SCALE * STEP_MS

# divide by these so everything is roughly between -1 and 1 and the network trains well
BALL_SCALES = [POSITION_SCALE, POSITION_SCALE, SPEED_SCALE, SPEED_SCALE, MAX_RADIUS, MAX_MASS, 1,
               POSITION_SCALE, POSITION_SCALE, POSITION_SCALE, POSITION_SCALE, GRAVITY_SCALE, FRICTION_SCALE]
NEIGHBOR_SCALES = [NEIGHBOR_REACH, NEIGHBOR_REACH, SPEED_SCALE, SPEED_SCALE, NEIGHBOR_GAP,
                   MAX_RADIUS, MAX_MASS, 1, MAX_RADIUS, MAX_MASS, 1]
OUTPUT_SCALES = [SPEED_SCALE, SPEED_SCALE, MOVE_SCALE, MOVE_SCALE]


def make_network(num_inputs, hidden_size, num_outputs):
    return nn.Sequential(
        nn.Linear(num_inputs, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, num_outputs),
    )


# each neighbor goes through neighbor_network to get a push, the pushes are added up,
# then ball_network uses the ball and its total push to decide how the ball moves
class BallModel(nn.Module):

    def __init__(self, scale=1):
        super().__init__()

        hidden_size = 16 * scale

        self.neighbor_network = make_network(NEIGHBOR_SIZE - 1, hidden_size, hidden_size)
        self.ball_network = make_network(BALL_SIZE + hidden_size, hidden_size, NUM_OUTPUTS)

        self.register_buffer("ball_scales", torch.tensor(BALL_SCALES))
        self.register_buffer("neighbor_scales", torch.tensor(NEIGHBOR_SCALES))
        self.register_buffer("output_scales", torch.tensor(OUTPUT_SCALES))

    def forward(self, balls):
        ball = balls[:, :BALL_SIZE]
        neighbors = balls[:, BALL_SIZE:].reshape(-1, MAX_NEIGHBORS, NEIGHBOR_SIZE)
        is_real = neighbors[:, :, -1:]

        # empty slots are multiplied by 0 so they add no push
        pushes = self.neighbor_network(neighbors[:, :, :-1] / self.neighbor_scales) * is_real
        total_push = pushes.sum(dim=1)

        change = self.ball_network(torch.cat([ball / self.ball_scales, total_push], dim=1)) * self.output_scales

        # the network predicts the change in velocity, and how far the ball moves past what its velocity
        # alone would take it, like getting pushed back out of the floor or another ball
        velocity = ball[:, 2:4]
        new_velocity = velocity + change[:, 0:2]
        moved = velocity * STEP_MS + change[:, 2:4]

        return torch.cat([new_velocity, moved], dim=1)
