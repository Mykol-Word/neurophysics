import numpy as np
import torch

from ball_model import BallModel, NUM_INPUTS, MOVE_SCALE

SCALE = 8

EPOCHS = 100
BATCH_SIZE = 2048
LEARNING_RATE = 0.003

# how much going further into a floor, wall, or ball than the real engine did counts against the model
SINK_WEIGHT = 10.0

# errors are measured in this fraction of the output scales, about one step of gravity (0.001),
# friction slowing a rolling ball is around 0.000005 a step, which barely counted at the full scale
# so the model learned to ignore friction
FINE = 0.02

# each row is the inputs then the outputs in the order listed in ball_model.py
TRAIN_FILE = "data/ball_train.csv"
TEST_FILE = "data/ball_test.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# input columns, see ball_model.py
RADIUS = 2
RAYS = slice(5, 9) # right, left, up, down

# no velocity noise here, the model can't tell the noise from the real velocity, so it learns to pull every
# speed toward the most common one in the data (resting), which slows rolling balls down or speeds them up.
# perturbed scenes in collect_ball_data.js teach it to recover from being a bit off, with the real answers


def load_data(file_name):
    rows = torch.from_numpy(np.loadtxt(file_name, delimiter=",", dtype=np.float32)).to(DEVICE)

    inputs = rows[:, :NUM_INPUTS]
    outputs = rows[:, NUM_INPUTS:]

    return inputs, outputs


# how far the ball moved toward each ray direction
def move_along_rays(moved):
    return torch.stack([moved[:, 0], -moved[:, 0], moved[:, 1], -moved[:, 1]], dim=1)


# the rays say how far the ball can move in each direction before touching something,
# only count moving past that by more than the real engine did, since piles can sit slightly inside each other
def sink_loss(inputs, predicted, expected):
    room = inputs[:, RAYS] - inputs[:, RADIUS : RADIUS + 1]
    allowed = torch.maximum(room, move_along_rays(expected[:, 2:4]))
    sink = torch.relu(move_along_rays(predicted[:, 2:4]) - allowed) / (MOVE_SCALE * FINE)

    return huber(sink)


# compare in fine units so velocity and movement count the same and small changes like friction matter
def move_loss(model, predicted, expected):
    return huber((predicted - expected) / (model.output_scales * FINE))


# squared for small errors so they get fixed precisely, but only grows linearly for big ones
# so the rare big misses on bounces and hits don't drown out everything else
def huber(error):
    return torch.nn.functional.huber_loss(error, torch.zeros_like(error))


def get_loss(model, inputs, expected):
    predicted = model(inputs)
    return move_loss(model, predicted, expected) + SINK_WEIGHT * sink_loss(inputs, predicted, expected)


def train(model, inputs, outputs):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # big steps early on, then smaller ones so it settles on a precise answer
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        shuffled = torch.randperm(len(inputs), device=DEVICE)
        total_loss = 0.0
        num_batches = 0

        for start in range(0, len(inputs), BATCH_SIZE):
            batch = shuffled[start : start + BATCH_SIZE]

            loss = get_loss(model, inputs[batch], outputs[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.detach()
            num_batches += 1

        scheduler.step()
        print(f"epoch {epoch + 1:3d}   loss {total_loss.item() / num_batches:.6f}")


def test(model, inputs, outputs):
    with torch.no_grad():
        predicted = model(inputs)
        move = move_loss(model, predicted, outputs)
        sink = sink_loss(inputs, predicted, outputs)

    print(f"test move loss {move.item():.6f}   sink loss {sink.item():.6f}")


if __name__ == "__main__":
    train_inputs, train_outputs = load_data(TRAIN_FILE)
    test_inputs, test_outputs = load_data(TEST_FILE)

    print(f"training on {DEVICE}")
    model = BallModel(scale=SCALE).to(DEVICE)

    train(model, train_inputs, train_outputs)
    test(model, test_inputs, test_outputs)

    torch.save(model.cpu().state_dict(), "ball_model.pt")
