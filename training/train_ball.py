import numpy as np
import torch
import torch.nn.functional as F

from ball_model import BallModel, NUM_INPUTS, MOVE_SCALE

SCALE = 8
EPOCHS = 50
BATCH_SIZE = 2048
LEARNING_RATE = 0.003
SINK_WEIGHT = 10.0

# errors are measured in 2% of the output scales so tiny changes like friction still count
FINE = 0.02

TRAIN_FILE = "data/ball_train.csv"
TEST_FILE = "data/ball_test.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RADIUS = 2
RAYS = slice(5, 9) # right, left, up, down


def load_data(file_name):
    rows = torch.from_numpy(np.loadtxt(file_name, delimiter=",", dtype=np.float32)).to(DEVICE)
    return rows[:, :NUM_INPUTS], rows[:, NUM_INPUTS:]


# squared for small errors, linear for big ones so rare big misses don't drown out the rest
def huber(error):
    return F.huber_loss(error, torch.zeros_like(error))


def move_loss(model, predicted, expected):
    return huber((predicted - expected) / (model.output_scales * FINE))


# moving further into a floor, wall, or ball than the real engine did
def sink_loss(inputs, predicted, expected):
    def along_rays(moved):
        return torch.stack([moved[:, 0], -moved[:, 0], moved[:, 1], -moved[:, 1]], dim=1)

    room = inputs[:, RAYS] - inputs[:, RADIUS : RADIUS + 1]
    allowed = torch.maximum(room, along_rays(expected[:, 2:4]))
    sink = F.relu(along_rays(predicted[:, 2:4]) - allowed)

    return huber(sink / (MOVE_SCALE * FINE))


def get_loss(model, inputs, expected):
    predicted = model(inputs)
    return move_loss(model, predicted, expected) + SINK_WEIGHT * sink_loss(inputs, predicted, expected)


def train(model, inputs, outputs):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    num_batches = (len(inputs) + BATCH_SIZE - 1) // BATCH_SIZE

    for epoch in range(EPOCHS):
        shuffled = torch.randperm(len(inputs), device=DEVICE)
        total_loss = 0.0

        for start in range(0, len(inputs), BATCH_SIZE):
            batch = shuffled[start : start + BATCH_SIZE]
            loss = get_loss(model, inputs[batch], outputs[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()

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
