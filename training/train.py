import csv

import torch

from model import PairModel, NUM_INPUTS, SPEED_SCALE

SCALE = 2

EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# each row is the 14 inputs then the 4 outputs, in the order listed in model.py
TRAIN_FILE = "data/train.csv"
TEST_FILE = "data/test.csv"


def load_data(file_name):
    rows = []

    with open(file_name) as file:
        for row in csv.reader(file):
            rows.append([float(value) for value in row])

    rows = torch.tensor(rows)

    inputs = rows[:, :NUM_INPUTS]
    outputs = rows[:, NUM_INPUTS:]

    return inputs, outputs


# compare in units of SPEED_SCALE so the loss isn't a tiny number
def get_loss(predicted, expected):
    return torch.nn.functional.mse_loss(predicted / SPEED_SCALE, expected / SPEED_SCALE)


def train(model, inputs, outputs):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        shuffled = torch.randperm(len(inputs))
        total_loss = 0.0
        num_batches = 0

        for start in range(0, len(inputs), BATCH_SIZE):
            batch = shuffled[start : start + BATCH_SIZE]

            loss = get_loss(model(inputs[batch]), outputs[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        print(f"epoch {epoch + 1:3d}   loss {total_loss / num_batches:.6f}")


def test(model, inputs, outputs):
    with torch.no_grad():
        loss = get_loss(model(inputs), outputs)

    print(f"test loss {loss.item():.6f}")


if __name__ == "__main__":
    train_inputs, train_outputs = load_data(TRAIN_FILE)
    test_inputs, test_outputs = load_data(TEST_FILE)

    model = PairModel(scale=SCALE)

    train(model, train_inputs, train_outputs)
    test(model, test_inputs, test_outputs)

    torch.save(model.state_dict(), "pair_model.pt")
