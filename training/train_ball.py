import numpy as np
import torch

from ball_model import BallModel, NUM_INPUTS

SCALE = 8

EPOCHS = 20
BATCH_SIZE = 2048
LEARNING_RATE = 0.003

# each row is the inputs then the outputs in the order listed in ball_model.py
TRAIN_FILE = "data/ball_train.csv"
TEST_FILE = "data/ball_test.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_data(file_name):
    rows = torch.from_numpy(np.loadtxt(file_name, delimiter=",", dtype=np.float32)).to(DEVICE)

    inputs = rows[:, :NUM_INPUTS]
    outputs = rows[:, NUM_INPUTS:]

    return inputs, outputs


# compare in scaled units so velocity and movement count the same and the loss isn't a tiny number
def get_loss(model, predicted, expected):
    return torch.nn.functional.mse_loss(predicted / model.output_scales, expected / model.output_scales)


def train(model, inputs, outputs):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        shuffled = torch.randperm(len(inputs), device=DEVICE)
        total_loss = 0.0
        num_batches = 0

        for start in range(0, len(inputs), BATCH_SIZE):
            batch = shuffled[start : start + BATCH_SIZE]

            loss = get_loss(model, model(inputs[batch]), outputs[batch])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.detach()
            num_batches += 1

        print(f"epoch {epoch + 1:3d}   loss {total_loss.item() / num_batches:.6f}")


def test(model, inputs, outputs):
    with torch.no_grad():
        loss = get_loss(model, model(inputs), outputs)

    print(f"test loss {loss.item():.6f}")


if __name__ == "__main__":
    train_inputs, train_outputs = load_data(TRAIN_FILE)
    test_inputs, test_outputs = load_data(TEST_FILE)

    print(f"training on {DEVICE}")
    model = BallModel(scale=SCALE).to(DEVICE)

    train(model, train_inputs, train_outputs)
    test(model, test_inputs, test_outputs)

    torch.save(model.cpu().state_dict(), "ball_model.pt")
