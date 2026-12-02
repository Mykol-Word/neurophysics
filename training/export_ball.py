import torch

from ball_model import BallModel, NUM_INPUTS
from train_ball import SCALE

MODEL_FILE = "ball_model.pt"
EXPORT_FILE = "../public/ball_model.onnx"


if __name__ == "__main__":
    model = BallModel(scale=SCALE)
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()

    example_balls = torch.zeros(1, NUM_INPUTS)
    torch.onnx.export(model, example_balls, EXPORT_FILE,
                      input_names=["balls"], output_names=["moves"],
                      dynamic_axes={"balls": {0: "num_balls"}, "moves": {0: "num_balls"}})

    print(f"exported to {EXPORT_FILE}")
