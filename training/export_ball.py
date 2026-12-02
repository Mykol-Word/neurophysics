import os

import onnx
import torch

from ball_model import BallModel, NUM_INPUTS
from train_ball import SCALE

MODEL_FILE = "ball_model.pt"
EXPORT_FILE = "../public/ball_model.onnx"


if __name__ == "__main__":
    model = BallModel(scale=SCALE)
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()

    example_balls = torch.zeros(2, NUM_INPUTS) # more than 1 ball or the export locks the output to 1 row
    torch.onnx.export(model, example_balls, EXPORT_FILE,
                      input_names=["balls"], output_names=["moves"],
                      dynamic_axes={"balls": {0: "num_balls"}, "moves": {0: "num_balls"}})

    # newer torch puts the weights in a separate .data file, so move them back into the one file the sim loads
    onnx.save(onnx.load(EXPORT_FILE), EXPORT_FILE)
    if os.path.exists(EXPORT_FILE + ".data"):
        os.remove(EXPORT_FILE + ".data")

    print(f"exported to {EXPORT_FILE}")
