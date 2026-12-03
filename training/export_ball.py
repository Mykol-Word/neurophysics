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

    # 2 balls, with 1 the export locks the output to 1 row
    torch.onnx.export(model, torch.zeros(2, NUM_INPUTS), EXPORT_FILE,
                      input_names=["balls"], output_names=["moves"],
                      dynamic_axes={"balls": {0: "num_balls"}, "moves": {0: "num_balls"}})

    # newer torch saves the weights in a separate .data file, put them back in one file
    onnx.save(onnx.load(EXPORT_FILE), EXPORT_FILE)
    if os.path.exists(EXPORT_FILE + ".data"):
        os.remove(EXPORT_FILE + ".data")

    print(f"exported to {EXPORT_FILE}")
