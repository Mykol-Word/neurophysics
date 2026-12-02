import torch

from model import PairModel, NUM_INPUTS
from train import SCALE

MODEL_FILE = "pair_model.pt"
EXPORT_FILE = "../public/pair_model.onnx"


if __name__ == "__main__":
    model = PairModel(scale=SCALE)
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()

    example_pairs = torch.zeros(1, NUM_INPUTS)
    torch.onnx.export(model, example_pairs, EXPORT_FILE,
                      input_names=["pairs"], output_names=["velocities"],
                      dynamic_axes={"pairs": {0: "num_pairs"}, "velocities": {0: "num_pairs"}})

    print(f"exported to {EXPORT_FILE}")
