import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from whichway.model import get_model, DEFAULT_MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL_PATH, help="path to saved model state dict")
    args = parser.parse_args()

    model = get_model()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    conv_layers = [model.conv1, model.conv2, model.conv3, model.conv4, model.conv5]

    for layer_idx, conv_layer in enumerate(conv_layers, 1):
        layer_weights = conv_layer.weight.data.cpu().numpy()
        num_filters = layer_weights.shape[0]

        rows = (num_filters + 7) // 8
        cols = min(num_filters, 8)

        _, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
        if num_filters == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]

        for i, ax in enumerate(axes.flat if rows > 1 or cols > 1 else [axes[0][0]]):
            if i < num_filters:
                filter_img = layer_weights[i, 0, :, :]
                ax.imshow(filter_img, cmap="gray")
                ax.set_title(f"Filter {i}")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(f"conv{layer_idx}_filters.png")

    fc2_weights = model.fc2.weight.data.cpu().numpy()
    plt.figure(figsize=(8, 10))
    plt.imshow(fc2_weights.T, cmap="RdBu_r", aspect="auto")
    plt.colorbar(label="Weight value")
    plt.xlabel("Output neuron")
    plt.ylabel("Input feature (from fc1)")
    plt.title("FC2 Layer Weights (64 → 2)")
    plt.xticks([0, 1], ["Output 0", "Output 1"])
    plt.tight_layout()
    plt.savefig("fc2_weights.png")


if __name__ == "__main__":
    main()
