import numpy as np
import matplotlib.pyplot as plt
from data_generator import load_and_create_generators
import os
import tensorflow as tf

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def visualize_generator_batch(gen, title="Generator Batch Visualization", n_examples=5, output_file="visualization.png"):
    """
    Fetches one batch from the generator and plots n_examples pairs.
    """
    try:
        # Get one batch of data
        (x1_batch, x2_batch), y_batch = gen[0]
        print(f"\n--- {title} ---")
        print(f"Batch shapes: x1: {x1_batch.shape}, x2: {x2_batch.shape}, y: {y_batch.shape}")

        # Create a figure to display the examples
        fig, axes = plt.subplots(n_examples, 2, figsize=(8, n_examples * 3))
        fig.suptitle(title, fontsize=16)

        for i in range(n_examples):
            if i >= len(x1_batch):
                break

            img1 = x1_batch[i]
            img2 = x2_batch[i]
            label = y_batch[i][0]

            label_str = "MATCH (1.0)" if label == 1.0 else "NO MATCH (0.0)"

            # Squeeze (90, 90, 1) -> (90, 90)
            img1_squeezed = np.squeeze(img1)
            img2_squeezed = np.squeeze(img2)

            # Plot Altered/Augmented
            axes[i, 0].imshow(img1_squeezed, cmap='gray', vmin=0.0, vmax=1.0)
            axes[i, 0].set_title(f"X1 (Augmented)")
            axes[i, 0].axis('off')

            # Plot Real
            axes[i, 1].imshow(img2_squeezed, cmap='gray', vmin=0.0, vmax=1.0)
            axes[i, 1].set_title(f"X2 (Real) - {label_str}")
            axes[i, 1].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(output_file)
        print(f"Saved visualization to {output_file}")

    except Exception as e:
        print(f"Error visualizing: {e}")

if __name__ == "__main__":
    DATA_PATH = "/home/vijay/Desktop/MajorProject/wsl/src/dataset"
    print(f"Loading data from {DATA_PATH}...")

    try:
        train_gen, val_gen, _ = load_and_create_generators(DATA_PATH, batch_size=32)

        visualize_generator_batch(train_gen, title="Training Data (Augmented)", output_file="train_vis.png")
        visualize_generator_batch(val_gen, title="Validation Data (Original)", output_file="val_vis.png")

    except Exception as e:
        print(f"Failed to load data generators: {e}")
