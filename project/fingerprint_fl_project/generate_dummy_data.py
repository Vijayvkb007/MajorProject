import numpy as np
import os

def generate_dummy_data(output_path):
    print(f"Generating dummy data at {output_path}")

    # Define shapes (N, 32, 32, 3) and (N,)
    num_samples = 100
    img_shape = (num_samples, 32, 32, 3)
    label_shape = (num_samples,)

    data = {}
    for key in ['real', 'easy', 'medium', 'hard']:
        # Random images (0-255)
        data[f'x_{key}'] = np.random.randint(0, 256, size=img_shape, dtype=np.uint8)
        # Random labels (0-9)
        data[f'y_{key}'] = np.random.randint(0, 10, size=label_shape, dtype=np.int32)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(output_path, **data)
    print("Done.")

if __name__ == "__main__":
    generate_dummy_data("project/fingerprint_fl_project/data/dataset.npz")
