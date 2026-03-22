import numpy as np
import tensorflow as tf

def load_data(dataset_path):
    """
    Loads data from .npz file containing x_hard, x_easy, x_medium, x_real and corresponding labels.
    """
    data = np.load(dataset_path)

    x_parts = []
    y_parts = []

    # Check what keys are available and concatenate
    for key_type in ['real', 'easy', 'medium', 'hard']:
        x_key = f'x_{key_type}'
        y_key = f'y_{key_type}'

        if x_key in data and y_key in data:
            x_parts.append(data[x_key])
            y_parts.append(data[y_key])

    if not x_parts:
        raise ValueError(f"No valid data keys found in {dataset_path}")

    x_train = np.concatenate(x_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)

    # Simple normalization
    x_train = x_train.astype('float32') / 255.0

    # Parse labels if they are not integers (assuming classification)
    y_train = y_train.astype('int32')

    return x_train, y_train

def create_dataset(x, y, batch_size=32):
    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    dataset = dataset.shuffle(buffer_size=1024).batch(batch_size)
    return dataset
