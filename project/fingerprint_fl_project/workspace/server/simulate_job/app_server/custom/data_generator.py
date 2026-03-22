import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
import math
import random
from sklearn.model_selection import train_test_split
import os

# Define Augmentation Model (Global or Class attribute)
ROTATION_FACTOR = 30 * (math.pi / 180)
data_augmentation = keras.Sequential([
    layers.Input(shape=(90, 90, 1)),
    layers.RandomGaussianBlur(kernel_size=3, sigma=(0.0, 0.5)),
    layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1),
                     fill_mode='constant', fill_value=255.0, interpolation='bilinear'),
    layers.RandomTranslation(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1),
                             fill_mode='constant', fill_value=255.0, interpolation='nearest'),
    layers.RandomRotation(factor=(-ROTATION_FACTOR, ROTATION_FACTOR),
                          fill_mode='constant', fill_value=255.0, interpolation='nearest'),
], name="data_augmentation")

class DataGenerator(keras.utils.Sequence):
    """ Generates data with augmentation """
    def __init__(self, x, label, x_real, label_real_dict, augmentation_model, batch_size=32, shuffle=True):
        super().__init__()
        self.x = x
        self.label = label
        self.x_real = x_real
        self.label_real_dict = label_real_dict
        self.augmentation_model = augmentation_model
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        """ Denotes the number of batches per epoch """
        return int(np.floor(len(self.x) / self.batch_size))

    def __getitem__(self, index):
        """ Generate one batch of data """
        start_idx = index * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.x))
        actual_batch_size = end_idx - start_idx

        x1_batch = np.array(self.x[start_idx:end_idx], dtype=np.float32)
        label_batch = np.array(self.label[start_idx:end_idx])

        # x2_batch needs to be generated based on pairs
        x2_batch = np.empty((actual_batch_size, 90, 90, 1), dtype=np.float32)
        y_batch = np.zeros((actual_batch_size, 1), dtype=np.float32)

        # Apply augmentation if training/augmentation model exists
        if self.shuffle and self.augmentation_model is not None:
             # Assume input is [0, 255]
            x1_batch_augmented = self.augmentation_model(x1_batch, training=True).numpy()
        else:
            x1_batch_augmented = x1_batch

        # Generate pairs
        for i, l in enumerate(label_batch):
            # Ensure proper key string format
            if isinstance(l, np.ndarray):
                match_key = ''.join(l.astype(str)).zfill(6)
            else:
                match_key = str(l).zfill(6)

            if random.random() > 0.5:
                # Positive pair
                 if match_key in self.label_real_dict:
                    x2_batch[i] = self.x_real[self.label_real_dict[match_key]]
                    y_batch[i] = 1.0
                 else:
                    self._create_negative_pair(i, match_key, x2_batch, y_batch)
            else:
                # Negative pair
                self._create_negative_pair(i, match_key, x2_batch, y_batch)

        # Normalize
        x1_normalized = x1_batch_augmented.astype(np.float32) / 255.0
        x2_normalized = x2_batch.astype(np.float32) / 255.0

        return (x1_normalized, x2_normalized), y_batch

    def _create_negative_pair(self, i, match_key, x2_batch, y_batch):
        while True:
            unmatch_key, unmatch_idx = random.choice(list(self.label_real_dict.items()))
            if unmatch_key != match_key:
                break
        x2_batch[i] = self.x_real[unmatch_idx]
        y_batch[i] = 0.0

    def on_epoch_end(self):
        if self.shuffle:
            indices = np.arange(len(self.x))
            np.random.shuffle(indices)
            self.x = self.x[indices]
            self.label = self.label[indices]

def load_and_create_generators(data_dir, batch_size=32, validation_split=0.1):
    """
    Loads data from data_dir (expecting x_real.npz, y_real.npy etc inside)
    Returns train_gen, val_gen
    """
    try:
        x_real = np.load(os.path.join(data_dir, "x_real.npz"))['data']
        y_real = np.load(os.path.join(data_dir, "y_real.npy"))
        x_easy = np.load(os.path.join(data_dir, "x_easy.npz"))['data']
        y_easy = np.load(os.path.join(data_dir, "y_easy.npy"))
        x_medium = np.load(os.path.join(data_dir, "x_medium.npz"))['data']
        y_medium = np.load(os.path.join(data_dir, "y_medium.npy"))
        x_hard = np.load(os.path.join(data_dir, "x_hard.npz"))['data']
        y_hard = np.load(os.path.join(data_dir, "y_hard.npy"))
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Checking provided path: {data_dir}")
        raise e

    # Combine training data
    x_data = np.concatenate([x_easy, x_medium, x_hard], axis=0)
    label_data = np.concatenate([y_easy, y_medium, y_hard], axis=0)

    # Label Dictionary
    label_real_dict = {}
    for i, y in enumerate(y_real):
        if isinstance(y, np.ndarray):
            key = ''.join(y.astype(str)).zfill(6)
        else:
            key = str(y).zfill(6)
        label_real_dict[key] = i

    # Split
    x_train, x_val, label_train, label_val = train_test_split(x_data, label_data, test_size=validation_split)

    # Create Generators
    # Train: With augmentation
    train_gen = DataGenerator(x_train, label_train, x_real, label_real_dict, data_augmentation, batch_size=batch_size, shuffle=True)
    # Val: No augmentation
    val_gen = DataGenerator(x_val, label_val, x_real, label_real_dict, None, batch_size=batch_size, shuffle=False)

    return train_gen, val_gen, label_real_dict
