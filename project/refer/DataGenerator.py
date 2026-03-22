import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.models import Model
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

x_real = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_real.npz")['data']
y_real = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_real.npy")
x_easy = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_easy.npz")['data']
y_easy = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_easy.npy")
x_medium = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_medium.npz")['data']
y_medium = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_medium.npy")
x_hard = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_hard.npz")['data']
y_hard = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_hard.npy")


# Train Test Split
x_data = np.concatenate([x_easy, x_medium, x_hard], axis=0)
label_data = np.concatenate([y_easy, y_medium, y_hard], axis=0)

x_train, x_val, label_train, label_val = train_test_split(x_data, label_data, test_size=0.1)

# Augmentation
ROTATION_FACTOR = 30 * (math.pi / 180)

data_augmentation = keras.Sequential([
    layers.Input(shape=(90, 90, 1)),
    layers.RandomGaussianBlur(kernel_size=3, sigma=(0.0, 0.5)),
    # scale 0.9-1.1 is equivalent to +/- 10% zoom
    layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1),
                     fill_mode='constant', fill_value=255.0, interpolation='bilinear'),
    # translate -10% to +10%
    layers.RandomTranslation(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1),
                            fill_mode='constant', fill_value=255.0, interpolation='nearest'),
    # rotate -30 to +30 degrees
    layers.RandomRotation(factor=(-ROTATION_FACTOR, ROTATION_FACTOR),
                         fill_mode='constant', fill_value=255.0, interpolation='nearest'),
], name="data_augmentation")

# Data Generator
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
        
        x2_batch = np.empty((actual_batch_size, 90, 90, 1), dtype=np.float32)
        y_batch = np.zeros((actual_batch_size, 1), dtype=np.float32)

        # Apply augmentation if training
        if self.shuffle and self.augmentation_model is not None:
            x1_batch_augmented = self.augmentation_model(x1_batch, training=True).numpy()
        else:
            x1_batch_augmented = x1_batch

        # Generate pairs
        for i, l in enumerate(label_batch):
            match_key = ''.join(l.astype(str)).zfill(6)

            if random.random() > 0.5:
                x2_batch[i] = self.x_real[self.label_real_dict[match_key]]
                y_batch[i] = 1.0
            else:
                while True:
                    unmatch_key, unmatch_idx = random.choice(list(self.label_real_dict.items()))
                    if unmatch_key != match_key:
                        break
                x2_batch[i] = self.x_real[unmatch_idx]
                y_batch[i] = 0.0

        # Normalize and return as tuple (not list)
        x1_normalized = x1_batch_augmented.astype(np.float32) / 255.0
        x2_normalized = x2_batch.astype(np.float32) / 255.0
        
        # Return as tuple: ((input1, input2), labels)
        return (x1_normalized, x2_normalized), y_batch
    
    def on_epoch_end(self):
        if self.shuffle:
            indices = np.arange(len(self.x))
            np.random.shuffle(indices)
            self.x = self.x[indices]
            self.label = self.label[indices]
            
# Label Dictionary Lookup Table
label_real_dict = {}

for i, y in enumerate(y_real):
    key = y.astype(str)
    key = ''.join(key).zfill(6)

    label_real_dict[key] = i

train_gen = DataGenerator(x_train, label_train, x_real, label_real_dict, data_augmentation, shuffle=True)
val_gen = DataGenerator(x_val, label_val, x_real, label_real_dict, None, shuffle=False)

if __name__ == "__main__":
    # Check the generator
    for x, y in train_gen:
        print("x1 shape:", x[0].shape, "x2 shape:", x[1].shape, "y shape:", y.shape)
        print("x1 sample:", x[0][0])
        print("x2 sample:", x[1][0])
        print("y sample:", y[0])
        break  # Just check one batch
