import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.models import Model
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import matplotlib.pyplot as plt  # <-- Added for visualization

# --- [Your existing code for loading data] ---
# (Assuming file paths are correct)
try:
    x_real = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_real.npz")['data']
    y_real = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_real.npy")
    x_easy = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_easy.npz")['data']
    y_easy = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_easy.npy")
    x_medium = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_medium.npz")['data']
    y_medium = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_medium.npy")
    x_hard = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/x_hard.npz")['data']
    y_hard = np.load("/home/vijay/Desktop/MajorProject/wsl/src/dataset/y_hard.npy")
    
    print("Data loaded successfully.")
    print(f"x_real shape: {x_real.shape}, y_real shape: {y_real.shape}")
    print(f"x_data (easy, medium, hard) shapes: {x_easy.shape}, {x_medium.shape}, {x_hard.shape}")

except FileNotFoundError:
    print("Error: One or more data files not found.")
    print("Please check the file paths.")
    # As a fallback for demonstration, create dummy data
    print("Creating dummy data to proceed...")
    x_real = np.random.rand(100, 90, 90, 1) * 255
    y_real = np.array([str(i).zfill(6) for i in range(100)])
    x_easy = np.random.rand(200, 90, 90, 1) * 255
    y_easy = np.array([str(i % 100).zfill(6) for i in range(200)])
    x_medium = np.random.rand(200, 90, 90, 1) * 255
    y_medium = np.array([str(i % 100).zfill(6) for i in range(200)])
    x_hard = np.random.rand(200, 90, 90, 1) * 255
    y_hard = np.array([str(i % 100).zfill(6) for i in range(200)])


# --- [Your existing code for Train Test Split] ---
x_data = np.concatenate([x_easy, x_medium, x_hard], axis=0)
label_data = np.concatenate([y_easy, y_medium, y_hard], axis=0)
x_train, x_val, label_train, label_val = train_test_split(x_data, label_data, test_size=0.1)

print(f"\nTraining data: {x_train.shape}, {label_train.shape}")
print(f"Validation data: {x_val.shape}, {label_val.shape}")

# --- [Your existing code for Augmentation] ---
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


# --- [Your existing Data Generator class] ---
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
            # Note: The augmentation model expects inputs in [0, 255] range
            x1_batch_augmented = self.augmentation_model(x1_batch, training=True).numpy()
        else:
            x1_batch_augmented = x1_batch

        # Generate pairs
        for i, l in enumerate(label_batch):
            # Ensure label 'l' is treated as a string key
            # Your original code handles this by joining, which works if 'l' is an array
            # If 'l' is already a string (from y_easy etc.), just use it
            if isinstance(l, np.ndarray):
                match_key = ''.join(l.astype(str)).zfill(6)
            else:
                match_key = str(l).zfill(6)

            if random.random() > 0.5:
                # Positive pair (match)
                if match_key in self.label_real_dict:
                    x2_batch[i] = self.x_real[self.label_real_dict[match_key]]
                    y_batch[i] = 1.0
                else:
                    # Fallback: if key not found, create a negative pair
                    self._create_negative_pair(i, match_key, x2_batch, y_batch)
            else:
                # Negative pair (no match)
                self._create_negative_pair(i, match_key, x2_batch, y_batch)

        # Normalize and return as tuple (not list)
        x1_normalized = x1_batch_augmented.astype(np.float32) / 255.0
        x2_normalized = x2_batch.astype(np.float32) / 255.0
        
        # Return as tuple: ((input1, input2), labels)
        return (x1_normalized, x2_normalized), y_batch

    def _create_negative_pair(self, i, match_key, x2_batch, y_batch):
        """ Helper to create a negative pair """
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
            
# --- [Your existing code for Label Dictionary] ---
label_real_dict = {}
for i, y in enumerate(y_real):
    # Ensure key is a string
    if isinstance(y, np.ndarray):
        key = ''.join(y.astype(str)).zfill(6)
    else:
        key = str(y).zfill(6)
        
    label_real_dict[key] = i

print(f"\nCreated label_real_dict with {len(label_real_dict)} entries.")

# --- [Your existing code for creating generators] ---
train_gen = DataGenerator(x_train, label_train, x_real, label_real_dict, data_augmentation, shuffle=True)
val_gen = DataGenerator(x_val, label_val, x_real, label_real_dict, None, shuffle=False)

print("Data generators created.")


# --- [NEW VISUALIZATION CODE] ---
if __name__ == "__main__":
    
    def visualize_generator_batch(gen, title="Generator Batch Visualization", n_examples=5):
        """
        Fetches one batch from the generator and plots n_examples pairs.
        """
        try:
            # Get one batch of data
            (x1_batch, x2_batch), y_batch = gen[0]
            print(f"\n--- {title} ---")
            print(f"Batch shapes: x1: {x1_batch.shape}, x2: {x2_batch.shape}, y: {y_batch.shape}")
            
            # Create a figure to display the examples
            fig, axes = plt.subplots(n_examples, 2, figsize=(8, n_examples * 4))
            fig.suptitle(title, fontsize=16)
            
            for i in range(n_examples):
                if i >= len(x1_batch):
                    break # Avoid error if batch is smaller than n_examples
                    
                img1 = x1_batch[i]
                img2 = x2_batch[i]
                label = y_batch[i][0] # Get scalar value from (1,) array
                
                label_str = "MATCH (y=1.0)" if label == 1.0 else "NO MATCH (y=0.0)"
                
                # Squeeze the channel dimension (90, 90, 1) -> (90, 90) for grayscale plotting
                img1_squeezed = np.squeeze(img1)
                img2_squeezed = np.squeeze(img2)

                # Plot Altered/Augmented Image (x1)
                axes[i, 0].imshow(img1_squeezed, cmap='gray', vmin=0.0, vmax=1.0)
                axes[i, 0].set_title(f"Pair {i+1}: Altered/Augmented (x1)")
                axes[i, 0].axis('off')
                
                # Plot Real Image (x2)
                axes[i, 1].imshow(img2_squeezed, cmap='gray', vmin=0.0, vmax=1.0)
                axes[i, 1].set_title(f"Real (x2) \nLabel: {label_str}")
                axes[i, 1].axis('off')
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for suptitle
            plt.savefig(f"{title}_Image.png")
            plt.show()
            
        except (ValueError, IndexError) as e:
            print(f"Could not visualize generator '{title}'.")
            if len(gen) == 0:
                print("Error: The generator is empty. This might be due to a batch_size larger than the src/dataset.")
            else:
                print(f"An error occurred: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during visualization: {e}")


    # --- Check the Training Generator (with augmentations) ---
    visualize_generator_batch(train_gen, title="Training Generator (With Augmentation)", n_examples=5)
    
    # --- Check the Validation Generator (no augmentations) ---
    visualize_generator_batch(val_gen, title="Validation Generator (No Augmentation)", n_examples=5)
