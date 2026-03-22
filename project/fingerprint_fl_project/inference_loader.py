import tensorflow as tf
import numpy as np
import os
import sys

# Add custom folder to path to import SiameseNetwork
sys.path.append(os.path.join(os.getcwd(), 'jobs/fingerprint_job/app/custom'))

from siamese_network import SiameseNetwork

def load_simulated_model(weights_path):
    """
    Loads the Siamese Network and weights from the simulation output.
    """
    print(f"Loading weights from: {weights_path}")

    # 1. Initialize the model architecture
    model = SiameseNetwork()

    # 2. Build the model (needed to initialize weights structure before loading)
    # The input shape matches what we defined in __init__ (90, 90, 1)
    # SiameseNetwork call expects a list of two inputs, but build() is often called with single input shape tuple
    # for the whole model list. However, our SiameseNetwork.call expects two inputs.
    # To properly build it for weight loading, we can run a dummy prediction.
    dummy_x = tf.zeros((1, 90, 90, 1))
    _ = model([dummy_x, dummy_x])

    # 3. Load Weights
    # NVFlare TFModelPersistor typically saves weights using model.save_weights() in H5 format
    try:
        model.load_weights(weights_path)
        print("Weights loaded successfully!")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return None

    return model

def predict_match(model, image1, image2):
    """
    Predicts if image1 and image2 are a match.
    Images should be shape (90, 90, 1) and normalized [0, 1].
    """
    # Add batch dimension
    img1_batch = np.expand_dims(image1, axis=0) # (1, 90, 90, 1)
    img2_batch = np.expand_dims(image2, axis=0)

    prediction = model.predict([img1_batch, img2_batch], verbose=0)
    score = prediction[0][0]

    is_match = score > 0.5
    print(f"Similarity Score: {score:.4f} -> {'MATCH' if is_match else 'NO MATCH'}")
    return is_match, score

if __name__ == "__main__":
    # Path to the model saved by NVFlare Simulator
    # Usually in workspace/server/simulate_job/app_server/
    # We find it using the earlier command
    SIMULATION_MODEL_PATH = "workspace/server/simulate_job/app_server/tf_model.weights.h5"

    if not os.path.exists(SIMULATION_MODEL_PATH):
        print(f"Model file not found at {SIMULATION_MODEL_PATH}")
        print("Did you run the simulation successfully?")
        sys.exit(1)

    model = load_simulated_model(SIMULATION_MODEL_PATH)

    if model:
        print("\n--- Running Inference Test ---")
        # Create dummy data for demonstration
        img_a = np.random.rand(90, 90, 1).astype(np.float32)
        img_b = np.random.rand(90, 90, 1).astype(np.float32) # Randomly different
        img_c = img_a + np.random.normal(0, 0.01, (90, 90, 1)).astype(np.float32) # Similar

        print("Test 1: Random pair (Expect NO MATCH)")
        predict_match(model, img_a, img_b)

        print("\nTest 2: Similar pair (Expect MATCH - assuming model trained well)")
        predict_match(model, img_a, img_c)
