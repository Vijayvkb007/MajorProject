import tensorflow as tf
import os

# Set environment variable to reduce TensorFlow logging clutter
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Enable memory growth for all GPUs
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Success: Memory growth enabled for {len(gpus)} GPUs")
    except RuntimeError as e:
        print(f"Error setting memory growth: {e}")

os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit/libdevice/'
# --- ADD THIS LINE TO FIX THE ERROR ---
os.environ['XLA_FLAGS'] = '--xla_gpu_unsafe_fallback_to_driver_on_ptxas_not_found'

from SiameseNet import SiameseNetwork
from DataGenerator import train_gen, val_gen, label_real_dict

import nvflare.client as flare

WEIGHTS_PATH = "./siamese_model.weights.h5"

train_gen_local = train_gen
val_gen_local = val_gen
label_real_dict = label_real_dict

def main():
    flare.init()
    
    sys_info = flare.system_info()
    print(f"system info is: {sys_info}", flush=True)
    
    model = SiameseNetwork()
    model.build(input_shape=(None,90,90,1))
    model.compile(
        optimizer="adam", loss=tf.keras.losses.BinaryCrossentropy(from_logits=True), metrics=["accuracy"]
    )
    model.summary()
    
    # simulate separate datasets for each client by dividing the dataset
    client_name = sys_info["site_name"]
    if client_name == "site-1":
        train_gen = train_gen_local
        val_gen = val_gen_local
    elif client_name == "site-2":
        train_gen = train_gen_local
        val_gen = val_gen_local
    else:
        train_gen = train_gen_local
        val_gen = val_gen_local
        
    while flare.is_running():
        input_model = flare.receive()
        print(f"current_round={input_model.current_round}")
        
        sys_info = flare.system_info()
        print(f"system info is: {sys_info}")
        
        for k, v in input_model.params.items():
            model.get_layer(k).set_weights(v)
        
        _, test_global_acc = model.evaluate(val_gen, verbose=2)
        print(
            f"Accuracy of the received model on round {input_model.current_round} on the validation images: {test_global_acc * 100} %"
        )
        
        # training
        model.fit(train_gen, epochs=1, validation_data=val_gen)
        
        print("Finished Training")
        
        # save weights
        model.save_weights(WEIGHTS_PATH)
        
        sys_info = flare.system_info()
        print(f"system info is: {sys_info}", flush=True)
        print(f"finished round: {input_model.current_round}", flush=True)
        
        output_model = flare.FLModel(
            params={layer.name: layer.get_weights() for layer in model.layers},
            params_type="FULL",
            metrics={"accuracy": test_global_acc},
            current_round=input_model.current_round,
        )
        
        flare.send(output_model)

if __name__ == "__main__":
    print(type(train_gen), type(val_gen), type(label_real_dict))
    main()
