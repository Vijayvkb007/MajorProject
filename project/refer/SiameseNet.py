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

from keras import layers, models

class FeatureExtractor(models.Sequential):
    """ The Shared CNN base that extracts features """
    def __init__(self, input_shape=(90,90,1), name="feature_extractor"):
        super().__init__(name=name)
        self.add(layers.Input(shape=input_shape))
        self.add(layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'))
        self.add(layers.MaxPooling2D(pool_size=2))
        self.add(layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'))
        self.add(layers.MaxPooling2D(pool_size=2))
        # Output shape will be (None, 22, 22, 22)

class ClassificationHead(models.Sequential):
    """ The classification head for each model (Not so useful, as it will be dropped out) """
    def __init__(self, input_shape=(22,22,32), name="classification_head"):
        super().__init__(name=name)
        self.add(layers.Input(shape=input_shape))
        self.add(layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'))
        self.add(layers.MaxPooling2D(pool_size=2))
        self.add(layers.Flatten())
        self.add(layers.Dense(64, activation='relu'))
        self.add(layers.Dense(1, activation='sigmoid')) # Verification output

class SiameseNetwork(models.Model):
    """ The combination of both above model """
    def __init__(self, input_shape=(90,90,1)):
        super().__init__()
        self._input_shape = input_shape
        self.feature_extractor = FeatureExtractor(input_shape)
        feature_output_shape = self.feature_extractor.output_shape[1:]
        self.head = ClassificationHead(feature_output_shape)
        self.substract = layers.Subtract()
        
    def call(self, inputs):
        input_1, input_2 = inputs
        features_1 = self.feature_extractor(input_1)
        features_2 = self.feature_extractor(input_2)
        difference = self.substract([features_1, features_2])
        prediction = self.head(difference)
        return prediction
    
    def build_and_summarize(self):
        x1 = layers.Input(shape=self._input_shape)
        x2 = layers.Input(shape=self._input_shape)
        summary_model = models.Model(inputs=[x1, x2], outputs=self.call([x1, x2]), name="siamese_network")
        summary_model.summary()

if __name__ == "__main__":
    siamese_net = SiameseNetwork(input_shape=(90, 90, 1))
    siamese_net.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])
    siamese_net.build_and_summarize()
