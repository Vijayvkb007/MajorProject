import tensorflow as tf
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
        # Output shape will be (None, 22, 22, 22) depends on input

class ClassificationHead(models.Sequential):
    """ The classification head for each model """
    def __init__(self, input_shape, name="classification_head"):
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

        # Dummy call to build feature extractor and get output shape
        dummy_input = tf.zeros((1,) + input_shape)
        dummy_out = self.feature_extractor(dummy_input)
        feature_output_shape = dummy_out.shape[1:]

        self.head = ClassificationHead(feature_output_shape)
        self.substract = layers.Subtract()

        # Build the model explicitly to ensure weights are created
        self.build((None,) + input_shape)

    def call(self, inputs):
        # inputs should be a list or tuple of [input_1, input_2]
        # BUT standard fit() passes x as a single structure.
        # If using DataGenerator that returns ((x1, x2), y), standard Keras fit might pass a list [x1, x2]?
        # Let's handle both list and tuple
        if isinstance(inputs, dict):
             input_1 = inputs['input_1']
             input_2 = inputs['input_2']
        elif isinstance(inputs, (list, tuple)):
            input_1, input_2 = inputs
        else:
             # Assume inputs is stacked (batch, 2, 90, 90, 1)? No, generator returns tuple.
             # Keras handles list of inputs.
             raise ValueError(f"Unexpected input format: {type(inputs)}")

        features_1 = self.feature_extractor(input_1)
        features_2 = self.feature_extractor(input_2)
        difference = self.substract([features_1, features_2])
        prediction = self.head(difference)
        return prediction

    def get_config(self):
        return {"input_shape": self._input_shape}

    def build_and_summarize(self):
        x1 = layers.Input(shape=self._input_shape)
        x2 = layers.Input(shape=self._input_shape)
        # We need to construct a model that takes [x1, x2] to summary
        # self.call([x1, x2])
        # But we can just use self.summary() if built?
        super().summary()
