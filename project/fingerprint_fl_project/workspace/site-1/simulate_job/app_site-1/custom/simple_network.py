import tensorflow as tf

class SimpleNetwork(tf.keras.Sequential):
    def __init__(self, input_shape=(32, 32, 3), num_classes=10):
        super(SimpleNetwork, self).__init__([
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(num_classes)
        ])
        self._input_shape = input_shape
        # Trigger build just in case, though Input layer handles it
        # self.build(input_shape=(None,) + input_shape)
        # Sequential with Input layer is automatically built.
