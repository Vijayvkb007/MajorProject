try:
    import tensorflow as tf
    from simple_network import SimpleNetwork
except ImportError as e:
    print(f"Import Error: {e}")
    import sys
    sys.exit(1)

def verify():
    print("Instantiating SimpleNetwork...")
    model = SimpleNetwork()
    print("Model instantiated.")

    print(f"Built: {model.built}")
    print(f"Layers: {len(model.layers)}")

    for i, layer in enumerate(model.layers):
        print(f"Layer {i}: {layer.name}, Weights: {len(layer.get_weights())}")

    print("Getting weights...")
    weights = model.get_weights()
    print(f"Total weight arrays: {len(weights)}")

    # Simulate partial logic from TFModelPersistor
    layer_weights_dict = {layer.name: layer.get_weights() for layer in model.layers}
    print(f"Layer dict keys: {list(layer_weights_dict.keys())}")

    if len(weights) == 0:
        print("FAIL: Model has no weights!")
        import sys; sys.exit(1)

    print("SUCCESS: Model seems ok.")

if __name__ == "__main__":
    verify()
