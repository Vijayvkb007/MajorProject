import numpy as np
import tensorflow as tf
from nvflare.app_common.abstract.learner_spec import Learner
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable, make_reply, ReturnCode
from nvflare.apis.dxo import DXO, DataKind, from_shareable, MetaKey
from nvflare.app_opt.tf.utils import flat_layer_weights_dict, unflat_layer_weights_dict
from siamese_network import SiameseNetwork
from data_generator import load_and_create_generators
import os

class FingerprintLearner(Learner):
    def __init__(self, dataset_path, epochs=1, batch_size=32):
        super().__init__()
        self.dataset_path = dataset_path
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.train_gen = None
        self.val_gen = None

    def initialize(self, parts: dict, fl_ctx: FLContext):
        self.log_info(fl_ctx, "Initializing Siamese Network...")
        self.model = SiameseNetwork()
        self.model.compile(optimizer='adam',
                           loss='binary_crossentropy',
                           metrics=['accuracy'])

        # Load data
        try:
            # dataset_path is passed as argument, e.g. "{WORKSPACE}/../../data/"
            # However, DataGenerator expects a directory containing x_real.npz etc.
            # If dataset_path points to `dataset.npz` (old), we need to change it.
            # Assuming config passes the directory now.

            # Resolve path if it's relative to workspace
            # NVFlare usually handles {WORKSPACE} replacement in config, but if it's a relative path from there...
            # Python's working directory in NVFlare simulator depends on the run layout.
            # Usually we pass absolute paths or relative to some known root.
            # Let's assume the config provides a valid path to the directory containing the .npz files.

            if not os.path.exists(self.dataset_path):
                 self.log_error(fl_ctx, f"Dataset path does not exist: {self.dataset_path}")

            self.train_gen, self.val_gen, _ = load_and_create_generators(self.dataset_path, batch_size=self.batch_size)
            self.log_info(fl_ctx, f"Data Generators created. Train batches: {len(self.train_gen)}")

        except Exception as e:
            self.log_error(fl_ctx, f"Error loading data: {e}")

    def train(self, shareable: Shareable, fl_ctx: FLContext, abort_signal) -> Shareable:
        if self.model is None:
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)

        # Retrieve weights from shareable
        try:
            dxo = from_shareable(shareable)
            weights = dxo.data

            if isinstance(weights, dict):
                 layer_weights = unflat_layer_weights_dict(weights)
                 # SiameseNetwork built with nested models (feature_extractor, head)
                 # The weights dict keys will be like "feature_extractor/conv2d/kernel:0" or just layer names depending on how flat_layer_weights_dict works.
                 # `flat_layer_weights_dict` iterates model.layers.
                 # model.layers in SiameseNetwork includes 'feature_extractor' (Model) and 'classification_head' (Model).
                 # Keras model.get_weights() returns a flat list of all trainable weights recursively.
                 # BUT `layer.get_weights()` on a sub-model layer returns that sub-model's weights.
                 # If `flat_layer_weights_dict` was used on the server on the `SiameseNetwork` instance:
                 # It calls `layer.get_weights()` for each layer in `SiameseNetwork.layers`.
                 # The layers are: FeatureExtractor (Model), ClassificationHead (Model), Subtract (Layer).
                 # So we get: {'feature_extractor': [weights...], 'classification_head': [weights...]}
                 # Wait, `flat_layer_weights_dict` produces {layer_name: [weights]}

                 for layer_name, w_list in layer_weights.items():
                     try:
                         layer = self.model.get_layer(name=layer_name)
                         layer.set_weights(w_list)
                     except Exception as e:
                         # self.log_warning(fl_ctx, f"Could not set weights for layer {layer_name}: {e}")
                         pass
            else:
                 # Fallback if list
                 self.model.set_weights(weights)

        except Exception as e:
            self.log_info(fl_ctx, f"No initial weights found or error loading: {e}. using random initialization.")

        # Train

        # 1. Evaluate Gloval Model (Server Accuracy)
        global_acc = 0.0
        global_loss = 0.0
        if self.val_gen:
            try:
                global_loss, global_acc = self.model.evaluate(self.val_gen, verbose=0)
                self.log_info(fl_ctx, f"Global Model Validation: Acc={global_acc:.4f}, Loss={global_loss:.4f}")
            except Exception as e:
                self.log_warning(fl_ctx, f"Global evaluation failed: {e}")

        # Check if generators are ready
        if self.train_gen is None:
             return make_reply(ReturnCode.EXECUTION_EXCEPTION)

        # Use verbose=2 to see progress
        history = self.model.fit(self.train_gen, epochs=self.epochs, verbose=2)

        # Save metrics locally
        try:
            import json
            import os

            loss = history.history.get('loss', [])
            acc = history.history.get('accuracy', [])
            val_loss = history.history.get('val_loss', [])
            val_acc = history.history.get('val_accuracy', [])

            metric_data = {
                "round": fl_ctx.get_prop("CurrentRound", "unknown"),
                "loss": loss,
                "accuracy": acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "global_accuracy": float(global_acc),
                "global_loss": float(global_loss)
            }

            workspace = fl_ctx.get_prop("app_root")
            if not workspace:
                 workspace = os.getcwd()

            metric_file = os.path.join(workspace, "client_training_metrics.json")

            existing_data = []
            if os.path.exists(metric_file):
                with open(metric_file, 'r') as f:
                    try:
                        existing_data = json.load(f)
                    except:
                        pass
            existing_data.append(metric_data)

            with open(metric_file, 'w') as f:
                json.dump(existing_data, f, indent=4)
            self.log_info(fl_ctx, f"Saved metrics to {metric_file}")

        except Exception as e:
            self.log_error(fl_ctx, f"Failed to save metrics: {e}")

        # Get weights
        current_weights = {layer.name: layer.get_weights() for layer in self.model.layers}
        flat_weights = flat_layer_weights_dict(current_weights)

        # Create DXO
        dxo = DXO(data_kind=DataKind.WEIGHTS, data=flat_weights)
        return dxo.to_shareable()

    def validate(self, shareable: Shareable, fl_ctx: FLContext, abort_signal) -> Shareable:
        # Load weights
        try:
            dxo = from_shareable(shareable)
            weights = dxo.data
            if isinstance(weights, dict):
                 layer_weights = unflat_layer_weights_dict(weights)
                 for layer_name, w_list in layer_weights.items():
                     try:
                         layer = self.model.get_layer(name=layer_name)
                         layer.set_weights(w_list)
                     except:
                        pass
            else:
                 self.model.set_weights(weights)
        except:
             pass

        # Validate
        if self.val_gen is None:
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)

        loss, accuracy = self.model.evaluate(self.val_gen, verbose=0)

        # Return metrics
        return DXO(data_kind=DataKind.METRICS, data={'accuracy': float(accuracy), 'loss': float(loss)}).to_shareable()
