import numpy as np 
import tensorflow as tf 

from nvflare.app_common.abstract.learner_spec import Learner 
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import (
    Shareable, 
    make_reply, 
    ReturnCode,
)
from nvflare.apis.dxo import (
    DXO, 
    DataKind, 
    from_shareable, 
    MetaKey,
)
from nvflare.app_opt.tf.utils import (
    flat_layer_weights_dict, 
    unflat_layer_weights_dict,
)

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
        # load data 
        try:
            if not os.path.exists(self.dataset_path):
                self.log_error(fl_ctx, f"Dataset path does not exist: {self.dataset_path}")
            
            self.train_gen, self.val_gen, _ = load_and_create_generators(self.dataset_path, batch_size=self.batch_size)
            self.log_info(fl_ctx, f"Data Generator created. Train batches: {len(self.train_gen)}")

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
                layers_weights = unflat_layer_weights_dict(weights)
                
                for layer_name, w_list in layers_weights.items():
                    try:
                        layer = self.model.get_layer(name=layer_name)
                        layer.set_weights(w_list)
                    except Exception as e:
                        self.log_warning(fl_ctx, f"Could not set weights for layer {layer_name}: {e}")
            else:
                self.model.set_weights(weights)
        except Exception as e:
            self.log_info(fl_ctx, f"No initial weights found / error loading : {e}. Using random initialization (standards).")

        # Train
        # 1. Evaluate global model (server accuracy)
        global_acc = 0.0
        global_loss = 0.0
        
        if self.val_gen:
            try:
                global_loss, global_acc = self.model.evaluate(self.val_gen, verbose=0)
                self.log_info(fl_ctx, f"Global Model Validation: Accuracy: {global_acc:.4f}, Loss: {global_loss:.4f}")
            except Exception as e:
                self.log_warning(fl_ctx, f"Global evaluation failed: {e}")

        # check generators
        if self.train_gen is None:
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)
        
        # verbose = 2, to see progress
        history = self.model.fit(self.trian_gen, epochs=self.epochs, verbose=2)

        try:
            import json
            import os

            loss = history.history.get("loss", [])
            acc = history.history.get("accuracy", [])
            val_loss = history.history.get("val_loss", [])
            val_acc = history.history.get("val_accuracy", [])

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

        dxo = DXO(data_kind=DataKind.WEIGHTS, data=flat_weights)
        return dxo.to_shareable()

    def validate(self, shareable: Shareable, fl_ctx: FLContext, abort_signal) -> Shareable:
        try:
            dxo = from_shareable(shareable)
            weights = dxo.data
            if isinstance(weights, dict):
                layer_weights = unflat_layer_weights_dict(weights)
                for layer_name, w_list in layer_weights.items():
                    try:
                        layer=self.model.get_layer(name=layer_name)
                        layer.set_weights(w_list)
                    except:
                        pass
            else:
                self.model.set_weights(weights)
        except:
            pass

        if self.val_gen is None:
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)

        loss, acc = self.model.evaluate(self.val_gen, verbose=0)
        return DXO(data_kind=DataKind.METRICS, data={"accuracy": float(acc), "loss": float(loss)}).to_shareable()

