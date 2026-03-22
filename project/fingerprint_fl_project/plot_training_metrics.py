import json
import matplotlib.pyplot as plt
import glob
import os
import numpy as np

def load_metrics(workspace_dir):
    client_files = glob.glob(os.path.join(workspace_dir, "site-*", "client_training_metrics.json"))
    data = {}

    for cf in client_files:
        client_name = os.path.basename(os.path.dirname(cf))
        try:
            with open(cf, 'r') as f:
                metrics = json.load(f)
                data[client_name] = metrics
        except Exception as e:
            print(f"Error loading {cf}: {e}")

    return data

def plot_metrics(data, output_dir):
    if not data:
        print("No metric data found!")
        return

    # Using index as round number because 'round' in file is 'unknown'

    # Plot Loss
    plt.figure(figsize=(10, 6))
    for client, metrics in data.items():
        client_loss = []
        client_rounds = []
        for i, m in enumerate(metrics):
            if m and m['loss']:
                # loss is a list per epoch. Using last epoch as round loss
                client_loss.append(m['loss'][-1])
                client_rounds.append(i + 1) # 1-based round index for plot

        plt.plot(client_rounds, client_loss, marker='o', label=f"{client} Loss")

    plt.title("Training Loss per Round")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_loss.png"))
    print(f"Saved {os.path.join(output_dir, 'training_loss.png')}")
    plt.close()

    # Plot Accuracy
    plt.figure(figsize=(10, 6))
    for client, metrics in data.items():
        client_acc = []
        client_rounds = []
        for i, m in enumerate(metrics):
            if m and m['accuracy']:
                client_acc.append(m['accuracy'][-1])
                client_rounds.append(i + 1)

        plt.plot(client_rounds, client_acc, marker='s', linestyle='--', label=f"{client} Accuracy")

    plt.title("Training Accuracy per Round")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_accuracy.png"))
    print(f"Saved {os.path.join(output_dir, 'training_accuracy.png')}")
    plt.close()

    # Plot Server Model Accuracy (Global Acc)
    plt.figure(figsize=(10, 6))
    for client, metrics in data.items():
        client_global_acc = []
        client_rounds = []
        for i, m in enumerate(metrics):
            if m and 'global_accuracy' in m:
                client_global_acc.append(m['global_accuracy'])
                client_rounds.append(i + 1)

        if client_global_acc:
             plt.plot(client_rounds, client_global_acc, marker='^', linestyle='-', label=f"{client} Global Model Acc")

    plt.title("Server Model Accuracy (Evaluated on Clients)")
    plt.xlabel("Round")
    plt.ylabel("Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "server_accuracy.png"))
    print(f"Saved {os.path.join(output_dir, 'server_accuracy.png')}")
    plt.close()

if __name__ == "__main__":
    WORKSPACE = "workspace"
    OUTPUT_DIR = "."

    print("Loading metrics...")
    data = load_metrics(WORKSPACE)

    print("Plotting...")
    plot_metrics(data, OUTPUT_DIR)
