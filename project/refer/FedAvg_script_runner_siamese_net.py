from src.SiameseNet import SiameseNetwork

from nvflare.app_opt.tf.job_config.fed_avg import FedAvgJob
from nvflare.job_config.script_runner import FrameworkType, ScriptRunner

if __name__ == "__main__":
    n_clients = 3
    num_rounds = 2
    train_script = "src/SiameseNet_fl.py"

    job = FedAvgJob(name="siamese-net_fedavg", n_clients=n_clients, num_rounds=num_rounds, initial_model=SiameseNetwork())

    # Add clients
    for i in range(n_clients):
        executor = ScriptRunner(
            script=train_script,
            script_args="",  # f"--batch_size 32 --data_path /tmp/data/site-{i}"
            framework=FrameworkType.TENSORFLOW,
        )
        job.to(executor, f"site-{i + 1}")

    # job.export_job("/tmp/nvflare/jobs/job_config")
    job.simulator_run("/tmp/nvflare/jobs/workdir", gpu="0")
