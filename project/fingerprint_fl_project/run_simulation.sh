#!/bin/bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/jobs/fingerprint_job/app/custom
# Force CPU to avoid OOM on single GPU with multiple clients
export CUDA_VISIBLE_DEVICES=-1
# Activate venv
source ../../venv/bin/activate

# Run simulation
nvflare simulator -w ./workspace -n 2 -t 2 jobs/fingerprint_job
