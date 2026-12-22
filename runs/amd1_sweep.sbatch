#!/bin/bash
#SBATCH --partition=tareas
#SBATCH --job-name=t4_repair5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --output=runs/amd1_repair_t5/sweep_%j.log
cd $HOME/T4exps_clean
OPT="--jobs 15 --bin $HOME/t4probe/bsg_repair/BSG_CLP --inst-dir $HOME/t4probe/bsg_algo"
python3 -u runs/amd1_sweep.py check $OPT && \
python3 -u runs/amd1_sweep.py sweep $OPT
