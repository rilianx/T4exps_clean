#!/bin/bash
#SBATCH --partition=tareas
#SBATCH --job-name=t4_replay5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --output=runs/amd1_repair_t5/replay_%j.log
cd $HOME/T4exps_clean
OPT="--jobs 15 --bin $HOME/t4probe/bsg_repair/BSG_CLP --inst-dir $HOME/t4probe/bsg_algo --tolerance 0.008"
# Tanda 1 (job 81): --arms base,lucb.  Tanda 2: los mismos con el posterior exacto
python3 -u runs/amd1_replay.py run $OPT --arms basex,lucbx
