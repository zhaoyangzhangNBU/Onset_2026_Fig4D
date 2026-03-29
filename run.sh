#!/bin/bash
#SBATCH -N 1
#SBATCH -n 5
#SBATCH -M swarm
#SBATCH -p gpu 
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
export MODULEPATH=/dat01/paraai_test/software/modulefiles:$MODULEPATH
module load nvidia/cuda/10.2
./0.out $1 
