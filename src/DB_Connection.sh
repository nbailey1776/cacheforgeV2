#!/bin/bash
#BSUB -n 60
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#BSUB -o ../logs/%J.out
#BSUB -e ../logs/%J.err
#BSUB -R "rusage[mem=4.00/task]"


source ~/.bashrc
conda activate /share/csc491006f25/conda_env/HW1_env/

python3 DB_Connection.py