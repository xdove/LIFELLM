#!/bin/bash
# dsub -A root.project.P20Z10200N0170 -R 'cpu=20;gpu=0;mem=100000' -eo %J.%I.err.log -oo %J.%I.out.log -s run_dataset_gen.sh

source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
# module load libs/openblas/0.3.18_kgcc9.3.1
module load compilers/gcc/12.2.0
module load compilers/cuda/11.8.0
module load libs/cudnn/8.2.1_cuda11.3
module load libs/nccl/2.17.1-1_cuda11.0

# loading conda
# NOTE: The following line is not needed if you would like to load the python virtual environment
# source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh

# loading running environment
conda activate /home/share/huadjyin/home/baiyong01/.conda/envs/py10

# running the dataset generation script on only one node using 20 CPUs without GPU
python dataset_gen.py