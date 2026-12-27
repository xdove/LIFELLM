#!/bin/bash
#DSUB -n  inf_combine_1029
#DSUB -A root.project.P24Z32400N0015_tmp
#DSUB -R 'cpu=24;gpu=1;mem=18000'
#DSUB -eo log5/%J.%I.err.log
#DSUB -oo log5/%J.%I.out.log
####DSUB -pn cyclone001-agent-29
source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
# module load libs/openblas/0.3.18_kgcc9.3.1
module load compilers/gcc/12.2.0
module load compilers/cuda/11.8.0
module load libs/cudnn/8.2.1_cuda11.3
module load libs/nccl/2.17.1-1_cuda11.0
source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
export LD_PRELOAD=/home/share/huadjyin/home/xiaodefu/.conda/envs/BioLLM/lib/python3.9/site-packages/sklearn/__check_build/../../scikit_learn.libs/libgomp-d22c30c5.so.1.0.0
export PATH="$PATH:/home/share/huadjyin/home/xiaodefu/.conda/envs/genomix/bin"
source activate /home/share/huadjyin/home/xiaodefu/.conda/envs/genomix



JOB_ID=${BATCH_JOB_ID}
NODEFILE=log5/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
HOST=`hostname`
flock -x ${NODEFILE} -c "echo ${HOST} >> ${NODEFILE}"
MASTER_IP=`head -n 1 ${NODEFILE}`
echo $MASTER_IP
# rm $NODEFILE
mkdir -p /tmp/dove/.triton/cache
export TRITON_CACHE_DIR='/tmp/dove/.triton/cache'

CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=1 --master_port=30345  run_variant_dependency.py #indentify_motif.py #inference_function.py #run_variant_gpn.py #inference_function.py #run_variant_gpn_causal.py # 
# torchrun --nproc_per_node=4 run_omicformer_train_using_dataset.py
# dsub -s run_omicformer_single_launch.sh
# nohup python run_omicformer_train.py > train.log &
# nohup CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 run_omicformer_train.py > train.log