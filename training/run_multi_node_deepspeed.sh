#!/bin/bash                                                                     
#DSUB -n job_genomix_ds
#DSUB --job_type cosched
#DSUB -R "cpu=48;gpu=4"
#DSUB -N 2
#DSUB -A root.project.P24Z10200N0978
#DSUB -eo tmp/%J.%I.err.log
#DSUB -oo tmp/%J.%I.out.log
#DSUB -postH "/home/share/huadjyin/home/baiyong01/projects/genomix/training/deepspeed/post_hook.sh > /tmp/gputest.log 2>&1"

source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
module purge
## module load libs/openblas/0.3.18_kgcc9.3.1
module load compilers/gcc/12.2.0
module load compilers/cuda/11.8.0
module load libs/cudnn/8.2.1_cuda11.3
module load tools/pdsh/2.9.0
## module load libs/nccl/2.17.1-1_cuda11.0
module load libs/nccl/2.16.5-1_cuda11.8
## source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
source activate /home/share/huadjyin/home/baiyong01/.conda/envs/py10

##Config NCCL
export NCCL_NET=IB
export NCCL_SHM_DISABLE=1
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_NTHREADS=8
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
export NCCL_DEBUG=INFO
## export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1

###Set Start Path
JOB_PATH=${HOME}/projects/genomix/training/

##Get nodefile and master_addr
JOB_ID=${BATCH_JOB_ID}
NODEFILE=tmp/${JOB_ID}.nodefile
cat ${CCS_ALLOC_FILE} > tmp/${JOB_ID}.CCS_ALLOC_FILE

cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${NODEFILE}
MASTER_ADDR=`head -n 1 ${NODEFILE} | awk '{print $1}'`

NUM_GPUS=4
NUM_NODES=`cat ${NODEFILE} | wc -l`
MASTER_PORT=$(shuf -n 1 -i 10000-65535)
LR=6e-4
export WANDB_DISABLED=true

echo HOTNAME=`hostname`
echo MASTER_PORT=$MASTER_PORT #30342
echo NUM_GPUS=$NUM_GPUS
echo NUM_NODES=$NUM_NODES
echo MASTER_ADDR=$MASTER_ADDR   

# \cp .deepspeed_env.bak .deepspeed_env
export PATH=/bin:$PATH
export PDSH_SSH_ARGS_APPEND=" -o StrictHostKeyChecking=no -o BatchMode=yes "

export TMPDIR='/tmp'
mkdir -p /tmp/.triton/cache
## chmod 777 /tmp/.triton/cache
export TRITON_CACHE_DIR='/tmp/.triton/cache'

cd ${JOB_PATH}
##
## kill -9 `nvidia-smi | grep python | head -1 | awk '{print $5}'
## dsub -s run_multi_node_deepspeed.sh

deepspeed --master_addr=$MASTER_ADDR  --num_nodes=$NUM_NODES --num_gpus=$NUM_GPUS --hostfile $NODEFILE --master_port $MASTER_PORT --no_ssh_check train_causallm.py \