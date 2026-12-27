#!/bin/bash
# dsub -A root.project.P24Z31300N0038_tmp -R 'cpu=20;gpu=1;mem=160000' -eo %J.%I.err.log -oo %J.%I.out.log -s run.sh

source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
# module load libs/openblas/0.3.18_kgcc9.3.1
module load compilers/gcc/12.2.0
module load compilers/cuda/11.8.0
module load libs/cudnn/8.2.1_cuda11.3
module load libs/nccl/2.17.1-1_cuda11.0
source activate /home/share/huadjyin/home/baiyong01/.conda/envs/py10

JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
HOST=`hostname`
flock -x ${NODEFILE} -c "echo ${HOST} >> ${NODEFILE}"
MASTER_IP=`head -n 1 ${NODEFILE}`
echo $MASTER_IP
rm $NODEFILE

export TRITON_CACHE_DIR='/tmp/.triton/cache'

python 08_long_term_test.py # 06_char_tokenizer_test.py
# torchrun --nproc_per_node=4 08_long_term_test2.py
