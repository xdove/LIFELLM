#!/bin/bash
#DSUB -n generate_ds_jaspar
#DSUB -A root.project.P24Z32400N0015_tmp
#DSUB -R 'cpu=10;gpu=0;mem=1500'
#DSUB -N 1
#DSUB -eo log5/%J.%I.err.log
#DSUB -oo log5/%J.%I.out.log
#DSUB -pn cyclone001-agent-28

source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
module purge
module load compilers/gcc/12.2.0
module load compilers/cuda/11.8.0
module load libs/cudnn/8.2.1_cuda11.3
module load libs/nccl/2.16.5-1_cuda11.8
source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
source activate /home/share/huadjyin/home/xiaodefu/.conda/envs/genomix

export TMPDIR='/tmp'
JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
HOST=`hostname`
flock -x ${NODEFILE} -c "echo ${HOST} >> log5/${NODEFILE}"
MASTER_IP=`head -n 1 ${NODEFILE}`
echo $MASTER_IP
rm $NODEFILE

python pro_data_jaspar.py #pro_clinvardata_byEvery.py #k-fold_data_split.py #ngp_test.py notebook_script.py   #