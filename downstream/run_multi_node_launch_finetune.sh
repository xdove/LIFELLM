#!/bin/bash

#DSUB -n ft_crf_1027
#DSUB -A root.project.P24Z32400N0015_tmp
#DSUB -R 'cpu=24;gpu=4;mem=180000'
#DSUB -N 1
#DSUB -eo log5/%J.%I.err.log
#DSUB -oo log5/%J.%I.out.log
###DSUB -pn "cyclone001-agent-53 cyclone001-agent-26"
## Set scripts, P24Z31300N0038_tmp, P24Z10200N0978
RANK_SCRIPT="run_multi_node_script_finetune.sh"

###Set Start Path
#JOB_PATH=${HOME}/project/genomix/downstream
JOB_PATH=/home/share/huadjyin/home/xiaodefu/project/genomix/downstream

## Set NNODES
NNODES=1

## Create nodefile
JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/log5/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
#cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/tmp/${JOB_ID}.nodefile
# cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}
cat ${CCS_ALLOC_FILE} > log/CCS_ALLOC_FILE

mkdir -p /tmp/dove/.triton/cached
## chmod 777 /tmp/.triton/cache

cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${NODEFILE}


# dsub -s run_multi_node_launch_causallm.sh
