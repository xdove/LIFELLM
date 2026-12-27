#!/bin/bash
set -x
current_dir=$(dirname $(readlink -f "$0"))
nodefile=${current_dir}/${BATCH_JOB_ID}.nodefile #定义${BATCH_JOB_ID}.nodefile获取当前作业的nodefile文件
echo $nodefile
kill_cmd="/home/share/huadjyin/home/baiyong01/projects/genomix/training/deepspeed/kill_gpu.sh" #定义kill_gpu.sh文件目录

function deal_remote_process() {
    local nodename=$1
    [ -z "$nodename" ] && return
    local username=$(whoami)
    timeout 120 /usr/bin/ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=10 -o ServerAliveCountMax=3 $username@"${nodename}" "bash $kill_cmd"
}

function deal_local_process() {
    bash "$kill_cmd"
}

function parse_file() {
    [ ! -f "$nodefile" ] && exit 1
    IFS_OLD=$IFS
    IFS=$'\n'
    file_output=$(cat $nodefile)
    if [ -z "$file_output" ]; then
       exit 1
    fi
    nodelist=($(echo "$file_output" | awk -F' ' '{print $1}' | tr '\n' ' '))
    localname=$(hostname)
    IFS=$IFS_OLD
    for nodename in ${nodelist}; do
        if [ "$nodename" = "$localname" ]; then
             deal_local_process
        else
             deal_remote_process "$nodename"
        fi
    done
}

parse_file