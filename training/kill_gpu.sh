#!/bin/bash
set -x

function if_pid_exists() {
    local pid=$1
    kill -0 $pid >/dev/null 2>&1
    return $?
}

function kill_process() {
    local pid=$1
    if_pid_exists $pid
    if [ $? != 0 ]; then
        return
    fi

    echo "kill process: $pid"
    kill -2 $pid
    sleep 0.5
    if_pid_exists $pid
    if [ $? == 0 ]; then
        kill -15 $pid
        echo "killed process by signal sigterm: $pid"
        sleep 0.5
        if_pid_exists $pid
        if [ $? == 0 ]; then
            echo "killed process by signal sigkill: $pid"
            kill -9 $pid
            sleep 0.5
        fi
    fi
}

function kill_gpu_process() {
    IFS_OLD=$IFS
    IFS=$'\n'
    local nv_output=$(nvidia-smi -q -d PIDS)
    if [ $? != 0 ]; then
        echo "Fail to query GPU info by (nvidia-smi -q)" >&2
        exit 1
    fi

    local proc_ids=($(echo "$nv_output" | grep "Process ID" | awk -F': ' '{print $2}' | tr '\n' ' '))
    if [ -z "$proc_ids" ]; then
        echo "No matches" 
        return
    fi
    IFS=$IFS_OLD
    for proc_id in ${proc_ids}; do
        kill_process $proc_id
    done
}

kill_gpu_process
