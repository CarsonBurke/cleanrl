#!/bin/bash
# usage: wait_jobs.sh JOB... ; returns when every job is terminal
while true; do
  done_all=1
  for j in "$@"; do
    mlq show "$j" | grep -qE "state: +(succeeded|failed|cancelled)" || done_all=0
  done
  [ $done_all = 1 ] && break
  sleep 60
done
for j in "$@"; do echo "$j $(mlq show $j | grep -oE 'state: +\S+') $(mlq logs $j 2>/dev/null | grep -E '^SPS' | tail -1)"; done
