#!/bin/zsh
set -e
cd "$(dirname "$0")"
PY=~/venvs/accent2026/bin/python
NEW=../../../../新規収録2026
for TILT in -0.075 0; do
  TAG=tilt${TILT}
  echo "### $TAG $(date '+%H:%M:%S')"
  TILT_COMMON=$TILT TAG=$TAG $PY norm_scores_sens.py > log_sens_${TAG}.txt 2>&1
  TILT_COMMON=$TILT $PY znorm_new.py --audio_dir $NEW/16000convert --align_dir $NEW/alignments --pool_dir results_znorm_sens_${TAG} --out_dir results_endpoint_${TAG} > log_znorm_new_${TAG}.txt 2>&1
  $PY endpoint_test.py --form_csv $NEW/form_responses_20261202.csv --new_dir results_endpoint_${TAG} --intake $NEW/_intake_summary_all.csv --force_include KS05 > log_endpoint_${TAG}.txt 2>&1
  echo "### $TAG done $(date '+%H:%M:%S')"
done
echo ALL_DONE
