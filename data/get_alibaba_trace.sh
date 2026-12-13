#!/usr/bin/env bash
# Download the three Alibaba cluster-trace-gpu-v2020 tables used in Step 2 and check them against the
# SHA-256 values published in the trace README (github.com/alibaba/clusterdata, cluster-trace-gpu-v2020).
# Source: the GitHub backup named in that README (qzweng/clusterdata-cluster-trace-gpu-v2020-data).
# Licence: CC BY 4.0. Cite: Weng et al., MLaaS in the Wild, NSDI 2022.
#   bash data/get_alibaba_trace.sh <folder>     (writes the three CSVs; prints PASS/FAIL per file)
set -euo pipefail
OUT=${1:-trace}
mkdir -p "$OUT"
TMP=$(mktemp -d)
git clone -q --depth 1 --filter=blob:none --no-checkout \
  https://github.com/qzweng/clusterdata-cluster-trace-gpu-v2020-data.git "$TMP/repo"
cd "$TMP/repo"
git sparse-checkout set --no-cone '/pai_job_table.tar.gz*' '/pai_task_table.tar.gz*' '/pai_machine_spec.tar.gz*'
GIT_LFS_SKIP_SMUDGE=1 git checkout -q
for t in pai_job_table pai_task_table pai_machine_spec; do
  if ls $t.tar.gz.part* >/dev/null 2>&1; then cat $t.tar.gz.part* > "$TMP/$t.tar.gz"; else cp $t.tar.gz "$TMP/"; fi
done
cd "$TMP"
echo "== archives (README checksums)"
sha256sum -c <<EOF
5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0  pai_job_table.tar.gz
cc0d38a4045af1b1af8179de8b1b54b1ddd995e6160d6d061a6b1000f1276c2d  pai_machine_spec.tar.gz
cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5  pai_task_table.tar.gz
EOF
for t in pai_job_table pai_task_table pai_machine_spec; do tar -xzf $t.tar.gz; done
echo "== tables (README checksums)"
sha256sum -c <<EOF
379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c  pai_job_table.csv
251e9e33649155a6a935fdc1dc0e90cd4698206936b60bd8fce60ff2ccd51439  pai_machine_spec.csv
6954802b457305f8a9e480ef97c40060baee59649fd3adc62c5a1e048aa058de  pai_task_table.csv
EOF
cd - >/dev/null
mv "$TMP"/pai_job_table.csv "$TMP"/pai_task_table.csv "$TMP"/pai_machine_spec.csv "$OUT"/
rm -rf "$TMP"
echo "trace tables in $OUT"
