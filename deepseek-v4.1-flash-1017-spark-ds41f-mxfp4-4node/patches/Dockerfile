# SPDX-License-Identifier: Apache-2.0
# Adds the DSpark thinking-budget fixes and their regression tests to candidate-54.
# Only Python/JIT sources change; native libraries come from the base image.
FROM spark-ds41f:candidate-54
COPY dspark-thinking-budget.patch /opt/spark-ds41f/dspark-thinking-budget.patch
RUN cd /opt/spark-ds41f/candidate/vllm && patch -p1 --forward --batch < /opt/spark-ds41f/dspark-thinking-budget.patch
LABEL local.spark-ds41f.vllm.tree="c72fac0a3d0e605055e3d96a6c1250c5855a46a4" \
      local.spark-ds41f.thinking-budget.base-tree="ad2dc11f613f7ab5135648b695edc90762327459" \
      local.spark-ds41f.thinking-budget.patch.sha256="908e8fc3205f8e9f1c502b1be995630bd8db4083485a3c7e381a13a4a95962c8"
