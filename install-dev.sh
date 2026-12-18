#!/bin/sh
# 源码模式：先装同级目录里的依赖仓（存在才装），再装本仓。
set -e
cd "$(dirname "$0")"
if [ -d "../labs-core" ]; then pip install -e "../labs-core"; fi
pip install -e .
