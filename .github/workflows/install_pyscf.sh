#!/usr/bin/env bash
python -m pip install --upgrade pip
python -m pip cache purge
pip install wheel
pip install pytest
pip install pytest-cov
pip install 'numpy<2.4'
pip install 'jax>=0.10.1,<0.13'
pip install 'pyscf>=2.15.1,<2.16'
