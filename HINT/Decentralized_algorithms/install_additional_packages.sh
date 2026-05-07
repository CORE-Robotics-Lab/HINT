#!/bin/bash
conda install -c "conda-forge/label/cf202003" netcdf4 -y

# Install mpi4py
conda install -c conda-forge mpi4py -y

# Install psutil
# conda install -c conda-forge psutil -y

# Install jsonnet
# conda install -c "conda-forge/label/cf202003" jsonnet -y

# install dgl
conda install -c "dglteam/label/cu113" dgl
