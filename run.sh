#!/bin/bash



# Reproduce results from given pre-trained source model

# ModelNet40C Dataset
python 3D_BBDA_mn40.py --pth pointnet

python 3D_BBDA_mn40.py --pth GDANet



# ScanObjectNN-C Dataset
python 3D_BBDA_scan.py --pth pointnet

python 3D_BBDA_scan.py --pth GDANet



# ShapeNet-C Dataset
python 3D_BBDA_shapenet.py --pth pointnet

python 3D_BBDA_shapenet.py --pth GDANet


# SydneyUrban-C Dataset
python 3D_BBDA_SydneyUrban.py --pth pointnet --lambda_V 0.05

python 3D_BBDA_SydneyUrban.py --pth GDANet --lambda_V 0.3




