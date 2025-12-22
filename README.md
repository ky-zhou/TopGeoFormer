
# Preserving Topological and Geometric Embeddings for Point Cloud Recovery

[Paper](https://arxiv.org/abs/2507.19121)

This repository includes the source codes for TopGeoFormer, reimplemented PointSE, and the baseline model.

#### Install Python Denpendencies

```
cd [root]
pip install -r requirements.txt
```

#### Build PyTorch Extensions

**NOTE:** Tested under PyTorch == 1.13.0 of cuda version 11.7. 

Please follow SnowflakeNet to install Chamfer3D and pointnet2_ops_lib accordingly as the demonstrated paths of the empty folders.

```
cd pointnet2_ops_lib
python setup.py install
cd ..

cd Chamfer3D
python setup.py install
cd ..
```

Go to EMD3D, follow `ReadMe.md` to complie for EMD calculation. Note this is only for testing.

The datasets defined in the paper have the corresponding names in the `config.py` file specifically:
```
ModelNetTop: random set
ModelNetSE: uniform set
ScanOjbectNN: partial set
Scene: large scenes
```
Set the data to use as follows (random set for example):

```
__C.DATASET.TRAIN_DATASET                        = 'ModelNetTop'
__C.DATASET.TEST_DATASET                         = 'ModelNetTop'
```

## Data

Download all datasets including [random](https://drive.google.com/file/d/1zZ8b5oC4CVOmnp8pRsi2PlVOdw3PnjQH/view?usp=drive_link), [uniform](https://drive.google.com/file/d/1HeP5pGSu_cwGIzAbyeDOciZo7C4Z6ZPM/view?usp=drive_link), and [partial](https://drive.google.com/file/d/1Mvv5eSG2EMhx1vygyMGSZGEYbSn28PJr/view?usp=sharing) sets on Google Drive. We also provide the selected [large scenes](https://drive.google.com/file/d/1ERiFHFqGZ4_5e_owKwWOGJ4mLG1AHBU7/view?usp=drive_link) in the paper for evaluation.

Unzip them to `datasets/`. Note that `Scene.zip` is only used for evaluation (you may use the default ckpt for random set)

## Getting Started

To test the model, you should specify the path of checkpoint in `config.py` file. We provided checkpoints for our model and PointSE on random set defined in the paper.

```
__C.CONST.WEIGHTS                                = "default checkpoint already included"
```

then use the following command for the recovery model:

For training:

```
python main.py
```
Or the following one for other models:
```
python main*.py
```


For testing:

```
python main.py --test
```
Or the following one for other models:
```
python main*.py --test
```

If you find this work helpful, please cite our paper:
```
@inproceedings{zhou2026preserving,
  title={Preserving Topological and Geometric Embeddings for Point Cloud Recovery},
  author={Zhou, Kaiyue and Tan, Zelong and Wang, Hongxiao and Li, Ya-li and Wang, Shengjin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026}
}
```
