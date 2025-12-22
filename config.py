from easydict import EasyDict as edict

__C                                              = edict()
cfg                                              = __C

# Dataset Config
__C.DATASETS                                     = edict()
__C.DATASETS.MODELNET                            = edict()
__C.DATASETS.MODELNET.CATEGORY_FILE_PATH         = './datasets/ModelNet40_Random/modelnet40_shape_names.txt'
__C.DATASETS.MODELNET.N_RENDERINGS               = 8
__C.DATASETS.MODELNET.SPLIT_PATH                 = './datasets/ModelNet40_Random/modelnet40_%s.txt'
__C.DATASETS.MODELNET.GT_POINTS_PATH             = './datasets/ModelNet40_Random/%s/%s/%s/%s.pcd'
__C.DATASETS.MODELNETSE                          = edict()
__C.DATASETS.MODELNETSE.POINTS_PATH             = './datasets/model40_%s_uniform_2048.h5'
__C.DATASETS.SCENE                               = edict() # individual scene
__C.DATASETS.SCENE.TARGET                        = 'scene_0316_00'
__C.DATASETS.SCENE.WHICH                         = 'scannet'
__C.DATASETS.SCENE.POINTS_PATH                   = './datasets/%s/processed/%s.h5' % (__C.DATASETS.SCENE.WHICH, __C.DATASETS.SCENE.TARGET) # 'scannet' or 'kitti'
__C.DATASETS.SCANNET                               = edict()
__C.DATASETS.SCANNET.POINTS_PATH                   = './datasets/scannet/scannet_%s.h5' # 'train' or 'test'
__C.DATASETS.SCANOBNN                            = edict()
__C.DATASETS.SCANOBNN.CATEGORY_FILE_PATH         = './datasets/ScanObjectNN/scanobjectnn_shape_names.txt'
__C.DATASETS.SCANOBNN.SPLIT_PATH                 = './datasets/ScanObjectNN/scanobjectnn_%s.txt'
__C.DATASETS.SCANOBNN.N_RENDERINGS               = 8
__C.DATASETS.SCANOBNN.GT_POINTS_PATH       = './datasets/ScanObjectNN/%s/%s/%s.pcd'#
# Dataset
#
__C.DATASET                                      = edict()
# Dataset Options: ModelNetTop, ScanObjectNNTop, ModelNetSE, Scene
__C.DATASET.TRAIN_DATASET                        = 'ScanObjectNNTop'
__C.DATASET.TEST_DATASET                         = 'ScanObjectNNTop'
__C.DATASET.N_POINTS                             = 2048

# Constants
__C.CONST                                        = edict()
__C.CONST.NUM_WORKERS                            = 16

# Directories
__C.DIR                                          = edict()
__C.DIR.OUT_PATH                                 = './output'
__C.CONST.DEVICE                                 = '6' #0,1,2,3,
# __C.CONST.WEIGHTS                                = __C.DIR.OUT_PATH+'/random-topgeoformer/ckpt-random.pth'
# __C.CONST.WEIGHTS                                = __C.DIR.OUT_PATH+'/random-se/ckpt-best.pth'


# Train
__C.TRAIN                                        = edict()
__C.TRAIN.BATCH_SIZE                             = 32 # set 30 for SE, unknown reason
__C.TRAIN.N_EPOCHS                               = 120
__C.TRAIN.SAVE_FREQ                              = 120
__C.TRAIN.LEARNING_RATE                          = 0.0005
__C.TRAIN.LR_MILESTONES                          = [50, 100, 150, 200, 250]
__C.TRAIN.LR_DECAY_STEP                          = 30
__C.TRAIN.WARMUP_STEPS                           = 10
__C.TRAIN.GAMMA                                  = .5
__C.TRAIN.BETAS                                  = (.9, .999)
__C.TRAIN.WEIGHT_DECAY                           = 0
__C.TRAIN.UNIFORM                                = False

# Test
__C.TEST                                         = edict()
__C.TEST.METRIC_NAME                             = 'ChamferDistance'
