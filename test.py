import os, gzip, struct, random, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device

# === 공통 루트 ===
DATA_ROOT = './dataset'  # dataset.zip을 이 폴더로 해제했다고 가정

# === [선택 1] IDX 포맷(.gz 또는 평문) 사용 시 경로 설정 ===
IDX_TRAIN_IMAGES = os.path.join(DATA_ROOT, 'train-images-idx3-ubyte.gz')
IDX_TRAIN_LABELS = os.path.join(DATA_ROOT, 'train-labels-idx1-ubyte.gz')
IDX_VAL_IMAGES   = os.path.join(DATA_ROOT, 'val-images-idx3-ubyte.gz')
IDX_VAL_LABELS   = os.path.join(DATA_ROOT, 'val-labels-idx1-ubyte.gz')
IDX_TEST_IMAGES  = os.path.join(DATA_ROOT, 'test-images-idx3-ubyte.gz')
IDX_TEST_LABELS  = os.path.join(DATA_ROOT, 'test-labels-idx1-ubyte.gz')

# === [선택 2] 이미지 폴더 사용 시 (필요시 구현 확장) ===
IMG_TRAIN_DIR = os.path.join(DATA_ROOT, 'train')  # 예: 하위에 0~9 폴더 또는 라벨이 파일명에 포함
IMG_VAL_DIR   = os.path.join(DATA_ROOT, 'val')
IMG_TEST_DIR  = os.path.join(DATA_ROOT, 'test')

# 데이터 포맷 선택: 'idx' 또는 'images'
DATA_MODE = 'idx'  # 대회 배포 포맷에 맞게 'idx' 혹은 'images'로 변경


# 1 =======================================================================================
