# =====================================
# 1. 데이터 로더 (IDX 포맷 + 증강 포함)
# =====================================

# --- (1) IDX 포맷 읽기 함수 정의 ---
def load_idx_images(file_path):
    """MNIST 등 IDX 형식 이미지 로드 (.gz 가능)"""
    with gzip.open(file_path, 'rb') as f:
        _, num, rows, cols = struct.unpack('>IIII', f.read(16))
        buffer = f.read(rows * cols * num)
        data = np.frombuffer(buffer, dtype=np.uint8).reshape(num, 1, rows, cols)
    return data

def load_idx_labels(file_path):
    """IDX 형식 라벨 로드 (.gz 가능)"""
    with gzip.open(file_path, 'rb') as f:
        _, num = struct.unpack('>II', f.read(8))
        buffer = f.read(num)
        labels = np.frombuffer(buffer, dtype=np.uint8)
    return labels

# --- (2) Dataset 클래스 정의 ---
class IDXDataset(Dataset):
    def __init__(self, images_path, labels_path, transform=None):
        self.images = load_idx_images(images_path)
        self.labels = load_idx_labels(labels_path)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32) / 255.0  # [0,1] 정규화
        label = int(self.labels[idx])

        # torch.Tensor 변환
        img = torch.from_numpy(img)

        # transform (torchvision 스타일) 적용을 위해 PIL 변환 필요
        if self.transform:
            # 1채널 → PIL 변환
            import torchvision.transforms.functional as TF
            img_pil = TF.to_pil_image(img)
            img = self.transform(img_pil)

        return img, label

# --- (3) 데이터 증강 설정 ---
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomRotation(15),      # 회전
    transforms.RandomAffine(0, translate=(0.1, 0.1)),  # 이동
    transforms.RandomResizedCrop(28, scale=(0.8, 1.0)), # 확대/축소
    transforms.ColorJitter(brightness=0.2, contrast=0.2), # 밝기/대비
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # 평균0.5, 표준편차0.5로 정규화
])

val_test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- (4) Dataset 인스턴스 생성 ---
if DATA_MODE == 'idx':
    train_dataset = IDXDataset(IDX_TRAIN_IMAGES, IDX_TRAIN_LABELS, transform=train_transform)
    val_dataset   = IDXDataset(IDX_VAL_IMAGES,   IDX_VAL_LABELS,   transform=val_test_transform)
    test_dataset  = IDXDataset(IDX_TEST_IMAGES,  IDX_TEST_LABELS,  transform=val_test_transform)

elif DATA_MODE == 'images':
    from torchvision.datasets import ImageFolder
    train_dataset = ImageFolder(IMG_TRAIN_DIR, transform=train_transform)
    val_dataset   = ImageFolder(IMG_VAL_DIR,   transform=val_test_transform)
    test_dataset  = ImageFolder(IMG_TEST_DIR,  transform=val_test_transform)

# --- (5) DataLoader 생성 (하이퍼파라미터 설정은 이후 단계에서 수정 가능) ---
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=64, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False)

print("Train samples:", len(train_dataset))
print("Val samples:", len(val_dataset))
print("Test samples:", len(test_dataset))
