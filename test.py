import torch
print("CUDA runtime:", torch.version.cuda)      # 예: '12.1'이면 OK
print("CUDA available:", torch.cuda.is_available())

img = self.images[idx].astype(np.float32) / 255.0  # [0,1] 정규화
        label = int(self.labels[idx])

        img = torch.from_numpy(img)  # numpy → torch.Tensor 변환

        if self.transform:# 증강
            import torchvision.transforms.functional as TF
            img_pil = TF.to_pil_image(img)
            img = self.transform(img_pil)

        return img, label