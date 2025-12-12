import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

# ------------------------------
# COLOR MAP (10 CLASSES)
# ------------------------------
COLOR_MAP = np.array([
    [0, 0, 0],
    [34, 139, 34],
    [0, 255, 0],
    [189, 183, 107],
    [139, 69, 19],
    [255, 255, 0],
    [160, 82, 45],
    [128, 128, 128],
    [210, 180, 140],
    [135, 206, 235],
], dtype=np.uint8)

# ------------------------------
# SEGMENTATION HEAD
# ------------------------------
class SegmentationHeadConvNeXt(torch.nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            torch.nn.GELU()
        )

        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            torch.nn.GELU(),
            torch.nn.Conv2d(128, 128, kernel_size=1),
            torch.nn.GELU(),
        )

        self.classifier = torch.nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.classifier(x)

# ------------------------------
# DEVICE + PARAMETERS
# ------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE =", device)

h = 266
w = 476
tokenH = h // 14
tokenW = w // 14
n_classes = 10
n_embedding = 384

transform = transforms.Compose([
    transforms.Resize((h, w)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------------
# LOAD BACKBONE + MODEL
# ------------------------------
print("Loading DINOv2 backbone...")
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
backbone.to(device).eval()

print("Loading segmentation head...")
model = SegmentationHeadConvNeXt(
    in_channels=n_embedding,
    out_channels=n_classes,
    tokenW=tokenW,
    tokenH=tokenH
)
model.load_state_dict(torch.load("segmentation_head.pth", map_location=device))
model.to(device).eval()

print("Model ready!")

# ------------------------------
# PREDICT ONE IMAGE
# ------------------------------
def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        tokens = backbone.forward_features(tensor)["x_norm_patchtokens"]
        logits = model(tokens)
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

    mask = torch.argmax(logits, dim=1).squeeze().cpu().numpy()
    return mask

# ------------------------------
# SAVE MASK
# ------------------------------
def save_mask(mask, save_path):
    color = COLOR_MAP[mask]
    cv2.imwrite(save_path, color[:, :, ::-1])

# ------------------------------
# MAIN LOOP
# ------------------------------
if __name__ == "__main__":
    input_folder = "Offroad_Segmentation_testImages/Color_Images"
    output_folder = "predictions_all"

    os.makedirs(output_folder, exist_ok=True)

    files = sorted(os.listdir(input_folder))

    print("Found", len(files), "images.")
    print("Predicting all images...")

    for filename in files:
        if not filename.lower().endswith(".png"):
            continue

        img_path = os.path.join(input_folder, filename)
        out_path = os.path.join(output_folder, f"pred_{filename}")

        print("Processing:", filename)

        mask = predict(img_path)
        save_mask(mask, out_path)

    print("\nDONE! All predictions saved in folder:", output_folder)
