import cv2
import torch
import numpy as np
from ultralytics import YOLO

# 1. 設定裝置與檔案路徑
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_PATH = "test.png"
YOLO_WEIGHTS = "outputs/best.pt"
MIDAS_WEIGHTS = "outputs/midas_small_baseline.pt"
OUTPUT_PATH = "outputs/fusion_result.png"

# 2. 載入 YOLOv8 模型
yolo_model = YOLO(YOLO_WEIGHTS)

# 3. 載入 MiDaS-Small 架構並套用你訓練好的權重
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
ckpt = torch.load(MIDAS_WEIGHTS, map_location=device)
# 自動相容直接存 state_dict 或包在字典裡的 checkpoint
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
midas.load_state_dict(state_dict)
midas.to(device).eval()

# 4. 讀取測試圖片
img_bgr = cv2.imread(IMG_PATH)
assert img_bgr is not None, f"找不到圖片：{IMG_PATH}"
h, w = img_bgr.shape[:2]
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# 5. 執行 MiDaS 深度推論（輸入縮放為訓練時的 256x256）
midas_input = cv2.resize(img_rgb, (256, 256)) / 255.0
input_tensor = torch.from_numpy(midas_input).permute(2, 0, 1).unsqueeze(0).float().to(device)

with torch.no_grad():
    depth_pred = midas(input_tensor).squeeze().cpu().numpy()

# 將 256x256 的深度圖放大回原圖尺寸，才能跟 YOLO 座標對齊
depth_map = cv2.resize(depth_pred, (w, h), interpolation=cv2.INTER_CUBIC)

# 6. 執行 YOLOv8 物件偵測並結合深度
results = yolo_model.predict(source=img_bgr, conf=0.4, device=device, verbose=False)
vis_img = img_bgr.copy()

for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    cls_name = results[0].names[int(box.cls[0])]
    conf = float(box.conf[0])

    # 只取方框中心 50% 區域的深度中位數，避免框到背景石頭
    cx1, cx2 = int(x1 + 0.25 * (x2 - x1)), int(x2 - 0.25 * (x2 - x1))
    cy1, cy2 = int(y1 + 0.25 * (y2 - y1)), int(y2 - 0.25 * (y2 - y1))
    roi = depth_map[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)]
    obj_depth = float(np.median(roi)) if roi.size > 0 else 0.0

    # 岩漿與苦力怕用紅框，其餘用綠框
    color = (0, 0, 255) if cls_name in ["lava", "creeper", "skeleton", "zombie", "spider"] else (0, 255, 0)
    label = f"{cls_name} {conf:.2f} | {obj_depth:.1f}m"

    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(vis_img, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# 7. 將深度圖轉為偽彩色並與原圖左右拼接存檔
depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
combined = np.hstack((vis_img, depth_color))

cv2.imwrite(OUTPUT_PATH, combined)
print(f"推論完成！結果已存至：{OUTPUT_PATH}")
