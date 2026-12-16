import time
import cv2
import mss
import torch
import numpy as np
from ultralytics import YOLO

# ================= 設定區 =================
YOLO_WEIGHTS = "outputs/best.pt"
MIDAS_WEIGHTS = "outputs/midas_small_baseline.pt"
CONF_THRESHOLD = 0.4          # YOLO 信心度門檻
DISPLAY_WIDTH = 960           # 預覽視窗寬度（避免視窗過大擋住遊戲）
SHOW_DEPTH_MAP = False        # 改為 True 可在右側並排顯示偽彩色深度圖
HAZARD_DIST = 4.0             # 危險物距離警告門檻（公尺）
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_fp16 = (device.type == "cuda")

print(f"使用裝置: {device} (FP16: {use_fp16})")

# 1. 載入 YOLOv8
yolo_model = YOLO(YOLO_WEIGHTS)

# 2. 載入 MiDaS-Small 與權重
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
ckpt = torch.load(MIDAS_WEIGHTS, map_location=device)
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
midas.load_state_dict(state_dict)
midas.to(device).eval()

print("模型載入完成！按鍵盤 'q' 鍵可結束程式。")

with mss.mss() as sct:
    # monitors[1] 代表主螢幕；若有雙螢幕想抓副螢幕可改成 monitors[2]
    monitor = sct.monitors[1]

    while True:
        t_start = time.time()

        # 3. 擷取螢幕畫面 (BGRA -> BGR)
        sct_img = sct.grab(monitor)
        frame_bgr = np.array(sct_img)[:, :, :3]
        frame_bgr = np.ascontiguousarray(frame_bgr)
        h, w = frame_bgr.shape[:2]

        # 4. MiDaS 深度推論 (256x256)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        midas_in = cv2.resize(frame_rgb, (256, 256)) / 255.0
        input_tensor = torch.from_numpy(midas_in).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_fp16):
                depth_pred = midas(input_tensor).squeeze().float().cpu().numpy()

        # 5. YOLOv8 物件偵測推論
        results = yolo_model.predict(
            source=frame_bgr,
            conf=CONF_THRESHOLD,
            device=device,
            half=use_fp16,
            verbose=False
        )

        # 為了加速渲染，先將要顯示的畫面縮小到指定寬度
        scale = DISPLAY_WIDTH / w
        disp_h = int(h * scale)
        vis_img = cv2.resize(frame_bgr, (DISPLAY_WIDTH, disp_h))
        depth_vis_map = cv2.resize(depth_pred, (DISPLAY_WIDTH, disp_h), interpolation=cv2.INTER_LINEAR)

        danger_alert = False

        # 6. 繪製偵測框與對應深度
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # 將原圖座標縮放至預覽視窗座標
            x1, y1, x2, y2 = int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)
            cls_name = results[0].names[int(box.cls[0])]
            conf = float(box.conf[0])

            # 取方框中心 50% 區域的深度中位數
            cx1, cx2 = int(x1 + 0.25 * (x2 - x1)), int(x2 - 0.25 * (x2 - x1))
            cy1, cy2 = int(y1 + 0.25 * (y2 - y1)), int(y2 - 0.25 * (y2 - y1))
            roi = depth_vis_map[max(0, cy1):min(disp_h, cy2), max(0, cx1):min(DISPLAY_WIDTH, cx2)]
            obj_depth = float(np.median(roi)) if roi.size > 0 else 0.0

            is_hazard = cls_name in ["lava", "creeper", "skeleton", "zombie", "spider"]
            color = (0, 0, 255) if is_hazard else (0, 255, 0)
            label = f"{cls_name} {conf:.2f} | {obj_depth:.1f}m"

            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis_img, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if is_hazard and obj_depth < HAZARD_DIST:
                danger_alert = True

        # 7. 顯示 FPS 與危險警告
        fps = 1.0 / max(time.time() - t_start, 1e-6)
        cv2.putText(vis_img, f"FPS: {fps:.1f}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if danger_alert:
            cv2.putText(vis_img, "WARNING: HAZARD NEARBY", (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        # 8. 選擇是否並排顯示深度圖
        if SHOW_DEPTH_MAP:
            depth_norm = cv2.normalize(depth_vis_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
            output_frame = np.hstack((vis_img, depth_color))
        else:
            output_frame = vis_img

        cv2.imshow("Minecraft Real-Time Fusion (Press 'q' to quit)", output_frame)

        # 按 'q' 鍵結束
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()
