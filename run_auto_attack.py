import time
import ctypes
import cv2
import mss
import torch
import pydirectinput
import numpy as np
from ultralytics import YOLO

# 關閉 pydirectinput 內建延遲，避免拖慢 FPS
pydirectinput.PAUSE = 0

# ================= 設定區 =================
YOLO_WEIGHTS = "outputs/best.pt"
MIDAS_WEIGHTS = "outputs/midas_small_baseline.pt"
CONF_THRESHOLD = 0.4                                          # YOLO 信心度門檻
DISPLAY_WIDTH = 960                                           # 預覽視窗寬度
ENEMY_CLASSES = {"creeper", "skeleton", "spider", "zombie"}   # 鎖定的敵人類別

ATTACK_DIST = 4.0         # 攻擊距離門檻（小於等於此距離就停步並揮刀）
CHASE_MAX_DIST = 20.0     # 最遠追擊距離（超過此距離太遠就不主動按 W 追）
ATTACK_COOLDOWN = 0.65    # 攻擊冷卻秒數

AIM_DEADZONE = 35         # 準星容許誤差（像素）：敵人中心進入此範圍內視為已置中，不再微調滑鼠
AIM_SENSITIVITY = 0.45    # 轉向靈敏度係數（轉太慢調大、晃過頭調小）
MAX_MOUSE_STEP = 120      # 單幀最大滑鼠移動量（防止視角瞬間暴衝亂甩）
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_fp16 = (device.type == "cuda")

# 1. 載入 YOLOv8
yolo_model = YOLO(YOLO_WEIGHTS)

# 2. 載入 MiDaS-Small 與權重
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
ckpt = torch.load(MIDAS_WEIGHTS, map_location=device)
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
midas.load_state_dict(state_dict)
midas.to(device).eval()

auto_enabled = True
is_moving_forward = False
last_attack_time = 0.0
last_toggle_time = 0.0

def is_f8_pressed():
    return (ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000) != 0

def set_move_forward(should_move):
    """安全控制 W 鍵按住與放開，避免重複發送或卡鍵"""
    global is_moving_forward
    if should_move and not is_moving_forward:
        pydirectinput.keyDown("w")
        is_moving_forward = True
    elif not should_move and is_moving_forward:
        pydirectinput.keyUp("w")
        is_moving_forward = False

print("啟動完成！按 'F8' 切換自動追擊與攻擊開關；在預覽視窗按 'q' 結束程式。")

try:
    with mss.mss() as sct:
        monitor = sct.monitors[1]

        while True:
            t_start = time.time()

            # 檢查 F8 開關（關閉時立刻放開 W 鍵）
            if is_f8_pressed() and (t_start - last_toggle_time > 0.35):
                auto_enabled = not auto_enabled
                last_toggle_time = t_start
                if not auto_enabled:
                    set_move_forward(False)
                print(f"AI 自動控制狀態: {'開啟 (ON)' if auto_enabled else '暫停 (OFF)'}")

            # 3. 擷取螢幕畫面
            sct_img = sct.grab(monitor)
            frame_bgr = np.ascontiguousarray(np.array(sct_img)[:, :, :3])
            h, w = frame_bgr.shape[:2]

            # 4. MiDaS 深度推論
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

            scale = DISPLAY_WIDTH / w
            disp_h = int(h * scale)
            vis_img = cv2.resize(frame_bgr, (DISPLAY_WIDTH, disp_h))
            depth_vis_map = cv2.resize(depth_pred, (DISPLAY_WIDTH, disp_h), interpolation=cv2.INTER_LINEAR)

            screen_cx, screen_cy = DISPLAY_WIDTH // 2, disp_h // 2

            # 畫出畫面中心準星與置中容許框（方便觀察瞄準狀態）
            cv2.rectangle(
                vis_img,
                (screen_cx - AIM_DEADZONE, screen_cy - AIM_DEADZONE),
                (screen_cx + AIM_DEADZONE, screen_cy + AIM_DEADZONE),
                (255, 255, 0), 1
            )

            # 找出「距離最近」的敵人作為鎖定目標（避免多個敵人導致畫面狂甩）
            closest_enemy = None

            # 6. 解析偵測結果與計算距離
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)
                cls_name = results[0].names[int(box.cls[0])]
                conf = float(box.conf[0])

                # 取方框中心 50% 區域的深度中位數
                cx1, cx2 = int(x1 + 0.25 * (x2 - x1)), int(x2 - 0.25 * (x2 - x1))
                cy1, cy2 = int(y1 + 0.25 * (y2 - y1)), int(y2 - 0.25 * (y2 - y1))
                roi = depth_vis_map[max(0, cy1):min(disp_h, cy2), max(0, cx1):min(DISPLAY_WIDTH, cx2)]
                obj_depth = float(np.median(roi)) if roi.size > 0 else 99.0

                is_enemy = cls_name in ENEMY_CLASSES
                is_hazard = is_enemy or (cls_name == "lava")
                color = (0, 0, 255) if is_hazard else (0, 255, 0)
                label = f"{cls_name} {conf:.2f} | {obj_depth:.1f}m"

                cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis_img, label, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if is_enemy:
                    if closest_enemy is None or obj_depth < closest_enemy["depth"]:
                        closest_enemy = {
                            "cls": cls_name,
                            "depth": obj_depth,
                            "cx": (x1 + x2) // 2,
                            "cy": (y1 + y2) // 2,
                        }

            # 7. 執行控制邏輯（瞄準置中 -> 過遠按 W -> 近距離攻擊）
            action_labels = []
            now = time.time()

            if auto_enabled and closest_enemy is not None:
                tx, ty = closest_enemy["cx"], closest_enemy["cy"]
                tdist = closest_enemy["depth"]

                # 畫一條黃線連接準星與目前鎖定的敵人
                cv2.line(vis_img, (screen_cx, screen_cy), (tx, ty), (0, 255, 255), 2)

                # (A) 若敵人偏離中心，移動滑鼠置中
                dx = tx - screen_cx
                dy = ty - screen_cy
                move_x = 0 if abs(dx) <= AIM_DEADZONE else int(np.clip(dx * AIM_SENSITIVITY, -MAX_MOUSE_STEP, MAX_MOUSE_STEP))
                move_y = 0 if abs(dy) <= AIM_DEADZONE else int(np.clip(dy * AIM_SENSITIVITY, -MAX_MOUSE_STEP, MAX_MOUSE_STEP))

                if move_x != 0 or move_y != 0:
                    pydirectinput.moveRel(move_x, move_y, relative=True)
                    action_labels.append(f"AIM ({move_x:+d}, {move_y:+d})")

                # (B) 距離判斷：太遠就按 W 前進，進入範圍就停下來揮刀
                if ATTACK_DIST < tdist <= CHASE_MAX_DIST:
                    set_move_forward(True)
                    action_labels.append("MOVE FORWARD (W)")
                elif tdist <= ATTACK_DIST:
                    set_move_forward(False)
                    if now - last_attack_time >= ATTACK_COOLDOWN:
                        pydirectinput.click(button="left")
                        last_attack_time = now
                        action_labels.append("ATTACK!")
                else:
                    set_move_forward(False)
            else:
                # 畫面沒敵人或已暫停時，確保放開 W 鍵
                set_move_forward(False)

            if now - last_attack_time < 0.25 and "ATTACK!" not in action_labels:
                action_labels.append("ATTACK!")

            # 8. 顯示狀態資訊
            fps = 1.0 / max(time.time() - t_start, 1e-6)
            status_text = f"FPS: {fps:.1f} | [F8] Auto-Control: {'ON' if auto_enabled else 'OFF'}"
            status_color = (0, 255, 0) if auto_enabled else (128, 128, 128)
            cv2.putText(vis_img, status_text, (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            if action_labels:
                cv2.putText(vis_img, "ACTION: " + " | ".join(action_labels), (15, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

            cv2.imshow("Minecraft Auto-Chase & Attack (Press 'q' to quit)", vis_img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    # 無論正常關閉或發生例外，強制放開 W 鍵避免鍵盤卡住
    set_move_forward(False)
    cv2.destroyAllWindows()
