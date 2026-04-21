#!/usr/bin/env python3
"""
IMX415 最终工作方案
通道顺序：RBG（即 cv2.split 后重排为 [R,B,G] 存成 BGR 给 OpenCV）
分辨率：640x480（最稳定）
黑边：自动裁剪有效区域
"""
import cv2
import numpy as np
import os

SAVE_DIR = "./final_out"
os.makedirs(SAVE_DIR, exist_ok=True)

SINK = "appsink drop=true sync=false max-buffers=1"
BASE = "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1"

# ── 核心参数（已验证）──
PIPELINE_640 = (
    f"{BASE} ! "
    f"video/x-raw,format=BGR,width=640,height=480 ! "
    f"{SINK}"
)


def fix_color(frame):
    """
    修正ISP颜色错误：
    ISP 输出的 BGR 实际通道顺序是 RBG
    即：内存中 [ch0=R, ch1=B, ch2=G]，OpenCV 读成 [B=R, G=B, R=G]
    修正：将 ch0,ch1,ch2 重排为正确的 BGR = [ch2, ch0, ch1]
    等价于：new_B=old_G, new_G=old_B...

    验证：1_RBG_640x480 是对的，RBG意味着 merge([R,B,G]) 存为BGR文件看起来对
    实际split拿到的是 b_chan=R_actual, g_chan=B_actual, r_chan=G_actual
    正确BGR输出 = merge([r_chan, b_chan, g_chan]) = merge([G_actual, R_actual, B_actual])
    即 cv2.merge([r, b, g]) where b,g,r = cv2.split(frame)
    """
    b, g, r = cv2.split(frame)
    # RBG排列：正确的B=g_chan, 正确的G=r_chan...
    # 直接用验证结果：1_RBG = merge([r,b,g]) 最好
    return cv2.merge([r, b, g])


def grab(pipeline, warmup=40):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        return None
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def crop_black_border(frame):
    """裁掉黑边，只保留有效图像区域"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = gray > 8
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return frame
    return frame[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


print("=" * 50)
print("IMX415 最终修复验证")
print("=" * 50)

# 抓一帧
print("\n抓取帧...")
raw = grab(PIPELINE_640)

if raw is None:
    print("❌ 抓取失败")
    exit(1)

print(f"✅ 原始帧: {raw.shape}")

# 旋转180度（摄像头倒装）
raw_rot = cv2.rotate(raw, cv2.ROTATE_180)

# 修正颜色
fixed = fix_color(raw_rot)

# 裁剪黑边
cropped = crop_black_border(fixed)

print(f"  裁剪后: {cropped.shape}")

# 保存各个阶段
cv2.imwrite(os.path.join(SAVE_DIR, "step1_raw.jpg"), raw_rot)
cv2.imwrite(os.path.join(SAVE_DIR, "step2_color_fixed.jpg"), fixed)
cv2.imwrite(os.path.join(SAVE_DIR, "step3_final.jpg"), cropped)

b, g, r = cropped[:, :, 0].mean(), cropped[:, :, 1].mean(), cropped[:, :, 2].mean()
print(f"  最终颜色 B:{b:.0f} G:{g:.0f} R:{r:.0f}")
print(f"\n💾 结果保存到 {SAVE_DIR}/")
print("  step1_raw.jpg       → 旋转后原始")
print("  step2_color_fixed.jpg → 颜色修正后（含黑边）")
print("  step3_final.jpg     → 最终结果（裁边）")

print("\n" + "=" * 50)
print("✅ 成功后请用以下代码在你的项目中使用摄像头：")
print("""
import cv2
import numpy as np

PIPELINE = (
    "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1 ! "
    "video/x-raw,format=BGR,width=640,height=480 ! "
    "appsink drop=true sync=false max-buffers=1"
)

def fix_frame(frame):
    # 1. 旋转（摄像头倒装）
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    # 2. 修正通道顺序 RBG→BGR
    b, g, r = cv2.split(frame)
    frame = cv2.merge([r, b, g])
    # 3. 裁掉黑边（ISP在小分辨率下只输出部分像素）
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = gray > 8
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) and len(cols):
        frame = frame[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    return frame

cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = fix_frame(frame)
    cv2.imshow("camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
""")