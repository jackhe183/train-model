#!/usr/bin/env python3
"""
针对性修复：BGR直出通道顺序修正 + 1080p格式问题
"""
import cv2
import numpy as np
import os

SAVE_DIR = "./fix_v3_out"
os.makedirs(SAVE_DIR, exist_ok=True)
SINK = "appsink drop=true sync=false max-buffers=1"
BASE = "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1"

def grab(pipeline, warmup=40):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        return None
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

def save(img, name, rotate=True):
    if img is None:
        return
    out = cv2.rotate(img, cv2.ROTATE_180) if rotate else img
    path = os.path.join(SAVE_DIR, f"{name}.jpg")
    cv2.imwrite(path, out)
    b, g, r = out[:,:,0].mean(), out[:,:,1].mean(), out[:,:,2].mean()
    print(f"  💾 {name}.jpg  B:{b:.0f} G:{g:.0f} R:{r:.0f}")

print("=" * 60)
print("阶段1：640x480 BGR直出 - 6种通道排列（找正确顺序）")
print("=" * 60)
# 640x480 效果最接近真实，只需找正确通道顺序
p = (f"{BASE} ! video/x-raw,format=BGR,width=640,height=480 ! {SINK}")
f = grab(p)
if f is not None:
    print(f"  原始shape: {f.shape}")
    b, g, r = cv2.split(f)
    combos = [
        (b, g, r, "BGR_orig"),   # 原始
        (r, g, b, "RGB"),        # R/B互换
        (g, b, r, "GBR"),
        (g, r, b, "GRB"),
        (b, r, g, "BRG"),
        (r, b, g, "RBG"),
    ]
    for c0, c1, c2, name in combos:
        merged = cv2.merge([c0, c1, c2])
        save(merged, f"1_{name}_640x480")
    print("  ✅ 6种通道排列已保存，找木门是棕色的那张")
else:
    print("  ❌ 640x480 BGR失败")

print("\n" + "=" * 60)
print("阶段2：1080p 为什么绿色 - 尝试不加 framerate 限制")
print("=" * 60)

# 不指定framerate，让ISP自己选
for fmt in ["BGR", "NV12", "NV21", "YUY2", "GREY"]:
    p = (f"{BASE} ! video/x-raw,format={fmt},width=1920,height=1080 ! "
         f"{'videoconvert ! video/x-raw,format=BGR ! ' if fmt not in ('BGR',) else ''}{SINK}")
    f = grab(p)
    if f is not None:
        h, w = f.shape[:2]
        print(f"  ✅ 1080p {fmt}: {w}x{h}")
        save(f, f"2_1080p_{fmt}_raw")
        # 同时保存通道互换版
        if f.ndim == 3:
            save(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), f"2_1080p_{fmt}_RGBswap")
    else:
        print(f"  ❌ 1080p {fmt}")

print("\n" + "=" * 60)
print("阶段3：用 video/x-raw 不指定格式，让GStreamer自动协商")
print("=" * 60)

# 完全不指定format，让caps自动协商
for res in [("640","480"), ("1280","720"), ("1920","1080")]:
    w, h = res
    # 方式1：完全自动
    p = (f"{BASE} ! "
         f"videoconvert ! video/x-raw,format=BGR,width={w},height={h} ! {SINK}")
    f = grab(p)
    if f is not None:
        fw = f.shape[1]
        print(f"  ✅ auto-negotiate {w}x{h}: 实际{fw}x{f.shape[0]}")
        save(f, f"3_autoneg_{w}x{h}")
        # 也保存R/B互换
        save(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), f"3_autoneg_{w}x{h}_RGBswap")
    else:
        print(f"  ❌ auto-negotiate {w}x{h}")

print("\n" + "=" * 60)
print("阶段4：检查黑边问题 - 实际有效图像区域")
print("=" * 60)

p = (f"{BASE} ! video/x-raw,format=BGR,width=640,height=480 ! {SINK}")
f = grab(p)
if f is not None:
    # 找非黑色区域
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    nonzero_cols = np.where(gray.mean(axis=0) > 5)[0]
    nonzero_rows = np.where(gray.mean(axis=1) > 5)[0]
    if len(nonzero_cols) > 0 and len(nonzero_rows) > 0:
        x1, x2 = nonzero_cols[0], nonzero_cols[-1]
        y1, y2 = nonzero_rows[0], nonzero_rows[-1]
        print(f"  有效区域: x={x1}~{x2}, y={y1}~{y2}")
        print(f"  有效宽={x2-x1}, 有效高={y2-y1}")
        cropped = f[y1:y2, x1:x2]
        save(cropped, "4_cropped_valid_area")
        # R/B互换版
        save(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), "4_cropped_RGBswap")
    else:
        print("  全黑帧？")

print("\n" + "=" * 60)
print(f"✅ 完成！结果在 {SAVE_DIR}/")
print("""
重点看：
  1_RGB_640x480.jpg      ← 最可能正确（R/B互换修正）
  3_autoneg_*            ← 自动协商格式的结果
  4_cropped_RGBswap.jpg  ← 裁剪+修正版

判断标准：木门=棕色 ✓，白色衬衣=白色 ✓，天花板=白色 ✓
""")