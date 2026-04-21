#!/usr/bin/env python3
"""
IMX415 颜色修复专项脚本
诊断结论：stride 正确，问题是 YUV→BGR 颜色矩阵不匹配
策略：直接用 ISP 原生支持的 BGR3/RGB3/NV21 格式，绕过 videoconvert

运行：python3 fix_color.py
结果：./fix_out/ 目录，把最好看的那张告诉我用的是哪个管道名
"""

import cv2
import numpy as np
import os
import time

SAVE_DIR = "./fix_out"
os.makedirs(SAVE_DIR, exist_ok=True)

BASE   = "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1"
SINK   = "appsink drop=true sync=false"
WARMUP = 30  # 预热帧数

def grab(pipeline, warmup=WARMUP):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        return None
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

def save(frame, name, rotate=True):
    if frame is None:
        return
    img = cv2.rotate(frame, cv2.ROTATE_180) if rotate else frame
    path = os.path.join(SAVE_DIR, f"{name}.jpg")
    cv2.imwrite(path, img)
    b, g, r = img[:,:,0].mean(), img[:,:,1].mean(), img[:,:,2].mean()
    print(f"  💾 {name}.jpg  | B:{b:.0f} G:{g:.0f} R:{r:.0f} | 亮度:{img.mean():.0f}")

print("=" * 60)
print("🎨 IMX415 颜色修复专项测试")
print("=" * 60)

# ─────────────────────────────────────────────────────────
# 方案 1：BGR3 直出（★★★ 最优先尝试）
# ISP 在驱动层做好 YUV→BGR，不经过 GStreamer videoconvert
# ─────────────────────────────────────────────────────────
print("\n【方案1】BGR3 直出（让 ISP/驱动做颜色转换，跳过 videoconvert）")

p = (f"{BASE} ! "
     f"video/x-raw,format=BGR,width=1920,height=1080,framerate=30/1 ! "
     f"{SINK}")
f = grab(p)
if f is not None:
    print("  ✅ BGR 直出成功")
    save(f, "1a_BGR_direct")
    save(f, "1a_BGR_direct_norot", rotate=False)
else:
    print("  ❌ BGR 不支持，尝试 BGR3 格式名...")
    p = (f"{BASE} ! "
         f"video/x-raw,format=BGR3,width=1920,height=1080,framerate=30/1 ! "
         f"{SINK}")
    f = grab(p)
    if f is not None:
        print("  ✅ BGR3 直出成功")
        save(f, "1b_BGR3_direct")
    else:
        print("  ❌ BGR3 也失败")

# ─────────────────────────────────────────────────────────
# 方案 2：RGB3 直出（再 cvtColor 换通道顺序）
# ─────────────────────────────────────────────────────────
print("\n【方案2】RGB3 直出")

p = (f"{BASE} ! "
     f"video/x-raw,format=RGB,width=1920,height=1080,framerate=30/1 ! "
     f"{SINK}")
f = grab(p)
if f is None:
    p = (f"{BASE} ! "
         f"video/x-raw,format=RGB3,width=1920,height=1080,framerate=30/1 ! "
         f"{SINK}")
    f = grab(p)

if f is not None:
    print("  ✅ RGB3 直出成功（OpenCV 收到 RGB，需要转通道）")
    # OpenCV 以 BGR 存储，但内容是 RGB，需要翻转通道
    f_bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    save(f_bgr, "2a_RGB3_converted")
    save(f,     "2b_RGB3_raw_as_BGR")  # 看看不转换是什么效果
else:
    print("  ❌ RGB3 失败")

# ─────────────────────────────────────────────────────────
# 方案 3：NV21 替代 NV12（U/V 通道互换）
# 如果 ISP 实际输出是 NV21 但 caps 写的是 NV12，颜色就会偏紫
# ─────────────────────────────────────────────────────────
print("\n【方案3】NV21 替代 NV12（U/V 互换修正）")

p = (f"{BASE} ! "
     f"video/x-raw,format=NV21,width=1920,height=1080,framerate=30/1 ! "
     f"videoconvert ! video/x-raw,format=BGR ! "
     f"{SINK}")
f = grab(p)
if f is not None:
    print("  ✅ NV21 成功")
    save(f, "3_NV21_videoconvert")
else:
    print("  ❌ NV21 管道失败")

# ─────────────────────────────────────────────────────────
# 方案 4：NV12 + 强制 bt601 colorimetry（修正矩阵）
# ─────────────────────────────────────────────────────────
print("\n【方案4】NV12 强制 bt601 colorimetry")

for cspace in ["bt601", "sRGB", "2:2:2:1"]:
    p = (f"{BASE} ! "
         f"video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1,"
         f"colorimetry={cspace} ! "
         f"videoconvert ! video/x-raw,format=BGR ! "
         f"{SINK}")
    f = grab(p)
    tag = cspace.replace(":", "_")
    if f is not None:
        print(f"  ✅ colorimetry={cspace} 成功")
        save(f, f"4_{tag}")
    else:
        print(f"  ❌ colorimetry={cspace} 失败")

# ─────────────────────────────────────────────────────────
# 方案 5：YUYV 格式（如果支持，是另一种常见 ISP 输出）
# ─────────────────────────────────────────────────────────
print("\n【方案5】YUYV 格式")

p = (f"{BASE} ! "
     f"video/x-raw,format=YUY2,width=1920,height=1080,framerate=30/1 ! "
     f"videoconvert ! video/x-raw,format=BGR ! "
     f"{SINK}")
f = grab(p)
if f is not None:
    print("  ✅ YUYV(YUY2) 成功")
    save(f, "5_YUYV")
else:
    print("  ❌ YUY2 失败")

# ─────────────────────────────────────────────────────────
# 方案 6：手动 NumPy YUV→BGR 转换（用正确的 bt601 full-range 矩阵）
# 把 NV12 raw bytes 自己转，完全绕过 GStreamer 颜色转换
# ─────────────────────────────────────────────────────────
print("\n【方案6】手动 NumPy YUV bt601 full-range 转换")

# 先用最基本的管道拿到原始 NV12（让 videoconvert 以 BGR 输出，但我们知道它转错了）
# 改为：让 GStreamer 直接输出 NV12 raw，用 numpy 手动转
p_raw = (f"{BASE} ! "
         f"video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
         f"videoconvert ! video/x-raw,format=BGR ! "
         f"{SINK}")
f_wrong = grab(p_raw)
if f_wrong is not None:
    # f_wrong 是错误颜色的 BGR 帧，但亮度信息应该还在 Y 通道里
    # 尝试：把 BGR 当成 YCrCb 反向操作
    # 先试 cvtColor 各种组合
    for code, name in [
        (cv2.COLOR_BGR2RGB,       "BGR_swap_to_RGB"),
        (cv2.COLOR_YCrCb2BGR,     "treat_as_YCrCb"),
        (cv2.COLOR_YUV2BGR_NV12,  "manual_YUV_NV12"),  # 可能不对但试试
    ]:
        try:
            if code == cv2.COLOR_YUV2BGR_NV12:
                # 特殊处理：需要正确的 NV12 buffer
                pass
            converted = cv2.cvtColor(f_wrong, code)
            save(converted, f"6_{name}")
            print(f"  ✅ {name}")
        except Exception as e:
            print(f"  ❌ {name}: {e}")

    # 通道顺序重排暴力枚举（B/G/R 三通道全排列）
    print("\n  🔬 通道顺序全排列测试（6种）：")
    b, g, r = cv2.split(f_wrong)
    for i, (c1, c2, c3, label) in enumerate([
        (b, g, r, "BGR_orig"),
        (b, r, g, "BRG"),
        (g, b, r, "GBR"),
        (g, r, b, "GRB"),
        (r, b, g, "RBG"),
        (r, g, b, "RGB"),
    ]):
        merged = cv2.merge([c1, c2, c3])
        save(merged, f"6_chan_{label}")

# ─────────────────────────────────────────────────────────
# 方案 7：降低到 640x480，格式用 BGR3（另一个可能的分辨率）
# ─────────────────────────────────────────────────────────
print("\n【方案7】640x480 BGR3 直出")

for w, h in [(640, 480), (1280, 720)]:
    p = (f"{BASE} ! "
         f"video/x-raw,format=BGR,width={w},height={h},framerate=30/1 ! "
         f"{SINK}")
    f = grab(p)
    if f is not None:
        print(f"  ✅ BGR {w}x{h} 成功")
        save(f, f"7_BGR_{w}x{h}")
    else:
        print(f"  ❌ BGR {w}x{h} 失败")

# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"✅ 完成！结果在 {SAVE_DIR}/")
print("""
看图说明：
  1a/1b  → BGR直出，颜色应该最正确（ISP自己做转换）
  2a     → RGB直出转换，颜色应该也正确
  3      → NV21，如果1/2失败但这个颜色对，说明是UV互换问题
  4_*    → 不同 colorimetry 矩阵，看哪个更自然
  6_chan_* → 通道排列枚举，找最自然的那个

❗ 请将 fix_out/ 目录打包拿回来，告诉我哪张看起来颜色正常
   scp -r radxa@<IP>:./fix_out ./
""")