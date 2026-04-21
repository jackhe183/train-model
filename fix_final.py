#!/usr/bin/env python3
"""
IMX415 颜色修复 - 终极方案
根因：ISP 输出 Colorspace=JPEG（full-range YUV），但 videoconvert 按 limited-range 解码
修复：使用 BGR3 直出（ISP自己做转换，不经过 videoconvert）

运行：python3 fix_final.py
"""

import cv2
import numpy as np
import os

SAVE_DIR = "./fix_final_out"
os.makedirs(SAVE_DIR, exist_ok=True)

SINK = "appsink drop=true sync=false max-buffers=1"
BASE = "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1"


def grab(pipeline, warmup=40):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print(f"  ❌ 无法打开管道")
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
    b, g, r = img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean()
    print(f"  💾 {name}.jpg  B:{b:.0f} G:{g:.0f} R:{r:.0f} 亮:{img.mean():.0f}")


print("=" * 60)
print("根因：ISP Colorspace=JPEG (full-range)，videoconvert 解码错误")
print("=" * 60)

# ══════════════════════════════════════════════════════════
# 方案 A：BGR3 直出（★★★ 推荐，ISP 自己做 YUV→BGR）
# ISP 驱动在内核层做颜色转换，绕过 GStreamer videoconvert
# ══════════════════════════════════════════════════════════
print("\n【方案A】BGR3 直出（最推荐）")
for res in [("1920", "1080"), ("1280", "720"), ("640", "480")]:
    w, h = res
    p = (f"{BASE} ! "
         f"video/x-raw,format=BGR3,width={w},height={h},framerate=30/1 ! "
         f"{SINK}")
    f = grab(p)
    if f is not None:
        print(f"  ✅ BGR3 {w}x{h} 成功")
        save(f, f"A_BGR3_{w}x{h}")
        save(f, f"A_BGR3_{w}x{h}_norot", rotate=False)
    else:
        # 也试 BGR（不带3）
        p2 = (f"{BASE} ! "
              f"video/x-raw,format=BGR,width={w},height={h},framerate=30/1 ! "
              f"{SINK}")
        f2 = grab(p2)
        if f2 is not None:
            print(f"  ✅ BGR {w}x{h} 成功")
            save(f2, f"A_BGR_{w}x{h}")
        else:
            print(f"  ❌ BGR3/BGR {w}x{h} 均失败")

# ══════════════════════════════════════════════════════════
# 方案 B：RGB3 直出（OpenCV 收到后需要转通道）
# ══════════════════════════════════════════════════════════
print("\n【方案B】RGB3 直出")
p = (f"{BASE} ! "
     f"video/x-raw,format=RGB3,width=1920,height=1080,framerate=30/1 ! "
     f"{SINK}")
f = grab(p)
if f is None:
    p = p.replace("RGB3", "RGB")
    f = grab(p)

if f is not None:
    print("  ✅ RGB3 成功")
    # OpenCV 以 BGR 存储内存，但数据是 RGB，直接保存会 R/B 互换
    save(f, "B_RGB3_raw")  # 看原始效果
    save(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), "B_RGB3_fixed")  # 修正后
else:
    print("  ❌ RGB3 失败")

# ══════════════════════════════════════════════════════════
# 方案 C：NV12 + 强制 full-range colorimetry
# 让 videoconvert 知道这是 full-range，用正确矩阵
# ══════════════════════════════════════════════════════════
print("\n【方案C】NV12 强制 full-range colorimetry（修正 videoconvert）")

# GStreamer colorimetry 格式: range:matrix:transfer:primaries
# JPEG full-range = colorimetry=JPEG 或 colorimetry=1:1:13:1
for colorimetry in ["JPEG", "1:1:13:1", "bt601", "2:1:13:4"]:
    p = (f"{BASE} ! "
         f"video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1,"
         f"colorimetry={colorimetry} ! "
         f"videoconvert ! video/x-raw,format=BGR ! "
         f"{SINK}")
    f = grab(p)
    tag = colorimetry.replace(":", "_")
    if f is not None:
        print(f"  ✅ colorimetry={colorimetry}")
        save(f, f"C_NV12_{tag}")
    else:
        print(f"  ❌ colorimetry={colorimetry} 失败")

# ══════════════════════════════════════════════════════════
# 方案 D：NV12 raw → numpy 手动 full-range YUV→BGR
# 完全绕过 GStreamer 颜色转换，自己用正确矩阵
# ══════════════════════════════════════════════════════════
print("\n【方案D】手动 full-range YUV→BGR（numpy 实现）")

# 用 GRAY8 拿 Y 平面
p_y = (f"{BASE} ! "
       f"video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
       f"videoconvert ! video/x-raw,format=GRAY8 ! {SINK}")
y_frame = grab(p_y)

# 用 BGR 拿错误颜色帧（但 Y 信息是对的）
p_bgr = (f"{BASE} ! "
         f"video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
         f"videoconvert ! video/x-raw,format=BGR ! {SINK}")
bgr_wrong = grab(p_bgr)

if bgr_wrong is not None:
    # bgr_wrong 里的 B 通道实际上是 Y（亮度），因为 limited→full range 转换错误
    # 尝试用 cv2.LUT 做 full-range 拉伸修正
    # limited-range: [16,235] → full-range: [0,255]
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        v = (i - 16) * 255.0 / 219.0
        lut[i] = int(np.clip(v, 0, 255))

    corrected = cv2.LUT(bgr_wrong, lut)
    save(corrected, "D_lut_stretch")
    print("  ✅ LUT拉伸修正保存")

    # 另一种：直接用 convertScaleAbs 提亮
    bright = cv2.convertScaleAbs(bgr_wrong, alpha=1.164, beta=-18.6)
    save(bright, "D_scale_fix")
    print("  ✅ Scale修正保存")

# ══════════════════════════════════════════════════════════
# 方案 E：用 v4l2-ctl 强制设置 colorspace 为 sRGB，再抓图
# ══════════════════════════════════════════════════════════
print("\n【方案E】v4l2-ctl 强制设置 colorspace 后抓图")
import subprocess

# 先尝试设置 colorspace
result = subprocess.run([
    "v4l2-ctl", "-d", "/dev/video1",
    "--set-fmt-video-mp",
    "width=1920,height=1080,pixelformat=BGR3,colorspace=srgb"
], capture_output=True, text=True)
print(f"  设置colorspace: {result.returncode}, {result.stderr.strip()[:100]}")

p = (f"{BASE} ! "
     f"video/x-raw,format=BGR3,width=1920,height=1080 ! "
     f"{SINK}")
f = grab(p)
if f is not None:
    save(f, "E_after_colorspace_set")
    print("  ✅ 设置后抓图成功")

# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"✅ 完成！结果在 {SAVE_DIR}/")
print("""
📋 判断标准（用木门颜色判断）：
  木门应该是棕色/深棕 → 正确
  木门是紫色/品红     → 颜色矩阵错误
  木门是蓝色          → R/B 通道互换

最可能成功的是 方案A（BGR3直出） 和 方案C（JPEG colorimetry）

scp -r radxa@<IP>:./fix_final_out ./
""")

# ══════════════════════════════════════════════════════════
# 附：成功后的正式使用代码
# ══════════════════════════════════════════════════════════
WORKING_PIPELINE_TEMPLATE = '''
# 找到哪个方案成功后，用这个模板替换你的项目代码：

import cv2

# ── 方案A成功时用这个 ──
PIPELINE = (
    "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1 ! "
    "video/x-raw,format=BGR3,width=1920,height=1080,framerate=30/1 ! "
    "appsink drop=true sync=false max-buffers=1"
)

cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.rotate(frame, cv2.ROTATE_180)  # 摄像头倒装时用
    # frame 现在是正确颜色的 BGR 图像
    cv2.imshow("preview", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
'''