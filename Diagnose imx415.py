#!/usr/bin/env python3
"""
Radxa Cubie A7Z + IMX415 (Radxa 4K Camera) 深度诊断脚本
目标：找到正确的stride + 颜色格式组合

运行：python3 diagnose_imx415.py
结果：./diag_out/ 目录
"""

import cv2
import numpy as np
import os
import subprocess

SAVE_DIR = "./diag_out"
os.makedirs(SAVE_DIR, exist_ok=True)

SINK = "appsink drop=true sync=false max-buffers=1"
WARMUP = 40


def log(msg):
    print(msg)


def grab_raw(pipeline, warmup=WARMUP):
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        return None
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def save(img, name, rotate180=False):
    if img is None:
        return
    out = cv2.rotate(img, cv2.ROTATE_180) if rotate180 else img
    path = os.path.join(SAVE_DIR, f"{name}.jpg")
    cv2.imwrite(path, out)
    h, w = out.shape[:2]
    b = out[:, :, 0].mean()
    g = out[:, :, 1].mean()
    r = out[:, :, 2].mean()
    log(f"  💾 {name}.jpg [{w}x{h}] B:{b:.0f} G:{g:.0f} R:{r:.0f} 亮:{out.mean():.0f}")


# ─────────────────────────────────────────────────────────
# 步骤0：探测设备信息
# ─────────────────────────────────────────────────────────
log("=" * 60)
log("🔍 步骤0：探测摄像头设备信息")
log("=" * 60)

for dev in ["/dev/video0", "/dev/video1", "/dev/video2"]:
    result = subprocess.run(
        ["v4l2-ctl", "--device", dev, "--list-formats-ext"],
        capture_output=True, text=True
    )
    if result.returncode == 0 and result.stdout.strip():
        log(f"\n📷 {dev} 支持的格式：")
        log(result.stdout[:2000])  # 截断避免太长
    else:
        log(f"  {dev} 不可用")

# 查询ISP能力
result = subprocess.run(
    ["v4l2-ctl", "--device", "/dev/video1", "--all"],
    capture_output=True, text=True
)
if result.returncode == 0:
    log("\n📷 /dev/video1 完整信息（前3000字符）：")
    log(result.stdout[:3000])

# ─────────────────────────────────────────────────────────
# 步骤1：用GStreamer探测实际输出格式
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔍 步骤1：用 GStreamer caps 探测实际输出")
log("=" * 60)

BASE_PARAMS = "en-awisp=1 en-largemode=1"

for device in ["/dev/video0", "/dev/video1"]:
    log(f"\n  测试设备 {device}:")
    result = subprocess.run(
        ["gst-launch-1.0", "-v",
         f"v4l2src device={device} {BASE_PARAMS}", "!",
         "videoconvert", "!",
         "fakesink", "num-buffers=1"],
        capture_output=True, text=True, timeout=15
    )
    if "width" in result.stderr or "format" in result.stderr:
        # 提取caps信息
        for line in result.stderr.split('\n'):
            if 'video/x-raw' in line or 'format' in line.lower():
                log(f"    {line.strip()}")

# ─────────────────────────────────────────────────────────
# 步骤2：检测真实stride（通过分析原始输出）
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔍 步骤2：stride 检测")
log("=" * 60)

# 先用NV12抓一帧，分析实际行宽
# 注意：OpenCV通过GStreamer拿到的frame.shape会反映实际分配的buffer
test_pipes = [
    # (管道, 描述)
    (
        f"v4l2src device=/dev/video1 {BASE_PARAMS} ! "
        f"video/x-raw,format=NV12,width=1920,height=1080 ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}",
        "NV12-videoconvert-BGR"
    ),
    (
        f"v4l2src device=/dev/video1 {BASE_PARAMS} ! "
        f"video/x-raw,format=BGR,width=1920,height=1080 ! "
        f"{SINK}",
        "BGR-direct"
    ),
    (
        f"v4l2src device=/dev/video0 {BASE_PARAMS} ! "
        f"video/x-raw,format=NV12,width=1920,height=1080 ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}",
        "video0-NV12-videoconvert-BGR"
    ),
]

for pipe, desc in test_pipes:
    f = grab_raw(pipe)
    if f is not None:
        h, w, c = f.shape
        log(f"  ✅ {desc}: shape={f.shape}, dtype={f.dtype}")
        log(f"     实际宽={w}, 期望宽=1920, stride比={w / 1920:.3f}")
        if w != 1920:
            log(f"     ⚠️  stride不匹配！实际width={w}")
    else:
        log(f"  ❌ {desc}: 失败")

# ─────────────────────────────────────────────────────────
# 步骤3：尝试正确的stride修正
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔧 步骤3：stride 修正测试")
log("=" * 60)

# Radxa ISP 常见的stride对齐值：32字节, 64字节, 128字节, 256字节
# 对于1920宽: 可能的stride = 1920, 1952, 1984, 2048
common_strides = [1920, 1952, 1984, 2048, 2112, 2176]

BASE = f"v4l2src device=/dev/video1 {BASE_PARAMS}"

# 先用最宽松的方式抓一帧做stride分析
raw_pipe = (
    f"{BASE} ! "
    f"video/x-raw,format=NV12,width=1920,height=1080 ! "
    f"videoconvert ! video/x-raw,format=GRAY8 ! {SINK}"
)
gray_frame = grab_raw(raw_pipe)

if gray_frame is not None:
    h, w = gray_frame.shape[:2]
    log(f"  GRAY8帧: {w}x{h}")

    # 检查每行是否有规律性的错位
    # 如果stride!=width, 图像会有斜线
    # 通过计算相邻行的相关性来估计stride
    row1 = gray_frame[100, :].astype(float)
    row2 = gray_frame[101, :].astype(float)

    # 在不同offset下计算相关性
    best_offset = 0
    best_corr = 0
    for offset in range(-64, 65):
        if offset == 0:
            continue
        try:
            if offset > 0:
                c = np.corrcoef(row1[:-offset], row2[offset:])[0, 1]
            else:
                c = np.corrcoef(row1[-offset:], row2[:offset])[0, 1]
            if abs(c) > best_corr:
                best_corr = abs(c)
                best_offset = offset
        except:
            pass
    log(f"  行间最佳偏移: {best_offset} (相关性: {best_corr:.3f})")
    if best_offset != 0:
        log(f"  推测stride = {w} + {best_offset} = {w + best_offset}")

# ─────────────────────────────────────────────────────────
# 步骤4：尝试不同的分辨率（避开stride问题）
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔧 步骤4：多分辨率 + 多格式 穷举测试")
log("=" * 60)

# 先测小分辨率验证颜色是否正常（小分辨率stride对齐通常没问题）
test_cases = [
    # (width, height, format, use_videoconvert, desc)
    # 小分辨率验证颜色
    (640, 480, "BGR", False, "640x480_BGR_direct"),
    (640, 480, "RGB", False, "640x480_RGB_direct"),
    (640, 480, "NV12", True, "640x480_NV12_vc"),
    (640, 480, "NV21", True, "640x480_NV21_vc"),
    (640, 480, "YUY2", True, "640x480_YUY2_vc"),
    (1280, 720, "BGR", False, "1280x720_BGR_direct"),
    (1280, 720, "RGB", False, "1280x720_RGB_direct"),
    (1280, 720, "NV12", True, "1280x720_NV12_vc"),
    (1280, 720, "NV21", True, "1280x720_NV21_vc"),
    (1920, 1080, "BGR", False, "1080p_BGR_direct"),
    (1920, 1080, "RGB", False, "1080p_RGB_direct"),
    (1920, 1080, "NV12", True, "1080p_NV12_vc"),
    (1920, 1080, "NV21", True, "1080p_NV21_vc"),
]

for w, h, fmt, vc, desc in test_cases:
    if vc:
        pipe = (
            f"{BASE} ! "
            f"video/x-raw,format={fmt},width={w},height={h} ! "
            f"videoconvert ! video/x-raw,format=BGR ! {SINK}"
        )
    else:
        pipe = (
            f"{BASE} ! "
            f"video/x-raw,format={fmt},width={w},height={h} ! "
            f"{SINK}"
        )

    frame = grab_raw(pipe)
    if frame is not None:
        fh, fw = frame.shape[:2]
        has_stride_issue = (fw != w)

        log(f"  ✅ {desc}: 实际={fw}x{fh} {'⚠️STRIDE!' if has_stride_issue else '✓'}")

        # 保存原始
        save(frame, f"4_{desc}_raw", rotate180=True)

        # 如果是BGR/RGB直出，也试试不同通道顺序
        if fmt in ("BGR", "RGB") and not has_stride_issue:
            b, g, r = cv2.split(frame)
            save(cv2.merge([r, g, b]), f"4_{desc}_swapped", rotate180=True)

        # 如果有stride问题，尝试裁剪到正确宽度
        if has_stride_issue:
            cropped = frame[:h, :w, :]
            save(cropped, f"4_{desc}_cropped", rotate180=True)
    else:
        log(f"  ❌ {desc}")

# ─────────────────────────────────────────────────────────
# 步骤5：NV12手动解码（完全绕过videoconvert）
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔧 步骤5：NV12 手动解码 + 正确stride裁剪")
log("=" * 60)

# 用GStreamer的identity插件获取原始bytes
# 通过appsink以GRAY8方式获取Y平面
for w, h in [(640, 480), (1280, 720), (1920, 1080)]:
    # 获取Y平面（亮度）
    pipe_y = (
        f"{BASE} ! "
        f"video/x-raw,format=NV12,width={w},height={h} ! "
        f"videoconvert ! video/x-raw,format=GRAY8 ! {SINK}"
    )
    y_frame = grab_raw(pipe_y)

    if y_frame is not None:
        fh, fw = y_frame.shape[:2]
        log(f"  Y平面 {w}x{h}: 实际={fw}x{fh}")

        if fw == w:
            log(f"    ✓ stride正常")
        else:
            log(f"    ⚠️ stride={fw}, 期望={w}")
            # 裁剪
            y_cropped = y_frame[:h, :w]
            cv2.imwrite(os.path.join(SAVE_DIR, f"5_Y_plane_{w}x{h}.jpg"), y_cropped)

# ─────────────────────────────────────────────────────────
# 步骤6：通过GStreamer pipeline直接出JPEG（ISP处理全链路）
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔧 步骤6：ISP完整链路 JPEG直出")
log("=" * 60)

# 用jpegenc直接在Radxa ISP上编码，避开颜色转换问题
for w, h in [(640, 480), (1280, 720)]:
    outfile = os.path.join(SAVE_DIR, f"6_isp_jpeg_{w}x{h}.jpg")
    result = subprocess.run([
        "gst-launch-1.0", "-e",
        f"v4l2src device=/dev/video1 {BASE_PARAMS} num-buffers=50",
        "!", f"video/x-raw,width={w},height={h}",
        "!", "videoconvert",
        "!", "jpegenc",
        "!", f"filesink location={outfile}"
    ], capture_output=True, text=True, timeout=30)

    if os.path.exists(outfile) and os.path.getsize(outfile) > 1000:
        img = cv2.imread(outfile)
        if img is not None:
            img_rot = cv2.rotate(img, cv2.ROTATE_180)
            cv2.imwrite(outfile, img_rot)
            log(f"  ✅ ISP JPEG {w}x{h}: {os.path.getsize(outfile) // 1024}KB")
        else:
            log(f"  ⚠️ JPEG写入但无法读取: {outfile}")
    else:
        log(f"  ❌ ISP JPEG {w}x{h} 失败")
        if result.stderr:
            # 只打印关键错误行
            for line in result.stderr.split('\n'):
                if 'ERROR' in line or 'error' in line or 'failed' in line.lower():
                    log(f"      {line.strip()}")

# ─────────────────────────────────────────────────────────
# 步骤7：检查是否有其他可用的媒体节点
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔍 步骤7：枚举所有媒体节点")
log("=" * 60)

result = subprocess.run(["ls", "-la", "/dev/video*"],
                        capture_output=True, text=True, shell=False)
result2 = subprocess.run("ls -la /dev/video* /dev/media* 2>/dev/null",
                         capture_output=True, text=True, shell=True)
log(result2.stdout)

# 查询media topology
result3 = subprocess.run(["media-ctl", "-d", "/dev/media0", "--print-topology"],
                         capture_output=True, text=True)
if result3.returncode == 0:
    log("\n📺 Media topology:")
    log(result3.stdout[:3000])

# ─────────────────────────────────────────────────────────
# 步骤8：尝试修改ISP寄存器/控制（如果BGR直出颜色仍然偏）
# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("🔧 步骤8：v4l2-ctl 控制参数测试")
log("=" * 60)

# 列出所有控制项
result = subprocess.run(
    ["v4l2-ctl", "--device", "/dev/video1", "--list-ctrls"],
    capture_output=True, text=True
)
if result.returncode == 0:
    log("可用控制项：")
    log(result.stdout[:2000])

# ─────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log(f"✅ 诊断完成！结果在 {SAVE_DIR}/")
log("""
📋 分析要点：
  - 步骤0的v4l2-ctl输出：看ISP支持哪些原生格式
  - 步骤2的stride检测：如果stride≠width说明有对齐问题
  - 步骤4的图片：找哪个分辨率+格式的图片颜色最自然
  - 步骤6的JPEG：如果这个颜色正常，说明是videoconvert问题
  - 步骤7的media topology：了解完整ISP链路

scp -r radxa@<IP>:./diag_out ./
同时请把终端的完整输出也复制给我
""")