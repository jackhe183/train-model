#!/usr/bin/env python3
"""
Radxa Cubie A7Z + IMX415 摄像头深度诊断脚本
排查：紫色偏色 / 图像倒立 / 画面过暗

用法：
    python3 diagnose_camera.py

结果：
    ./diag_out/ 目录下会生成所有诊断图片和文本报告
    把整个 diag_out/ 目录拷到 PC 上检查
"""

import cv2
import subprocess
import os
import sys
import time
import json
import numpy as np
from datetime import datetime

SAVE_DIR = "./diag_out"
os.makedirs(SAVE_DIR, exist_ok=True)

LOG_PATH = os.path.join(SAVE_DIR, "report.txt")
log_lines = []

def log(msg=""):
    print(msg)
    log_lines.append(msg)

def run_cmd(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "[TIMEOUT]"
    except Exception as e:
        return f"[ERROR: {e}]"

def save(frame, tag, rotate=0, enhance_brightness=False, enhance_color=False):
    """
    保存帧到文件。
    rotate: 0=不旋转, 90=顺时针90, 180=倒置, 270=顺时针270
    """
    img = frame.copy()

    if rotate == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if enhance_brightness:
        # CLAHE 自适应直方图均衡（不改变色调，只提亮度）
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    if enhance_color:
        # 白平衡补偿：把每个通道归一化到同等平均亮度
        b_ch, g_ch, r_ch = cv2.split(img.astype(np.float32))
        avg = (b_ch.mean() + g_ch.mean() + r_ch.mean()) / 3
        scale_b = avg / (b_ch.mean() + 1e-6)
        scale_g = avg / (g_ch.mean() + 1e-6)
        scale_r = avg / (r_ch.mean() + 1e-6)
        img = cv2.merge([
            np.clip(b_ch * scale_b, 0, 255).astype(np.uint8),
            np.clip(g_ch * scale_g, 0, 255).astype(np.uint8),
            np.clip(r_ch * scale_r, 0, 255).astype(np.uint8),
        ])

    path = os.path.join(SAVE_DIR, f"{tag}.jpg")
    cv2.imwrite(path, img)
    return path

def analyze_frame(frame):
    """分析帧的颜色和亮度，返回诊断信息"""
    b = frame[:, :, 0].astype(float)
    g = frame[:, :, 1].astype(float)
    r = frame[:, :, 2].astype(float)
    bm, gm, rm = b.mean(), g.mean(), r.mean()
    brightness = (bm + gm + rm) / 3

    # 判断偏色
    max_ch = max(bm, gm, rm)
    min_ch = min(bm, gm, rm)
    color_bias = "正常"
    if max_ch > 0 and (max_ch - min_ch) / (max_ch + 1e-6) > 0.4:
        if bm == max_ch and rm > gm:
            color_bias = "⚠️ 严重紫色偏色（B+R高，G低）→ stride对齐问题"
        elif bm == max_ch:
            color_bias = "⚠️ 偏蓝"
        elif rm == max_ch:
            color_bias = "⚠️ 偏红"
        elif gm == max_ch:
            color_bias = "⚠️ 偏绿"

    dark_warning = ""
    if brightness < 30:
        dark_warning = "⚠️ 极暗（可能 ISP 未初始化或曝光极低）"
    elif brightness < 60:
        dark_warning = "⚠️ 偏暗（ISP 预热不足或曝光偏低）"
    else:
        dark_warning = "✅ 亮度正常"

    return {
        "B": round(bm, 1), "G": round(gm, 1), "R": round(rm, 1),
        "brightness": round(brightness, 1),
        "color_bias": color_bias,
        "dark_warning": dark_warning,
    }

def grab_frames(pipeline, warmup=20):
    """打开管道，预热，读一帧，返回 (success, frame, open_ok)"""
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        return False, None, False
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    return ret, frame, True

# ─────────────────────────────────────────────
log("=" * 65)
log(f"📷 Radxa IMX415 摄像头深度诊断  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log("=" * 65)

# ═══════════════════════════════════════════════════════════════
# 第 1 步：系统级信息收集
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [1/7] 系统与驱动信息 ━━━")

log("\n▸ /dev/video* 节点：")
log(run_cmd("ls -l /dev/video* 2>&1"))

log("\n▸ IMX415 驱动加载状态（dmesg）：")
log(run_cmd("dmesg | grep -i imx415 | tail -10"))

log("\n▸ OpenCV 版本与 GStreamer 后端：")
log(run_cmd("python3 -c \"import cv2; print(cv2.__version__, cv2.__file__); print('GStreamer:', 'GStreamer' in cv2.getBuildInformation())\""))

log("\n▸ GStreamer v4l2src 插件状态：")
log(run_cmd("gst-inspect-1.0 v4l2src 2>&1 | head -6"))

log("\n▸ ISP 库是否存在：")
log(run_cmd("ls -lh /usr/lib/aarch64-linux-gnu/libAWIspApi.so 2>&1"))
log(run_cmd("ldconfig -p | grep AWIsp"))

# ═══════════════════════════════════════════════════════════════
# 第 2 步：v4l2 设备详细信息（重点看 stride）
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [2/7] v4l2 设备详情（stride / 格式 / 控制项）━━━")

log("\n▸ 支持格式与分辨率（video1）：")
log(run_cmd("v4l2-ctl --device=/dev/video1 --list-formats-ext 2>&1"))

log("\n▸ 当前格式详情（含实际 stride/bytesperline）：")
log(run_cmd("v4l2-ctl --device=/dev/video1 --get-fmt-video 2>&1"))

log("\n▸ 曝光 / 增益 / 亮度控制项：")
log(run_cmd("v4l2-ctl --device=/dev/video1 --list-ctrls 2>&1"))

log("\n▸ 当前曝光与增益值：")
for ctrl in ["exposure", "gain", "brightness", "auto_exposure", "exposure_auto",
             "analogue_gain", "digital_gain"]:
    out = run_cmd(f"v4l2-ctl --device=/dev/video1 --get-ctrl={ctrl} 2>&1")
    if "failed" not in out.lower() and "error" not in out.lower() and out:
        log(f"  {ctrl}: {out}")

# ═══════════════════════════════════════════════════════════════
# 第 3 步：GStreamer 层面获取 stride 信息
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [3/7] GStreamer caps/stride 深度分析 ━━━")
log("▸ 抓取 NV12 caps（含 stride）...")

stride_cmd = (
    "GST_DEBUG=video/x-raw:6 "
    "gst-launch-1.0 -v v4l2src device=/dev/video1 en-awisp=1 en-largemode=1 num-buffers=3 ! "
    "video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
    "fakesink 2>&1 | grep -Ei 'stride|offset|NV12|width.*height|plane'"
)
log(run_cmd(stride_cmd, timeout=30))

# ═══════════════════════════════════════════════════════════════
# 第 4 步：pipeline 变体测试（核心：修复紫色）
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [4/7] 各种 Pipeline 测试（修复颜色/倒立/暗） ━━━")

BASE = "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1"
SINK = "appsink drop=true sync=false"

pipelines = {
    # ── 颜色修复系列 ──────────────────────────────────────────
    "A_base_1080p": (
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    "B_videoscale_fix": (
        # videoscale 会强制重新分配内存对齐，可能修复 stride 问题
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoscale ! videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    "C_resize_to_640": (
        # 降分辨率，强制 videoscale 重新分配 buffer
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoscale ! video/x-raw,width=640,height=360 ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    "D_via_BGRx": (
        # 先转 BGRx 再转 BGR，双重 videoconvert 有时能绕过 stride bug
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoconvert ! video/x-raw,format=BGRx ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    "E_via_I420": (
        # NV12→I420→BGR，换个中间格式路径
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoconvert ! video/x-raw,format=I420 ! "
        f"videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    "F_raw_BGR_no_capsfilter": (
        # 去掉中间 caps filter，让 GStreamer 自动协商
        f"{BASE} ! videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    # ── 曝光/预热系列 ────────────────────────────────────────
    "G_warmup_60frames": (
        # 多预热 60 帧，让 ISP AE 充分稳定
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoscale ! videoconvert ! video/x-raw,format=BGR ! {SINK}"
    ),
    # ── 旋转系列（在 pipeline 内旋转，不依赖 Python）─────────
    "H_gst_rotate_180": (
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoscale ! videoconvert ! video/x-raw,format=BGR ! "
        f"videoflip method=rotate-180 ! {SINK}"
    ),
}

warmup_map = {
    "G_warmup_60frames": 60,
}

results = {}
log(f"\n{'管道名':<28} {'亮度':>6} {'B':>6} {'G':>6} {'R':>6}  颜色状态")
log("-" * 90)

for name, pipe in pipelines.items():
    warmup = warmup_map.get(name, 20)
    ok, frame, opened = grab_frames(pipe, warmup)

    if not opened:
        log(f"  {name:<28} ❌ 管道打开失败")
        results[name] = "open_failed"
        continue
    if not ok or frame is None:
        log(f"  {name:<28} ❌ 读帧失败（管道已开）")
        results[name] = "read_failed"
        continue

    info = analyze_frame(frame)
    results[name] = info

    log(f"  {name:<28} {info['brightness']:>6.1f} {info['B']:>6.1f} {info['G']:>6.1f} "
        f"{info['R']:>6.1f}  {info['color_bias']} | {info['dark_warning']}")

    # 保存多个版本方便对比
    save(frame, f"{name}_raw")                          # 原始
    save(frame, f"{name}_rot180")                       # 旋转
    save(frame, f"{name}_rot180_bright", rotate=180, enhance_brightness=True)   # 旋转+提亮
    save(frame, f"{name}_rot180_color",  rotate=180, enhance_color=True)        # 旋转+白平衡
    save(frame, f"{name}_rot180_full",   rotate=180,
         enhance_brightness=True, enhance_color=True)   # 旋转+提亮+白平衡

# ═══════════════════════════════════════════════════════════════
# 第 5 步：手动曝光测试
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [5/7] 手动曝光测试 ━━━")

# 尝试几种曝光值
for exp_val in [2000, 10000, 30000]:
    run_cmd(f"v4l2-ctl --device=/dev/video1 --set-ctrl=exposure_auto=1 2>&1")
    run_cmd(f"v4l2-ctl --device=/dev/video1 --set-ctrl=exposure={exp_val} 2>&1")
    time.sleep(0.3)

    pipe = (
        f"{BASE} ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
        f"videoscale ! videoconvert ! video/x-raw,format=BGR ! {SINK}"
    )
    ok, frame, opened = grab_frames(pipe, warmup=10)
    if ok and frame is not None:
        info = analyze_frame(frame)
        log(f"  exposure={exp_val:<6}  亮度={info['brightness']:.1f}  "
            f"BGR=({info['B']:.0f},{info['G']:.0f},{info['R']:.0f})")
        save(frame, f"manual_exp_{exp_val}_rot180", rotate=180)
        save(frame, f"manual_exp_{exp_val}_rot180_full", rotate=180,
             enhance_brightness=True, enhance_color=True)
    else:
        log(f"  exposure={exp_val}  ❌ 读帧失败")

# 恢复自动曝光
run_cmd("v4l2-ctl --device=/dev/video1 --set-ctrl=exposure_auto=3 2>&1")
log("  ↩️  已恢复自动曝光")

# ═══════════════════════════════════════════════════════════════
# 第 6 步：stride 计算推断
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [6/7] Stride 对齐自动推断 ━━━")
log("""
NV12 格式说明：
  - 每行 Y 数据理论上 = width = 1920 字节
  - 全志 ISP 可能对齐到 2048（下一个 2^n）或 2048 字节边界
  - 若 stride=2048，则每行多出 128 字节 padding
  - videoconvert 按 stride=1920 解析时，UV 平面全部偏移 → 紫色

stride 对齐常见值（针对 1920）：
  - 1920（标准，无padding）
  - 1952（32字节对齐）
  - 1984（64字节对齐）  
  - 2048（128字节对齐，全志常见）
""")

# 尝试通过 GStreamer pad 探针获取实际 stride
# 将 num-buffers 限制为少量，避免长时间阻塞
stride_probe_cmd = (
    "timeout 15 gst-launch-1.0 -v "
    "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1 num-buffers=5 ! "
    "video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
    "identity silent=false ! "
    "fakesink 2>&1 | grep -i 'stride\\|stride\\|bytesperline\\|offset\\|plane\\|NV12'"
)
log("▸ GStreamer -v 中的 stride 信息：")
log(run_cmd(stride_probe_cmd, timeout=20))

# ═══════════════════════════════════════════════════════════════
# 第 7 步：最终结论与建议修复方案
# ═══════════════════════════════════════════════════════════════
log("\n━━━ [7/7] 综合诊断结论 ━━━")

# 找出颜色最正常的管道（BGR 最均衡）
best_name = None
best_balance = float("inf")
for name, info in results.items():
    if not isinstance(info, dict):
        continue
    b, g, r = info["B"], info["G"], info["R"]
    if g < 5:  # 绿通道几乎为 0，颜色肯定错
        continue
    balance = abs(b - g) + abs(r - g)  # 越小越均衡
    if balance < best_balance:
        best_balance = balance
        best_name = name

log(f"\n🏆 BGR 最均衡的管道：{best_name}（不均衡度={best_balance:.1f}）")

# 检查 B_videoscale_fix 是否修复了颜色
if "B_videoscale_fix" in results and isinstance(results["B_videoscale_fix"], dict):
    r_info = results["B_videoscale_fix"]
    if "正常" in r_info["color_bias"]:
        log("\n✅ videoscale 修复了颜色问题！建议在正式 pipeline 中加入 videoscale")
    else:
        log("\n⚠️ videoscale 未能完全修复，可能需要明确指定 stride")

log("""
─────────────────────────────────────────────
修复建议（按问题逐一）：

【紫色偏色】
  原因：ISP 输出的 NV12 buffer stride ≠ 1920，videoconvert 解析错位
  修复：在 pipeline 中 NV12 capsfilter 后面加 videoscale
    改：... NV12,width=1920,height=1080 ! videoscale ! videoconvert ...
  若仍不对：在 collect_emotions_headless.py 里读出 frame 后用：
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  （如果颜色通道顺序错）
    或者切换到 BGRx 中间格式

【图像倒立】
  原因：摄像头物理安装倒置，且代码里旋转行被注释
  修复：恢复 collect_emotions_headless.py 第89行的注释：
    frame = cv2.rotate(frame, cv2.ROTATE_180)  ← 把注释符去掉
  或在 pipeline 末尾加 videoflip method=rotate-180

【画面过暗】
  原因1：ISP AE 预热不足（5帧不够，需要30~60帧）
  修复：把 for _ in range(5) 改为 for _ in range(40)
  原因2：stride 错误导致 Y 亮度数据被误读
  修复：先解决 stride 问题，颜色对了亮度大概率也会好转
─────────────────────────────────────────────
""")

log(f"\n📁 所有诊断图片已保存到 {SAVE_DIR}/")
log(f"   共 {len(os.listdir(SAVE_DIR))} 个文件")
log(f"   请将整个目录 scp 到 PC 检查：")
log(f"   scp -r radxa@<板子IP>:{os.path.abspath(SAVE_DIR)} ./")

# 保存文本报告
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
log(f"\n📄 文字报告已保存：{LOG_PATH}")
log("\n✅ 诊断完成")