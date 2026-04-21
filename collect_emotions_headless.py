#!/usr/bin/env python3
"""
稳定版情绪数据采集脚本 - 基于已验证的 ai_pet_core.py 修改
功能：实时显示人脸/微笑状态，按 Enter 保存当前帧，按 S 切换情绪，按 Q 退出。
注意：图像将保持原始方向（倒置），采集完成后在 PC 上批量旋转。
"""

import cv2
import mediapipe as mp
import time
import os
import sys
import math
import select
import termios
import tty
from datetime import datetime

# ================== 配置 ==================
EMOTIONS = ["neutral", "happy", "sad", "angry", "surprise"]
BASE_SAVE_DIR = "./emotion_dataset_final"

# 使用已验证的管道（与 ai_pet_core.py 完全一致）
PIPELINE = (
    "v4l2src device=/dev/video1 en-awisp=1 en-largemode=1 ! "
    "video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=true sync=false"
)

# MediaPipe 配置（与 ai_pet_core.py 完全一致）
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

SAVE_ORIGINAL_SIZE = True   # 保存 1080p 原图
LOG_INTERVAL = 2.0          # 控制台状态打印间隔（秒）
# ==========================================

def get_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def detect_smile(landmarks):
    """通过嘴角宽高比判断微笑（与 ai_pet_core.py 完全一致）"""
    mouth_width = get_distance(landmarks[61], landmarks[291])
    mouth_height = get_distance(landmarks[13], landmarks[14])
    return (mouth_width / (mouth_height + 1e-6)) > 2.5

class EmotionCollector:
    def __init__(self):
        for emo in EMOTIONS:
            os.makedirs(os.path.join(BASE_SAVE_DIR, emo), exist_ok=True)
        print(f"✅ 数据集目录: {BASE_SAVE_DIR}")
        for emo in EMOTIONS:
            print(f"   📁 {emo}: {os.path.join(BASE_SAVE_DIR, emo)}")

        self.current_emotion_idx = 0
        self.current_emotion = EMOTIONS[self.current_emotion_idx]
        self.saved_count = {emo: 0 for emo in EMOTIONS}

        self.cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            print("❌ 摄像头管道打开失败")
            sys.exit(1)
        print("✅ 摄像头已就绪 (1920x1080 @ 30fps)")

        # 状态变量
        self.fps_start = time.time()
        self.fps_frames = 0
        self.fps_display = 0.0
        self.last_face_detected = False
        self.last_smile_detected = False
        self.last_brightness = 0.0

        # 终端设置（用于非阻塞按键）
        self.old_settings = termios.tcgetattr(sys.stdin)

    def compute_brightness(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray.mean()

    def switch_emotion(self):
        self.current_emotion_idx = (self.current_emotion_idx + 1) % len(EMOTIONS)
        self.current_emotion = EMOTIONS[self.current_emotion_idx]
        print(f"\n🔄 切换情绪: 【 {self.current_emotion.upper()} 】 (已保存 {self.saved_count[self.current_emotion]} 张)")

    def save_frame(self, frame):
        if not SAVE_ORIGINAL_SIZE:
            frame = cv2.resize(frame, (640, 360))
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"{self.current_emotion}_{ts}.jpg"
        path = os.path.join(BASE_SAVE_DIR, self.current_emotion, fname)

        if cv2.imwrite(path, frame):
            self.saved_count[self.current_emotion] += 1
            face_status = "✅人脸" if self.last_face_detected else "⚠️无人脸"
            print(f"💾 已保存 [{self.current_emotion}] #{self.saved_count[self.current_emotion]} | {face_status} | 亮度 {self.last_brightness:.1f}")
        else:
            print(f"❌ 保存失败: {path}")

    def check_keyboard(self):
        if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
            return sys.stdin.read(1)
        return None

    def run(self):
        print("\n🎬 开始采集（无旋转），控制台交互:")
        print("   [Enter/空行] 保存当前帧")
        print("   [s]          切换情绪")
        print("   [q]          退出\n")
        print(f"当前情绪: 【 {self.current_emotion.upper()} 】")
        print("-" * 50)

        tty.setraw(sys.stdin.fileno())

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠️ 读取帧失败")
                    continue

                # --- 关键：不做任何旋转，与 ai_pet_core.py 保持一致 ---
                # frame = cv2.rotate(frame, cv2.ROTATE_180)   # 已禁用

                # MediaPipe 推理（与 ai_pet_core.py 完全一致）
                small = cv2.resize(frame, (640, 360))
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_small)

                self.last_face_detected = results.multi_face_landmarks is not None
                if self.last_face_detected:
                    landmarks = results.multi_face_landmarks[0].landmark
                    self.last_smile_detected = detect_smile(landmarks)
                    state_str = "Smiling! 😄" if self.last_smile_detected else "Neutral 😐"
                else:
                    self.last_smile_detected = False
                    state_str = "No Face 🕵️"

                self.last_brightness = self.compute_brightness(frame)

                # FPS 计算与定期状态打印（同 ai_pet_core.py）
                self.fps_frames += 1
                now = time.time()
                if now - self.fps_start >= LOG_INTERVAL:
                    self.fps_display = self.fps_frames / (now - self.fps_start)
                    print(f"[{time.strftime('%H:%M:%S')}] FPS: {self.fps_display:.1f} | {state_str} | 亮度: {self.last_brightness:.1f}")
                    self.fps_frames = 0
                    self.fps_start = now

                # 键盘交互
                key = self.check_keyboard()
                if key:
                    if key in ('\r', '\n'):
                        self.save_frame(frame)
                    elif key.lower() == 's':
                        self.switch_emotion()
                    elif key.lower() == 'q':
                        print("\n🛑 用户退出")
                        break

        except KeyboardInterrupt:
            print("\n🛑 Ctrl+C 退出")
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
            self.cap.release()
            face_mesh.close()
            print("\n📊 采集统计:")
            total = 0
            for emo in EMOTIONS:
                cnt = self.saved_count[emo]
                total += cnt
                print(f"   {emo}: {cnt} 张")
            print(f"   总计: {total} 张")
            print("👋 完成")

if __name__ == "__main__":
    collector = EmotionCollector()
    collector.run()