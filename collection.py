import mediapipe as mp
import cv2
import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class GestureDataCollector:
    def __init__(self):
        # 初始化MediaPipe手部识别
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.drawing_utils = mp.solutions.drawing_utils

        # 数据存储设置
        self.data_dir = "gesture_data"
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        # 初始化摄像头
        self.cap = cv2.VideoCapture(0)

        # 加载中文字体
        try:
            self.font = ImageFont.truetype("simhei.ttf", 24)  # 尝试加载系统中的黑体字体
        except IOError:
            # 如果找不到指定字体，使用默认字体
            self.font = ImageFont.load_default()

    def _put_chinese_text(self, img, text, position, color=(0, 0, 255)):
        """使用PIL在图像上添加中文文本"""
        # 将OpenCV的BGR格式转换为RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 转换为PIL图像
        pil_img = Image.fromarray(img_rgb)

        # 创建绘图对象
        draw = ImageDraw.Draw(pil_img)

        # 绘制文本
        draw.text(position, text, font=self.font, fill=color)

        # 转换回OpenCV格式
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        return img_bgr

    def collect_data(self, gesture_label, num_samples=200):
        """收集特定手势的数据"""
        print(f"开始收集手势 '{gesture_label}' 的数据...")
        print("请将手掌正对摄像头，准备开始收集数据")

        # 创建手势数据目录
        gesture_dir = os.path.join(self.data_dir, gesture_label)
        if not os.path.exists(gesture_dir):
            os.makedirs(gesture_dir)

        sample_count = 0
        collecting = False

        while True:
            success, img = self.cap.read()
            if not success:
                print("无法读取摄像头")
                break

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            # 绘制手部关键点
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.drawing_utils.draw_landmarks(
                        img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                    # 如果正在收集数据，保存手部关键点
                    if collecting:
                        landmarks = []
                        for landmark in hand_landmarks.landmark:
                            landmarks.append([landmark.x, landmark.y, landmark.z])

                        # 保存数据
                        data_path = os.path.join(gesture_dir, f"{sample_count}.json")
                        with open(data_path, 'w') as f:
                            json.dump(landmarks, f)

                        sample_count += 1
                        print(f"已收集样本: {sample_count}/{num_samples}")

                        # 在图像上显示进度
                        progress_text = f"收集样本: {sample_count}/{num_samples}"
                        img = self._put_chinese_text(img, progress_text, (10, 30), (0, 255, 0))

            # 显示提示信息
            if not collecting:
                start_text = f"按 'c' 开始收集 '{gesture_label}' 手势数据"
                img = self._put_chinese_text(img, start_text, (10, 30))

                quit_text = "按 'q' 退出"
                img = self._put_chinese_text(img, quit_text, (10, 60))
            else:
                collecting_text = f"正在收集... {sample_count}/{num_samples}"
                img = self._put_chinese_text(img, collecting_text, (10, 30), (0, 255, 0))

                pause_text = "按 's' 暂停收集"
                img = self._put_chinese_text(img, pause_text, (10, 60), (0, 255, 0))

            # 显示图像
            cv2.imshow("手势数据收集", img)

            # 按键处理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and not collecting:
                collecting = True
            elif key == ord('s') and collecting:
                collecting = False
            elif key == ord('q') or sample_count >= num_samples:
                break

        print(f"完成收集 '{gesture_label}' 手势数据")

    def collect_multiple_gestures(self, gestures):
        """收集多种手势的数据"""
        for gesture in gestures:
            self.collect_data(gesture)

    def close(self):
        """释放资源"""
        self.cap.release()
        cv2.destroyAllWindows()


# 使用示例
if __name__ == "__main__":
    collector = GestureDataCollector()

    # 定义要收集的手势
    gestures = ["1", "2", "3", "4", "5", "ok", "手张开以及合并"]

    # 收集每种手势200个样本
    collector.collect_multiple_gestures(gestures)

    # 释放资源
    collector.close()