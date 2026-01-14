import mediapipe as mp
import cv2
import numpy as np
import joblib
import time
from PIL import Image, ImageDraw, ImageFont


class GestureDetector:
    def __init__(self, model_path="gesture_model.pkl"):
        # 初始化MediaPipe手部识别
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.drawing_utils = mp.solutions.drawing_utils

        # 加载训练好的模型
        self.model = joblib.load(model_path)

        # 初始化摄像头
        self.cap = cv2.VideoCapture(0)

        # 帧率计算
        self.pTime = 0
        self.cTime = 0

        # 加载中文字体
        try:
            self.font = ImageFont.truetype("simhei.ttf", 24)  # 尝试加载系统中的黑体字体
        except IOError:
            # 如果找不到指定字体，使用默认字体
            self.font = ImageFont.load_default()

    def _extract_features(self, landmarks):
        """从手部关键点提取特征，与训练时保持一致"""
        if not landmarks:
            return None

        # 将关键点列表转换为numpy数组
        landmarks = np.array(landmarks)

        # 提取手掌根部作为参考点
        reference_point = landmarks[0]  # 手腕点

        # 计算其他点相对于参考点的位置
        normalized_landmarks = landmarks - reference_point

        # 展平为一维特征向量
        features = normalized_landmarks.flatten()

        return features

    def _put_chinese_text(self, img, text, position, color=(0, 255, 0)):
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

    def detect_gesture(self):
        """实时检测手势"""
        while True:
            success, img = self.cap.read()
            if not success:
                print("无法读取摄像头")
                break

            # 计算帧率
            self.cTime = time.time()
            fps = 1 / (self.cTime - self.pTime)
            self.pTime = self.cTime

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            # 检测到手势
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # 绘制手部关键点
                    self.drawing_utils.draw_landmarks(
                        img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                    # 提取特征
                    landmarks = []
                    for landmark in hand_landmarks.landmark:
                        landmarks.append([landmark.x, landmark.y, landmark.z])

                    features = self._extract_features(landmarks)
                    if features is not None:
                        # 预测手势
                        features = features.reshape(1, -1)
                        gesture_probs = self.model.predict_proba(features)[0]
                        gesture_idx = np.argmax(gesture_probs)
                        gesture_label = self.model.classes_[gesture_idx]
                        confidence = gesture_probs[gesture_idx]

                        # 只显示置信度高的手势
                        if confidence > 0.7:
                            text = f"手势: {gesture_label} ({confidence:.2f})"
                            img = self._put_chinese_text(img, text, (10, 30))

            # 显示帧率
            fps_text = f"FPS: {int(fps)}"
            img = self._put_chinese_text(img, fps_text, (10, 60))

            # 显示图像
            cv2.imshow("手势识别", img)

            # 按ESC键退出
            if cv2.waitKey(1) & 0xFF == 27:
                break

    def close(self):
        """释放资源"""
        self.cap.release()
        cv2.destroyAllWindows()


# 使用示例
if __name__ == "__main__":
    detector = GestureDetector()
    detector.detect_gesture()
    detector.close()