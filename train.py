import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib


class GestureModelTrainer:
    def __init__(self, data_dir="gesture_data"):
        self.data_dir = data_dir
        self.X = []  # 特征数据
        self.y = []  # 标签数据

    def load_data(self):
        """加载手势数据"""
        print("正在加载手势数据...")
        gesture_labels = os.listdir(self.data_dir)

        for label in gesture_labels:
            label_dir = os.path.join(self.data_dir, label)
            if not os.path.isdir(label_dir):
                continue

            # 加载该标签下的所有样本
            for file_name in os.listdir(label_dir):
                file_path = os.path.join(label_dir, file_name)
                if file_path.endswith('.json'):
                    try:
                        with open(file_path, 'r') as f:
                            landmarks = json.load(f)

                        # 提取特征（这里使用归一化的相对坐标）
                        features = self._extract_features(landmarks)
                        if features is not None:
                            self.X.append(features)
                            self.y.append(label)
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")

        print(f"成功加载 {len(self.X)} 个样本，包含 {len(set(self.y))} 种手势")

    def _extract_features(self, landmarks):
        """从手部关键点提取特征"""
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

    def train_model(self, test_size=0.2, random_state=42):
        """训练手势识别模型"""
        if not self.X or not self.y:
            print("没有数据可用于训练，请先加载数据")
            return None

        print("开始训练手势识别模型...")

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state)

        # 创建并训练SVM模型
        model = SVC(kernel='rbf', probability=True)
        model.fit(X_train, y_train)

        # 在测试集上评估模型
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"模型准确率: {accuracy:.4f}")
        print("分类报告:")
        print(classification_report(y_test, y_pred))

        return model

    def save_model(self, model, model_path="gesture_model.pkl"):
        """保存训练好的模型"""
        joblib.dump(model, model_path)
        print(f"模型已保存至 {model_path}")


# 使用示例
if __name__ == "__main__":
    trainer = GestureModelTrainer()
    trainer.load_data()

    if trainer.X and trainer.y:
        model = trainer.train_model()
        if model:
            trainer.save_model(model)