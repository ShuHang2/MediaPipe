import mediapipe as mp
import cv2

# 配置meidapipe
hand_drawing_utils = mp.solutions.drawing_utils  # 绘图工具
mp_hands = mp.solutions.hands  # 手部识别api
my_hands = mp_hands.Hands()  # 获取手部识别类

# 调用摄像头 0为默认摄像头
cap = cv2.VideoCapture(0)

# 循环处理每一帧
while True:
    success, img = cap.read()
    if not success:
        print('摄像头打开失败')
        break

    # 转换颜色空间
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = my_hands.process(img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 绘制手部关键点
    if results.multi_hand_landmarks:
        for hand_landmark in results.multi_hand_landmarks:
            hand_drawing_utils.draw_landmarks(
                img,
                hand_landmark,
                mp_hands.HAND_CONNECTIONS,
                mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                mp.solutions.drawing_styles.get_default_hand_connections_style()
            )

    # 镜像显示
    img = cv2.flip(img, 1)
    cv2.imshow("Hand Tracking", img)

    # 按ESC键退出（27是ESC键的ASCII码）
    if cv2.waitKey(1) & 0xFF == 27:
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()