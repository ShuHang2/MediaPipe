import mediapipe as mp
import cv2
import numpy as np
import joblib
import time
from PIL import Image, ImageDraw, ImageFont
from collections import deque
import RPi.GPIO as GPIO
import smbus2
import math

class GestureDetector:
    def __init__(self, model_path="gesture_model.pkl"):
        # Initialize MediaPipe hand detection
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.drawing_utils = mp.solutions.drawing_utils

        # Load trained gesture recognition model
        self.model = joblib.load(model_path)

        # Initialize camera settings
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

        # FPS calculation setup
        self.pTime = time.time()
        self.fps_list = deque(maxlen=30)
        self.frame_count = 0
        self.fps_update_interval = 30

        # Load font (specify Chinese font for compatibility)
        try:
            font_path = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
            self.font = ImageFont.truetype(font_path, 30)
        except Exception as e:
            print(f"Font loading failed: {e}")
            self.font = ImageFont.load_default()

        # LED light control initialization
        self.pins = {'pin_R': 11, 'pin_G': 12}  # Physical pin numbering
        GPIO.setmode(GPIO.BOARD)
        for pin in self.pins.values():
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)
        self.p_R = GPIO.PWM(self.pins['pin_R'], 2000)
        self.p_G = GPIO.PWM(self.pins['pin_G'], 2000)
        self.p_R.start(0)
        self.p_G.start(0)

        # Temperature sensor initialization
        self.temp_adc_addr = 0x48
        self.temp_do_pin = 11  # Physical pin number (corresponds to BCM 17)
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        self.bus = smbus2.SMBus(1)
        try:
            GPIO.setup(self.temp_do_pin, GPIO.IN)
        except Exception as e:
            print(f"Temperature sensor GPIO initialization failed: {e}")
        self.last_temp_time = 0
        self.last_temp = None
        self.temp_display = False

    def _extract_features(self, landmarks):
        """Extract hand landmark features for gesture recognition"""
        if not landmarks:
            return None
        landmarks = np.array(landmarks)
        reference_point = landmarks[0]
        normalized_landmarks = landmarks - reference_point
        return normalized_landmarks.flatten()

    def _put_text(self, img, text, position, color=(0, 255, 0)):
        """Draw text on the image with font handling"""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)
        
        try:
            draw.text(position, text, font=self.font, fill=color)
        except Exception as e:
            print(f"Text drawing error: {e}")
            default_font = ImageFont.load_default()
            draw.text(position, text, font=default_font, fill=color)
            
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def set_color(self, r, g):
        """Set LED color by duty cycle"""
        self.p_R.ChangeDutyCycle(r)
        self.p_G.ChangeDutyCycle(g)
    
    def set_red_light(self):
        """Turn on red light"""
        self.set_color(100, 0)

    def set_white_light(self, brightness):
        """Turn on white light with specified brightness"""
        self.set_color(brightness, brightness)

    def lights_off(self):
        """Turn off all lights"""
        self.set_color(0, 0)
    
    def destroy_lights(self):
        """Clean up GPIO resources for lights"""
        self.p_R.stop()
        self.p_G.stop()
        for pin in self.pins.values():
            GPIO.output(pin, GPIO.LOW)
        GPIO.cleanup()

    def get_temperature(self):
        """Read temperature from sensor"""
        try:
            self.bus.write_byte(self.temp_adc_addr, 0x40)
            self.bus.read_byte(self.temp_adc_addr)
            analog_val = self.bus.read_byte(self.temp_adc_addr)
            vr = 5 * float(analog_val) / 255
            rt = 10000 * vr / (5 - vr)
            temp = 1 / (((math.log(rt / 10000)) / 3950) + (1 / (273.15 + 25)))
            return temp - 273.15
        except Exception as e:
            print(f"Temperature read failed: {e}")
            return None

    def detect_gesture(self):
        """Main loop for gesture detection and control"""
        last_gesture = None
        while True:
            success, img = self.cap.read()
            if not success:
                print("Failed to read camera")
                break
            img = cv2.resize(img, (1280, 720))
            current_time = time.time()
            self.frame_count += 1
            
            # Update FPS calculation periodically
            if self.frame_count % self.fps_update_interval == 0:
                fps = self.fps_update_interval / (current_time - self.pTime)
                self.fps_list.append(fps)
                self.pTime = current_time
            avg_fps = sum(self.fps_list) / len(self.fps_list) if self.fps_list else 0

            # Process hand detection
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)
            gesture_detected = None
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.drawing_utils.draw_landmarks(
                        img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    landmarks = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
                    features = self._extract_features(landmarks)
                    
                    if features is not None:
                        # Predict gesture with machine learning model
                        features = features.reshape(1, -1)
                        gesture_probs = self.model.predict_proba(features)[0]
                        gesture_idx = np.argmax(gesture_probs)
                        gesture_label = self.model.classes_[gesture_idx]
                        confidence = gesture_probs[gesture_idx]
                        
                        if confidence > 0.7:
                            text = f"Gesture: {gesture_label} ({confidence:.2f})"
                            img = self._put_text(img, text, (10, 30))
                            gesture_detected = gesture_label

            # Light control logic based on detected gesture
            if gesture_detected == "0":
                self.set_red_light()
                self.temp_display = False
            elif gesture_detected == "1":
                self.set_white_light(66)
                self.temp_display = False
            elif gesture_detected == "2":
                self.set_white_light(33)
                self.temp_display = False
            elif gesture_detected == "3":
                self.lights_off()
                self.temp_display = False
            elif gesture_detected == "4":
                self.temp_display = True
            else:
                self.temp_display = False

            # Temperature display logic
            if self.temp_display:
                now = time.time()
                if now - self.last_temp_time > 1:
                    self.last_temp = self.get_temperature()
                    self.last_temp_time = now
                if self.last_temp is not None:
                    temp_text = f"Temp: {self.last_temp:.2f}°C"
                    img = self._put_text(img, temp_text, (10, 100), color=(255, 0, 0))

            # Display FPS
            fps_text = f"FPS: {int(avg_fps)}"
            img = self._put_text(img, fps_text, (10, 60))
            
            cv2.imshow("Gesture Recognition", img)
            if cv2.waitKey(1) & 0xFF == 27:  # Exit on ESC key
                break

    def close(self):
        """Release resources and clean up"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.lights_off()
        self.destroy_lights()

if __name__ == "__main__":
    detector = GestureDetector()
    try:
        detector.detect_gesture()
    finally:
        detector.close()