import cv2
import numpy as np
import pyautogui
import math
import time

# config
FRAME_REDUCTION = 100 # reduce the frame region for cursor mapping (px)
SMOOTHING = 5 # higher -> smoother cursor
PINCH_THRESHOLD = 50 # pixel distance threshold for thumb-index pinch (tweak per camera)
RIGHT_PINCH_THRESHOLD = 60 # for index-middle pinch
SCROLL_SENSITIVITY = 0.20 # multiplier for scroll
CLICK_DEBOUNCE = 0.20 # seconds between repeated click actions

# Screen and camera setup
screen_w, screen_h = pyautogui.size()
cam_w, cam_h = 0, 0
cap = cv2.VideoCapture(0)
cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# state variables
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0
pinch_active = False
dragging = False
last_click_time = 0
last_right_click_time = 0
last_scroll_time = 0
scroll_anchor = None # y position anchor for scroll gesture

def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def detect_hand_simple(frame):
    """Simple hand detection using skin color thresholding"""
    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define skin color range
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    # Create mask
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Find the largest contour (assumed to be the hand)
        largest_contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest_contour) > 1000:  # Minimum area threshold
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(largest_contour)

            # Get center point of the hand
            center_x = x + w // 2
            center_y = y + h // 2

            return center_x, center_y, True

    return None, None, False

def detect_fingers(hand_contour):
    """Simple finger detection using contour analysis"""
    # This is a simplified finger detection - in a real implementation
    # you would need more sophisticated algorithms
    hull = cv2.convexHull(hand_contour, returnPoints=False)
    defects = cv2.convexityDefects(hand_contour, hull)

    finger_count = 1  # Start with 1 for the thumb

    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            if d > 10000:  # Minimum depth for finger detection
                finger_count += 1

    return min(finger_count, 5)  # Cap at 5 fingers

print("AI Virtual Mouse starting... Press 'q' to quit.")
print("Note: Using simplified hand detection (no mediapipe)")

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip so it feels like a mirror
    frame = cv2.flip(frame, 1)

    # Get hand position
    hand_x, hand_y, hand_detected = detect_hand_simple(frame)

    if hand_detected:
        # Draw hand detection
        cv2.circle(frame, (hand_x, hand_y), 20, (0, 255, 0), -1)

        # Map camera coords to screen coords
        right_bound = cam_w - FRAME_REDUCTION
        left_bound = FRAME_REDUCTION
        top_bound = FRAME_REDUCTION
        bottom_bound = cam_h - FRAME_REDUCTION

        x_cam = np.clip(hand_x, left_bound, right_bound)
        y_cam = np.clip(hand_y, top_bound, bottom_bound)

        # Interpolate to screen size
        x_screen = np.interp(x_cam, (left_bound, right_bound), (0, screen_w))
        y_screen = np.interp(y_cam, (top_bound, bottom_bound), (0, screen_h))

        # Smooth the movement
        smooth_x = prev_x + (x_screen - prev_x) / SMOOTHING
        smooth_y = prev_y + (y_screen - prev_y) / SMOOTHING
        prev_x, prev_y = smooth_x, smooth_y

        # Move mouse
        pyautogui.moveTo(smooth_x, smooth_y, duration=0)

        # Simple gesture detection (this is simplified compared to the original)
        now = time.time()

        # For now, we'll use a simple timing-based click detection
        # In a more advanced version, you would detect specific finger positions

        # Simulate left click with spacebar-like timing
        if now - last_click_time > CLICK_DEBOUNCE:
            # This is a simplified version - in practice you'd detect actual finger gestures
            # For demonstration, we'll use a simple timing mechanism
            pass

        # RIGHT CLICK simulation (simplified)
        if now - last_right_click_time > CLICK_DEBOUNCE:
            # This would normally detect index-middle pinch
            pass

        # SCROLL simulation (simplified)
        if scroll_anchor is None:
            scroll_anchor = hand_y
            last_scroll_time = now
        else:
            dy = scroll_anchor - hand_y # positive when moving up

            if abs(dy) > 10 and now - last_scroll_time > 0.05:
                scroll_amount = int(dy / 10 * SCROLL_SENSITIVITY)
                pyautogui.scroll(scroll_amount)
                last_scroll_time = now
                scroll_anchor = hand_y  # Update anchor

        # display helpful on-screen info
        cv2.rectangle(frame, (5,5), (400,120), (0,0,0), cv2.FILLED)
        cv2.putText(frame, "AI Virtual Mouse (Simplified)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, "Move hand to control cursor", (10,45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(frame, "Note: Full gesture support requires mediapipe", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.putText(frame, "Position: (" + str(int(smooth_x)) + "," + str(int(smooth_y)) + ")", (10,95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Show
    cv2.imshow("AI Virtual Mouse", frame)
    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("AI Virtual Mouse stopped.")
