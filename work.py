
from ultralytics import YOLO  # YOLOv8 model loader
import cv2                   # OpenCV for image & video processing
from collections import Counter
import os

# ---------------- CHECK MODEL ----------------
if not os.path.exists("yolov8n.pt"):
    print("❌ Please download yolov8n.pt and place it in this folder.")
    print("You can download it from: https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt")
    exit()

model = YOLO("yolov8n.pt")
print("✅ YOLOv8 model loaded successfully!")

# ---------------- HELPER FUNCTION ----------------
def count_objects(results):
    """Count detected objects from YOLO results."""
    labels = [model.names[int(cls)] for cls in results[0].boxes.cls]
    return Counter(labels)

# ---------------- IMAGE DETECTION ----------------
def detect_on_image(image_path):
    """Perform detection on a single image."""
    if not os.path.exists(image_path):
        print("❌ Image file not found!")
        return
    results = model(image_path, show=True, conf=0.5)
    counts = count_objects(results)
    print("\n📸 Detected objects:", dict(counts))
    print("✅ Image detection complete!")

# ---------------- VIDEO DETECTION ----------------
def detect_on_video(video_path):
    """Perform detection on a video file."""
    if not os.path.exists(video_path):
        print("❌ Video file not found!")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video.")
        return

    out = None
    print("🎬 Video detection started... Press 'Q' to quit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.5)
        annotated = results[0].plot()
        counts = count_objects(results)

        # Display object counts on frame
        y0 = 30
        for obj, c in counts.items():
            cv2.putText(annotated, f"{obj}: {c}", (10, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            y0 += 30

        cv2.imshow("YOLOv8 Video Detection (Press Q to quit)", annotated)

        # Save output video once initialized
        if out is None:
            h, w, _ = annotated.shape
            out = cv2.VideoWriter('video_result.mp4',
                                  cv2.VideoWriter_fourcc(*'mp4v'),
                                  20, (w, h))
        out.write(annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print("✅ Video detection complete! Saved as 'video_result.mp4'.")

# ---------------- WEBCAM DETECTION (Mac only) ----------------
def detect_on_webcam():
    """Perform real-time detection on the Mac built-in webcam."""
    print("📷 Attempting to connect to Mac built-in webcam...")

    # Force macOS default webcam (avoid iPhone continuity camera)
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("❌ Built-in webcam not accessible.")
        print("👉 Check System Settings > Privacy > Camera permissions.")
        return

    print("✅ Built-in Mac webcam connected successfully!")
    print("🎥 Press 'Q' anytime to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.5)
        annotated = results[0].plot()
        counts = count_objects(results)

        y0 = 30
        for obj, c in counts.items():
            cv2.putText(annotated, f"{obj}: {c}", (10, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            y0 += 30

        cv2.imshow("YOLOv8 Mac Webcam Detection (Press Q to Quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam detection ended successfully!")

# ---------------- MAIN MENU ----------------
if __name__ == "__main__":
    print("\n========= YOLOv8 Object Detection =========")
    print("Select Mode:")
    print("1️⃣  Detect on Image")
    print("2️⃣  Detect on Video")
    print("3️⃣  Detect using Mac Webcam")
    print("===========================================")

    choice = input("👉 Enter choice (1/2/3): ").strip()

    if choice == "1":
        path = input("🖼️ Enter image path: ").strip()
        detect_on_image(path)
    elif choice == "2":
        path = input("🎞️ Enter video path: ").strip()
        detect_on_video(path)
    elif choice == "3":
        detect_on_webcam()
    else:
        print("⚠️ Invalid choice! Please run again.")
