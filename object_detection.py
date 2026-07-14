import cv2
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_name='yolo11n.pt'):
        self.model = YOLO(model_name)

    def run(self):
        cap = cv2.VideoCapture(0)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, verbose=False)
            annotated_frame = results[0].plot() # type: ignore

            cv2.imshow("Object Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = ObjectDetector()
    detector.run()