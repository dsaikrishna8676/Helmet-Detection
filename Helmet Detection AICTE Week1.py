# inference.py
import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO

def draw_boxes(frame, boxes, class_names):
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        conf = float(box[4])
        cls = int(box[5])
        label = f"{class_names[cls]} {conf:.2f}"
        # Draw rectangle and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

def run_inference(weights, source, imgsz=640, conf=0.25, save_out=False, output_dir="runs"):
    # Load model
    model = YOLO(weights)

    # Use model.names for class labels
    class_names = model.names

    # Predict / infer
    results = model.predict(source=source, imgsz=imgsz, conf=conf, device='0')

    # For each frame / image in results
    os.makedirs(output_dir, exist_ok=True)
    for i, r in enumerate(results):
        # r.boxes -> boxes with xyxy, conf, cls
        if r.boxes is None or len(r.boxes) == 0:
            # If it's an image we can still save the original
            if hasattr(r, 'orig_img') and r.orig_img is not None:
                img = r.orig_img
                if save_out:
                    out_path = os.path.join(output_dir, f"out_{i}.jpg")
                    cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            continue

        img = r.orig_img  # RGB
        boxes = []
        for b in r.boxes:
            xyxy = b.xyxy[0].cpu().numpy()      # x1,y1,x2,y2
            conf_score = float(b.conf[0].cpu().numpy())
            cls_id = int(b.cls[0].cpu().numpy())
            boxes.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf_score, cls_id])

        # convert to BGR for OpenCV
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        draw_boxes(img_bgr, boxes, class_names)

        if save_out:
            # Save each result frame/image
            out_path = os.path.join(output_dir, f"out_{i}.jpg")
            cv2.imwrite(out_path, img_bgr)
        else:
            # Show window (for images single window; for video each frame will show)
            cv2.imshow("Helmet Detection", img_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()
    print("Done.")

if _name_ == "_main_":
    parser = argparse.ArgumentParser(description="Helmet detection using YOLOv8 (ultralytics)")
    parser.add_argument("--weights", type=str, default="weights/helmet.pt", help="Path to model weights (.pt)")
    parser.add_argument("--source", type=str, default="0", help="Source: 0 for webcam, path to image or video")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save output images to runs/")
    args = parser.parse_args()

    # If the user passed "0" as source, use webcam integer 0
    source = args.source
    if source == "0":
        source = 0

    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Weights not found: {args.weights}\nPlace your .pt file at this path or pass --weights path")

    run_inference(args.weights, source, imgsz=args.imgsz, conf=args.conf, save_out=args.save)