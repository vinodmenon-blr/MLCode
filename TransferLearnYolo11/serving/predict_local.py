from ultralytics import YOLO
import cv2
from violation_analyser import (
    Detection,
    FrameDetections,
    SceneConfig,
    TrafficViolationAnalyzer,
)

OFFSET_CUST_CLS_ID = 80
OFFSET_CUST_TRACKID = 1000

def load_model():
    print("Loading model...")
    yolomodel = YOLO("C:\\Users\\vinod\\Documents\\ML&AI\\MLCode\\TransferLearnYolo11\\yolo11s.pt")
    yolocustmodel = YOLO("C:\\Users\\vinod\\Documents\\ML&AI\\MLCode\\TransferLearnYolo11\\best.pt")
    return yolomodel, yolocustmodel

def predict_objects(yolomodel, yolocustmodel):
    video_uri = "C:\\Users\\vinod\\Documents\\ML&AI\\MLCode\\TransferLearnYolo11\\tr.mp4"
    raw_uri = "C:\\Users\\vinod\\Documents\\ML&AI\\MLCode\\TransferLearnYolo11\\raw.mp4"
    cap = cv2.VideoCapture(video_uri)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_uri, fourcc, fps /1, (width, height))

    frame_idx = 0
    processed_frames = 0
    all_confidences = []
    class_counts = {}
    frame_detections = []

    while True:

        ret, frame = cap.read()
        if not ret:
            break
        print(f"***************************** Frame {frame_idx} START ******************************")
        if frame_idx % 1 == 0:
            #DO not want base model to detect traffic lights
            resultsyolo = yolomodel.track(
                frame, classes=[0, 1, 2, 3, 5, 7], conf=0.15, persist=True, tracker="./custom_bytetrack.yaml", verbose=False
            )[0]

            resultsyolocust = yolocustmodel.track(
                frame, conf=0.15, persist=True, tracker="./custom_bytetrack.yaml", verbose=False
            )[0]

            detections = []
            #Track objects from yolo base model
            if resultsyolo.boxes is not None:
                boxes_xyxy = resultsyolo.boxes.xyxy.cpu().tolist()
                print(f"Found {len(boxes_xyxy)} boxes")
                confs = resultsyolo.boxes.conf.cpu().tolist()
                cls_ids = resultsyolo.boxes.cls.int().cpu().tolist()
                print(f"Found {len(cls_ids)} classes")
                track_ids = (
                    resultsyolo.boxes.id.int().cpu().tolist()
                    if resultsyolo.boxes.id is not None
                    else [None] * len(cls_ids)
                )
                print(f"Found using base model {len(track_ids)} tracks")

                for box, conf, cls_id, tid in zip(boxes_xyxy, confs, cls_ids, track_ids):
                    label = yolomodel.names[cls_id]
                    all_confidences.append(conf)
                    class_counts[label] = class_counts.get(label, 0) + 1
                    #Traffic lights we use the cust model to detect since it can differentiate red, green lights

                    detections.append({
                        "track_id": tid,
                        "class_id": cls_id,
                        "label": label,
                        "confidence": round(conf, 4),
                        "bbox_xyxy": [round(coord, 2) for coord in box],
                    })

                    print(f"detected using base model {len(detections)} tracks")
                    print(f"track id: {tid} classid: {cls_id} label: {label}")

                #detect objects based on transfer learned model
                if resultsyolocust.boxes is not None:
                    boxes_xyxy = resultsyolocust.boxes.xyxy.cpu().tolist()
                    print(f"Found {len(boxes_xyxy)} boxes")
                    confs = resultsyolocust.boxes.conf.cpu().tolist()
                    cls_ids = resultsyolocust.boxes.cls.int().cpu().tolist()
                    print(f"Found {len(cls_ids)} classes")
                    track_ids = (
                        resultsyolocust.boxes.id.int().cpu().tolist()
                        if resultsyolocust.boxes.id is not None
                        else [None] * len(cls_ids)
                    )
                    print(f"Found using cust model {len(track_ids)} tracks")

                    for box, conf, cls_id, tid in zip(boxes_xyxy, confs, cls_ids, track_ids):
                        if tid is not None :
                            label = yolocustmodel.names[cls_id]
                            all_confidences.append(conf)
                            class_counts[label] = class_counts.get(label, 0) + 1
                            detections.append({
                                "track_id": tid + OFFSET_CUST_TRACKID,
                                "class_id": cls_id + OFFSET_CUST_CLS_ID,
                                "label": label,
                                "confidence": round(conf, 4),
                                "bbox_xyxy": [round(coord, 2) for coord in box],
                            })
                            print(f"detected using base + cust model {len(detections)} tracks")
                            print(f"track id: {tid + OFFSET_CUST_TRACKID} classid: {cls_id + OFFSET_CUST_CLS_ID} label: {label}")



            frame_detections.append({
                "frame_index": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 3),
                "objects": detections,
            })



            print(f"Processed {processed_frames} frames")
            print(f"Num Detections: {len(detections)}")



            if writer is not None:
                annotated_frame = resultsyolo.plot()
                writer.write(annotated_frame)
                annotated_frame_cust = resultsyolocust.plot()
                writer.write(annotated_frame_cust)
                print(f"Writing annotated frame {frame_idx}")

            processed_frames += 1

        print(f"***************************** Frame {frame_idx} END ******************************")
        frame_idx += 1


    cap.release()
    writer.release()
    return frame_detections

if __name__ == "__main__":
    ymodel,ycustmodel = load_model()
    detections = predict_objects(ymodel, ycustmodel)
    analyzer = TrafficViolationAnalyzer(SceneConfig())
    violation_report = analyzer.analyze(detections)
    print("***************************** Violation Report *******************************")
    for v in violation_report.suggested_violations:
        print("Violation type: ", v.violation_type)
        print("Violation frame: ", v.evidence_frame)
        print("Violation reason: ", v.reason)
        print("Violation vehicle type: ", v.vehicle_type)