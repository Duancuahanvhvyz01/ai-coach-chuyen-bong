import streamlit as st
import statistics
import cv2
import numpy as np
import mediapipe as mp
import json
import tempfile
import os
import subprocess
import urllib.request
import hashlib
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont
st.set_page_config(
    page_title="AI Coach",
    page_icon="🏐",
    layout="wide"
)


st.title("🏐 AI Coach - Hỗ trợ học sinh lớp 10 rèn luyện kỹ thuật chuyền bóng tại trường THPT Đoàn Văn Tố")

MODEL = Path(__file__).parent / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)


def get_model():
    if not MODEL.exists() or MODEL.stat().st_size < 1_000_000:
        urllib.request.urlretrieve(MODEL_URL, str(MODEL))
# ==============================
# NHẬN DIỆN HƯỚNG CƠ THỂ
# ==============================

def detect_body_direction(points, width, height):
    left_shoulder = points[11]
    right_shoulder = points[12]
    left_hip = points[23]
    right_hip = points[24]

    if min(
        left_shoulder.visibility,
        right_shoulder.visibility,
        left_hip.visibility,
        right_hip.visibility
    ) < 0.5:
        return "Không xác định"

    shoulder_width = abs(
        left_shoulder.x - right_shoulder.x
    ) * width

    shoulder_y = (
        left_shoulder.y + right_shoulder.y
    ) / 2

    hip_y = (
        left_hip.y + right_hip.y
    ) / 2

    torso_length = abs(
        hip_y - shoulder_y
    ) * height

    if torso_length < 1:
        return "Không xác định"

    ratio = shoulder_width / torso_length
    if ratio >= 0.65:
        return "Gần chính diện"
    elif ratio >= 0.35:
        return "Góc chéo"
    elif ratio >= 0.20:
        return "Gần nghiêng ngang"
    else:
        return "Nghiêng ngang"
# ==============================
# PHÂN TÍCH TƯ THẾ CHUẨN BỊ
# TIÊU CHÍ 1 CỦA GIÁO VIÊN
# ==============================

def analyze_ready_posture(points, width, height):

    left_shoulder = points[11]
    right_shoulder = points[12]

    left_hip = points[23]
    right_hip = points[24]

    left_knee = points[25]
    right_knee = points[26]

    left_ankle = points[27]
    right_ankle = points[28]

    required_points = [
        left_shoulder, right_shoulder,
        left_hip, right_hip,
        left_knee, right_knee,
        left_ankle, right_ankle
    ]

    if min(p.visibility for p in required_points) < 0.5:
        return {
            "trang_thai": "Chưa đủ dữ liệu"
        }
    def pixel(point):
        return np.array([
            point.x * width,
            point.y * height
        ])

    def calculate_angle(a, b, c):
        a = pixel(a)
        b = pixel(b)
        c = pixel(c)

        ba = a - b
        bc = c - b

        denominator = (
            np.linalg.norm(ba) *
            np.linalg.norm(bc)
        )

        if denominator == 0:
            return None

        cosine = np.dot(ba, bc) / denominator
        cosine = np.clip(cosine, -1.0, 1.0)

        return round(
            float(np.degrees(np.arccos(cosine))), 1
        )

    # Độ rộng hai chân so với hai vai
    shoulder_width = abs(
        left_shoulder.x - right_shoulder.x
    ) * width

    ankle_width = abs(
        left_ankle.x - right_ankle.x
    ) * width

    # Đo tỉ lệ độ rộng chân so với vai
    stance_ratio = (
        round(ankle_width / shoulder_width, 2)
        if shoulder_width > 1 else None
    )

    # Xác định hướng cơ thể để kiểm tra độ tin cậy phép đo
    body_direction = detect_body_direction(
        points, width, height
    )

    stance_measurement_quality = (
        "Phù hợp"
        if body_direction == "Gần chính diện"
        else "Có ảnh hưởng góc quay"
        if body_direction in [
            "Góc chéo",
            "Gần nghiêng ngang",
            "Nghiêng ngang"
        ]
        else "Không xác định"
    )
    # Góc hai đầu gối
    left_knee_angle = calculate_angle(
        left_hip, left_knee, left_ankle
    )

    right_knee_angle = calculate_angle(
        right_hip, right_knee, right_ankle
    )

    knee_difference = None

    if (
        left_knee_angle is not None
        and right_knee_angle is not None
    ):
        knee_difference = round(
            abs(left_knee_angle - right_knee_angle), 1
        )

    # Tâm vai và tâm hông
    shoulder_center = (
        pixel(left_shoulder) + pixel(right_shoulder)
    ) / 2

    hip_center = (
        pixel(left_hip) + pixel(right_hip)
    ) / 2

    dx = abs(hip_center[0] - shoulder_center[0])
    dy = abs(hip_center[1] - shoulder_center[1])

    torso_lean = round(
        float(np.degrees(np.arctan2(dx, dy))), 1
    )

    # Vị trí hông tương đối
    shoulder_y = (
        left_shoulder.y + right_shoulder.y
    ) / 2

    hip_y = (
        left_hip.y + right_hip.y
    ) / 2

    ankle_y = (
        left_ankle.y + right_ankle.y
    ) / 2

    body_height = ankle_y - shoulder_y

    hip_position_ratio = (
        round(
            (hip_y - shoulder_y) / body_height, 3
        )
        if body_height > 0.01 else None
    )

    # Đánh giá các dấu hiệu có thể đo được
    average_knee = None

    if (
        left_knee_angle is not None
        and right_knee_angle is not None
    ):
        average_knee = round(
            (left_knee_angle + right_knee_angle) / 2,
            1
        )

    stance_assessment = (
        "Đã đo được tỉ lệ độ rộng chân so với vai"
        if stance_ratio is not None
        else "Chưa đủ dữ liệu để đo độ rộng chân"
    )
    # Ghi nhận khả năng đo góc gối, không tự kết luận kỹ thuật
    knee_assessment = (
        "Đã đo được góc gối trung bình"
        if average_knee is not None
        else "Chưa đủ dữ liệu để đo góc gối"
    )
    return {
        "trang_thai": "Đủ dữ liệu đo",

        "do_rong_chan_so_voi_vai": stance_ratio,
        "goc_quay": body_direction,
        "chat_luong_do_do_rong_chan": stance_measurement_quality,
        "goc_goi_trai": left_knee_angle,
        "goc_goi_phai": right_knee_angle,
        "goc_goi_trung_binh": average_knee,
        "chenh_lech_goc_goi": knee_difference,

        "do_nghieng_than_trong_hinh": torso_lean,
        "vi_tri_hong_tuong_doi": hip_position_ratio,

        "danh_gia_do_rong_chan": stance_assessment,
        "danh_gia_khuỵu_goi": knee_assessment,

        "nhan_xet": (
            "Đã đo được các thông số tư thế chuẩn bị, "
            "bao gồm góc gối và vị trí hông trên hình chiếu 2D. "
            "Các số đo chỉ hỗ trợ quan sát chuyển động, "
            "không thay thế việc đánh giá trực tiếp theo tiêu chí giáo viên."
        )
    }


def analyze_arm_posture(points, width, height):
    left_shoulder = points[11]
    right_shoulder = points[12]
    left_elbow = points[13]
    right_elbow = points[14]
    left_wrist = points[15]
    right_wrist = points[16]
    nose = points[0]

    visibility_data = {
        "vai_trai": round(left_shoulder.visibility, 2),
        "vai_phai": round(right_shoulder.visibility, 2),
        "khuyu_tay_trai": round(left_elbow.visibility, 2),
        "khuyu_tay_phai": round(right_elbow.visibility, 2),
        "co_tay_trai": round(left_wrist.visibility, 2),
        "co_tay_phai": round(right_wrist.visibility, 2),
        "mui": round(nose.visibility, 2)
    }

    def distance(a, b):
        return round(
            float(np.sqrt(
                ((a.x - b.x) * width) ** 2
                + ((a.y - b.y) * height) ** 2
            )),
            1
        )

    def calculate_angle(a, b, c):
        a = np.array([a.x * width, a.y * height])
        b = np.array([b.x * width, b.y * height])
        c = np.array([c.x * width, c.y * height])

        ba = a - b
        bc = c - b

        denominator = (
            np.linalg.norm(ba) *
            np.linalg.norm(bc)
        )

        if denominator == 0:
            return None

        cosine = np.dot(ba, bc) / denominator
        cosine = np.clip(cosine, -1.0, 1.0)

        return round(
            float(np.degrees(np.arccos(cosine))),
            1
        )

    # Kiểm tra riêng từng tay
    left_valid = all(
        p.visibility >= 0.3
        for p in [
            left_shoulder,
            left_elbow,
            left_wrist
        ]
    )

    right_valid = all(
        p.visibility >= 0.3
        for p in [
            right_shoulder,
            right_elbow,
            right_wrist
        ]
    )

    left_data = {
        "trang_thai": (
            "Đủ dữ liệu đo"
            if left_valid
            else "Chưa đủ dữ liệu"
        )
    }

    right_data = {
        "trang_thai": (
            "Đủ dữ liệu đo"
            if right_valid
            else "Chưa đủ dữ liệu"
        )
    }

    # Phân tích tay trái
    if left_valid:
        left_data.update({
            "co_tay_cao_hon_vai": (
                left_wrist.y < left_shoulder.y
            ),
            "khoang_cach_vai_co_tay": distance(
                left_shoulder,
                left_wrist
            ),
            "co_tay_y": round(left_wrist.y, 3),
            "goc_khuyu_tay": calculate_angle(
                left_shoulder,
                left_elbow,
                left_wrist
            )
        })

    # Phân tích tay phải
    if right_valid:
        right_data.update({
            "co_tay_cao_hon_vai": (
                right_wrist.y < right_shoulder.y
            ),
            "khoang_cach_vai_co_tay": distance(
                right_shoulder,
                right_wrist
            ),
            "co_tay_y": round(right_wrist.y, 3),
            "goc_khuyu_tay": calculate_angle(
                right_shoulder,
                right_elbow,
                right_wrist
            )
        })

    result = {
        "trang_thai": (
            "Đủ dữ liệu đo"
            if left_valid and right_valid
            else "Đủ dữ liệu một phần"
            if left_valid or right_valid
            else "Chưa đủ dữ liệu"
        ),
        "visibility": visibility_data,
        "tay_trai": left_data,
        "tay_phai": right_data
    }

    # Chỉ tính số đo hai tay khi cả hai bên đủ dữ liệu
    if left_valid and right_valid:
        shoulder_width = distance(
            left_shoulder,
            right_shoulder
        )

        wrist_distance = distance(
            left_wrist,
            right_wrist
        )

        result.update({
            "khoang_cach_hai_co_tay": wrist_distance,
            "ti_le_khoang_cach_co_tay_va_vai": (
                round(
                    wrist_distance / shoulder_width,
                    2
                )
                if shoulder_width > 0
                else None
            )
        })

    # So sánh vị trí hai cổ tay với mũi
    if (
        nose.visibility >= 0.3
        and left_valid
        and right_valid
    ):
        result.update({
            "vi_tri_co_tay": {
                "co_tay_trai_y": round(left_wrist.y, 3),
                "co_tay_phai_y": round(right_wrist.y, 3),
                "mui_y": round(nose.y, 3)
            },
            "hai_co_tay_cao_hon_mui": (
                left_wrist.y < nose.y
                and right_wrist.y < nose.y
            )
        })

    return result
def analyze(path, mode):
    get_model()

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Không mở được video. Hãy thử video MP4 khác.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    font = ImageFont.truetype(
        str(Path(__file__).parent / "DejaVuSans.ttf"),
        22
    )
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    output = tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    ).name

    writer = cv2.VideoWriter(
        output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / 2,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Không tạo được video đầu ra.")

    total = 0
    detected = 0
    preview = None
    # Bộ nhớ theo dõi người chơi
    tracks = {}
    next_id = 1
    seen_ids = set()
    pose_data = []
    frame_count = 0
    max_missing = 240
    try:
        with vision.PoseLandmarker.create_from_options(
            options
        ) as landmarker:
            frame_no = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_no % 2 == 0:
                    total += 1

                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp = int(frame_no * 1000 / fps)
                    result = landmarker.detect_for_video(
                        image, timestamp
                    )

                    frame_count += 1

                    # Cập nhật thời gian vắng mặt của các ID
                    for track in tracks.values():
                        track["missing"] += 1

                    # Xóa ID đã biến mất quá lâu
                    tracks = {
                        track_id: track
                        for track_id, track in tracks.items()
                        if track["missing"] <= max_missing
                    }

                    people = []
                    duplicate_count = 0

                    if result.pose_landmarks:
                        detected += len(result.pose_landmarks)
                        for pose_idx, points in enumerate(result.pose_landmarks):
                            # Ưu tiên lấy vị trí hai hông
                            center_points = [
                                points[i] for i in (23, 24)
                                if points[i].visibility > 0.5
                            ]

                            # Nếu không thấy hông, lấy hai vai
                            if not center_points:
                                center_points = [
                                    points[i] for i in (11, 12)
                                    if points[i].visibility > 0.5
                                ]

                            # Nếu vẫn không có, lấy các điểm nhìn thấy
                            if not center_points:
                                center_points = [
                                    p for p in points
                                    if p.visibility > 0.5
                                ]

                            if center_points:
                                center_x = sum(
                                    p.x for p in center_points
                                ) / len(center_points)

                                center_y = sum(
                                    p.y for p in center_points
                                ) / len(center_points)

                                center = (center_x, center_y)
                            else:
                                center = None

                            if center is not None:
                                visible = [
                                    p for p in points
                                    if p.visibility > 0.5
                                ]

                                xs = [p.x for p in visible]
                                ys = [p.y for p in visible]

                                bbox = (
                                    min(xs), min(ys),
                                    max(xs), max(ys)
                                )

                                duplicate = False
                                for old_person in people:
                                    old = old_person["bbox"]

                                    x1 = max(bbox[0], old[0])
                                    y1 = max(bbox[1], old[1])
                                    x2 = min(bbox[2], old[2])
                                    y2 = min(bbox[3], old[3])

                                    intersection = (
                                        max(0, x2 - x1)
                                        * max(0, y2 - y1)
                                    )

                                    area1 = (
                                        (bbox[2] - bbox[0])
                                        * (bbox[3] - bbox[1])
                                    )

                                    area2 = (
                                        (old[2] - old[0])
                                        * (old[3] - old[1])
                                    )

                                    union = area1 + area2 - intersection

                                    min_area = min(area1, area2)

                                    if min_area > 0 and intersection / min_area > 0.7:
                                        duplicate = True
                                        break
                                if duplicate:
                                    duplicate_count += 1
                                else:
                                    people.append({
                                        "points": points,
                                        "world_points": result.pose_world_landmarks[pose_idx],
                                        "center": center,
                                        "bbox": bbox
                                    })
                    # Theo dõi tối đa 5 người bằng vị trí và kích thước cơ thể
                    pairs = []

                    # Tính khung bao cơ thể của từng người
                    for person_idx, person in enumerate(people):
                        visible = [
                            p for p in person["points"]
                            if p.visibility > 0.5
                        ]

                        if visible:
                            xs = [p.x for p in visible]
                            ys = [p.y for p in visible]

                            person["bbox"] = (
                                min(xs), min(ys),
                                max(xs), max(ys)
                            )
                        else:
                            person["bbox"] = None

                    # So sánh người mới với ID đã có
                    for person_idx, person in enumerate(people):
                        if person["center"] is None:
                            continue

                        for track_id, track in tracks.items():
                            dx = (
                                person["center"][0]
                                - track["center"][0]
                            )
                            dy = (
                                person["center"][1]
                                - track["center"][1]
                            )

                            distance = (dx ** 2 + dy ** 2) ** 0.5

                            size_difference = 0

                            if (
                                person["bbox"] is not None
                                and track.get("bbox") is not None
                            ):
                                old = track["bbox"]
                                new = person["bbox"]

                                old_w = old[2] - old[0]
                                old_h = old[3] - old[1]
                                new_w = new[2] - new[0]
                                new_h = new[3] - new[1]

                                size_difference = (
                                    abs(old_w - new_w) / max(old_w, new_w, 1)
                                    + abs(old_h - new_h) / max(old_h, new_h, 1)
                                )

                            score = distance + 0.10 * size_difference

                            if score < 0.40 or (
                                track["missing"] > 0 and score < 0.60
                            ):
                                pairs.append(
                                    (score, person_idx, track_id)
                                )
                    # Ghép những cặp phù hợp nhất
                    pairs.sort()

                    assigned = {}
                    used_tracks = set()

                    for score, person_idx, track_id in pairs:
                        if (
                            person_idx not in assigned
                            and track_id not in used_tracks
                        ):
                            assigned[person_idx] = track_id
                            used_tracks.add(track_id)

                            # Lưu vị trí trước đó của người chơi
                            old_center = tracks[track_id]["center"]
                            old_missing = tracks[track_id]["missing"]

                            new_center = people[person_idx]["center"]

                            # Chỉ tính dịch chuyển khi người chơi
                            # xuất hiện liên tục ở hai lần phân tích
                            center_movement = None
                            center_movement_pixels = None
                            center_movement_shoulder_ratio = None
                            movement_measurement_reason = "Chưa có dữ liệu dịch chuyển"
                            movement_direction = "Chưa xác định"
                            if old_missing <= 1 and old_center is not None:
                                dx = new_center[0] - old_center[0]
                                dy = new_center[1] - old_center[1]

                                # Độ dịch chuyển theo tọa độ chuẩn hóa
                                center_movement = round(
                                    (dx ** 2 + dy ** 2) ** 0.5,
                                    4
                                )

                                # Quy đổi sang pixel
                                dx_pixels = dx * width
                                dy_pixels = dy * height

                                center_movement_pixels = round(
                                    (
                                        dx_pixels ** 2
                                        + dy_pixels ** 2
                                    ) ** 0.5,
                                    2
                                )
                                # Tính tỷ lệ dịch chuyển so với chiều rộng hai vai
                                left_shoulder = person["points"][11]
                                right_shoulder = person["points"][12]

                                if (
                                    left_shoulder.visibility < 0.3
                                    or right_shoulder.visibility < 0.3
                                ):
                                    movement_measurement_reason = (
                                        "Độ tin cậy hai vai không đủ"
                                    )

                                else:
                                    dx_shoulder = (
                                        left_shoulder.x - right_shoulder.x
                                    ) * width

                                    dy_shoulder = (
                                        left_shoulder.y - right_shoulder.y
                                    ) * height

                                    shoulder_width_pixels = (
                                        dx_shoulder ** 2 + dy_shoulder ** 2
                                    ) ** 0.5

                                    min_shoulder_width = width * 0.02

                                    if shoulder_width_pixels < min_shoulder_width:
                                        movement_measurement_reason = (
                                            "Chiều rộng vai quá nhỏ"
                                        )

                                    elif center_movement_pixels is not None:
                                        center_movement_shoulder_ratio = round(
                                            center_movement_pixels
                                            / shoulder_width_pixels,
                                            4
                                        )

                                        movement_measurement_reason = "Hợp lệ"

                                        horizontal_ratio = abs(dx_pixels) / shoulder_width_pixels
                                        vertical_ratio = abs(dy_pixels) / shoulder_width_pixels

                                        if max(horizontal_ratio, vertical_ratio) < 0.03:
                                            movement_direction = "Ít di chuyển"

                                        elif horizontal_ratio > vertical_ratio * 1.3:
                                            movement_direction = (
                                                "Sang phải trên hình"
                                                if dx_pixels > 0
                                                else "Sang trái trên hình"
                                            )

                                        elif vertical_ratio > horizontal_ratio * 1.3:
                                            movement_direction = (
                                                "Xuống dưới hình"
                                                if dy_pixels > 0
                                                else "Lên trên hình"
                                            )

                                        else:
                                            movement_direction = "Di chuyển chéo"
                            tracks[track_id]["previous_center"] = old_center
                            tracks[track_id]["center_movement"] = center_movement
                            tracks[track_id]["center_movement_pixels"] = (
                                center_movement_pixels
                            )
                            tracks[track_id]["center_movement_shoulder_ratio"] = (
                                center_movement_shoulder_ratio
                            ) 
                            tracks[track_id]["movement_measurement_reason"] = (
                                movement_measurement_reason
                            )
                            tracks[track_id]["movement_direction"] = movement_direction
                            tracks[track_id]["center"] = new_center
                            tracks[track_id]["bbox"] = (
                                people[person_idx]["bbox"]
                            )
                            tracks[track_id]["missing"] = 0
                    # Cấp ID cho người chưa được ghép
                    for person_idx, person in enumerate(people):
                        if (
                            person["center"] is not None
                            and person_idx not in assigned
                        ):
                            track_id = next_id
                            next_id += 1

                            assigned[person_idx] = track_id

                            tracks[track_id] = {
                                "center": person["center"],
                                "previous_center": None,
                                "center_movement": None,
                                "center_movement_pixels": None,
                                "center_movement_shoulder_ratio": None,
                                "movement_measurement_reason": (
                                    "Chưa có dữ liệu dịch chuyển"
                                ),
                                "bbox": person["bbox"],
                                "missing": 0,
                                "previous_arm": {
                                    "left_y": None,
                                    "right_y": None,
                                    "left_time": None,
                                    "right_time": None
                                },
                                "arm_history": [],
                                "hip_history": []
                            }
                    # Lưu lại các ID đã xuất hiện
                    seen_ids.update(assigned.values())
                    # Thu thập dữ liệu khung xương theo từng ID
                    for person_idx, person in enumerate(people):
                        if person_idx not in assigned:
                            continue

                        track_id = assigned[person_idx]

                        landmarks = []

                        for point in person["points"]:
                            landmarks.append({
                                "x": float(point.x),
                                "y": float(point.y),
                                "z": float(point.z),
                                "visibility": float(point.visibility)
                            })
                        world_landmarks = []

                        for point in person["world_points"]:
                            world_landmarks.append({
                                "x": float(point.x),
                                "y": float(point.y),
                                "z": float(point.z),
                                "visibility": float(point.visibility)
                            })
                        # Phân tích tư thế chuẩn bị theo từng ID
                        ready_posture = analyze_ready_posture(
                            person["points"], width, height
                        )
                        track = tracks[track_id]
                        
                        # Lưu vị trí hông theo thời gian
                        hip_position = ready_posture.get(
                            "vi_tri_hong_tuong_doi"
                        )

                        if "hip_history" not in track:
                            track["hip_history"] = []

                        if hip_position is not None:
                            track["hip_history"].append({
                                "timestamp": round(frame_no / fps, 3),
                                "hip_position": hip_position
                            })                        

                        # Phân tích tư thế cánh tay
                        arm_posture = analyze_arm_posture(
                            person["points"], width, height
                        )
                        # Theo dõi chuyển động hai cổ tay
                        

                        # Khởi tạo lịch sử nếu chưa có
                        if "arm_history" not in track:
                            track["arm_history"] = []

                        arm_movement = {
                            "trang_thai": "Chưa đủ dữ liệu"
                        }

                        left_arm = arm_posture.get("tay_trai", {})
                        right_arm = arm_posture.get("tay_phai", {})

                        left_y = (
                            left_arm.get("co_tay_y")
                            if left_arm.get("trang_thai") == "Đủ dữ liệu đo"
                            else None
                        )

                        right_y = (
                            right_arm.get("co_tay_y")
                            if right_arm.get("trang_thai") == "Đủ dữ liệu đo"
                            else None
                        )

                        current_arm = {
                            "left_y": left_y,
                            "right_y": right_y,
                            "timestamp": round(frame_no / fps, 3)
                        }

                        # Lưu lịch sử nếu ít nhất một tay có dữ liệu
                        if left_y is not None or right_y is not None:
                            track["arm_history"].append(current_arm)

                        previous = track.get("previous_arm") or {
                            "left_y": None,
                            "right_y": None,
                            "left_time": None,
                            "right_time": None
                        }

                        current_time = current_arm["timestamp"]
                        max_gap = 0.5

                        movement_data = {}

                        # Phân tích chuyển động cổ tay trái
                        if left_y is not None:
                            previous_time = previous.get("left_time")

                            if (
                                previous.get("left_y") is not None
                                and previous_time is not None
                                and current_time - previous_time <= max_gap
                            ):
                                movement_data["thay_doi_co_tay_trai"] = round(
                                    previous["left_y"] - left_y, 4
                                )

                        # Phân tích chuyển động cổ tay phải
                        if right_y is not None:
                            previous_time = previous.get("right_time")

                            if (
                                previous.get("right_y") is not None
                                and previous_time is not None
                                and current_time - previous_time <= max_gap
                            ):
                                movement_data["thay_doi_co_tay_phai"] = round(
                                    previous["right_y"] - right_y, 4
                                )

                        if movement_data:
                            arm_movement = {
                                "trang_thai": "Đã phân tích",
                                **movement_data,
                                "thoi_gian": current_time
                            }

                        # Cập nhật dữ liệu riêng cho từng cổ tay
                        track["previous_arm"] = {
                            "left_y": (
                                left_y if left_y is not None
                                else previous.get("left_y")
                            ),
                            "right_y": (
                                right_y if right_y is not None
                                else previous.get("right_y")
                            ),
                            "left_time": (
                                current_time if left_y is not None
                                else previous.get("left_time")
                            ),
                            "right_time": (
                                current_time if right_y is not None
                                else previous.get("right_time")
                            )
                        }
                        if mode == "Chuyền bóng thấp tay":
                            arm_posture["ky_thuat"] = "Chuyền bóng thấp tay"
                            arm_posture["nhan_xet"] = (
                                "Đã ghi nhận khoảng cách hai cổ tay. "
                                "Cần quan sát thêm cách ghép hai bàn tay."
                            )

                        elif mode == "Chuyền bóng cao tay":
                            arm_posture["ky_thuat"] = "Chuyền bóng cao tay"
                            arm_posture["nhan_xet"] = (
                                "Đã ghi nhận vị trí hai cổ tay so với đầu. "
                                "Cần quan sát thêm hình dạng bàn tay."
                            )

                        else:
                            arm_posture["ky_thuat"] = "Cả hai kỹ thuật"
                            arm_posture["nhan_xet"] = (
                                "Đã ghi nhận dữ liệu cánh tay để phân tích "
                                "cả hai kỹ thuật."
                            )

                        # Phân tích sự thay đổi tư thế theo thời gian
                        track = tracks[track_id]

                        movement_change = {
                            "trang_thai": "Chưa đủ dữ liệu"
                        }

                        if (
                            ready_posture["trang_thai"] == "Đủ dữ liệu đo"
                            and ready_posture["goc_goi_trai"] is not None
                            and ready_posture["goc_goi_phai"] is not None
                        ):
                            current_left_knee = ready_posture["goc_goi_trai"]
                            current_right_knee = ready_posture["goc_goi_phai"]
                            current_torso = ready_posture["do_nghieng_than_trong_hinh"]
                            current_stance = ready_posture["do_rong_chan_so_voi_vai"]
                            current_hip = ready_posture.get(
                                "vi_tri_hong_tuong_doi"
                            )
                            current_knee = round(
                                (current_left_knee + current_right_knee) / 2, 1
                            )

                            if "previous_posture" in track:
                                previous = track["previous_posture"]

                                movement_change = {
                                    "trang_thai": "Đã phân tích",
                                    "thay_doi_goc_goi": round(
                                        current_knee - previous["goc_goi"], 1
                                    ),
                                    "thay_doi_do_nghieng_than": round(
                                        current_torso - previous["do_nghieng_than"], 1
                                    ),
                                    "thay_doi_do_rong_chan": (
                                        round(
                                            current_stance - previous["do_rong_chan"], 2
                                        )
                                        if current_stance is not None
                                        and previous["do_rong_chan"] is not None
                                        else None
                                    ),
                                    "thay_doi_vi_tri_hong": (
                                        round(
                                            current_hip - previous["vi_tri_hong"], 3
                                        )
                                        if current_hip is not None
                                        and previous["vi_tri_hong"] is not None
                                        else None
                                    )
                                }

                            track["previous_posture"] = {
                                "goc_goi": current_knee,
                                "do_nghieng_than": current_torso,
                                "do_rong_chan": current_stance,
                                "vi_tri_hong": current_hip
                            }
                     
                        pose_data.append({
                            "frame": int(frame_no),
                            "timestamp": round(frame_no / fps, 3),
                            "id": int(track_id),
                            "direction": detect_body_direction(
                                person["points"], width, height
                            ),
                            "ready_posture": ready_posture,
                            "movement_change": movement_change,
                            "center_movement": tracks[track_id].get(
                                "center_movement"
                            ),
                            "center_movement_pixels": tracks[track_id].get(
                                "center_movement_pixels"
                            ),
                            "center_movement_shoulder_ratio": tracks[track_id].get(
                                "center_movement_shoulder_ratio"
                            ),
                            "movement_measurement_reason": tracks[track_id].get(
                                "movement_measurement_reason",
                                "Chưa có dữ liệu dịch chuyển"
                            ),
                            "movement_direction": tracks[track_id].get(
                                "movement_direction",
                                "Chưa xác định"
                            ),
                            "arm_movement": arm_movement,
                            "arm_posture": arm_posture,
                            "landmarks": landmarks,
                            "world_landmarks": world_landmarks
                        })
                    # Vẽ các điểm cơ thể và ID
                    labels = []

                    for person_idx, person in enumerate(people):
                        points = person["points"]

                        if person_idx not in assigned:
                            continue

                        track_id = assigned[person_idx]
                        track = tracks[track_id]

                        # Khởi tạo dữ liệu làm mượt riêng cho từng ID
                        if "smooth_landmarks" not in track:
                            track["smooth_landmarks"] = [
                                (p.x, p.y) for p in points
                            ]

                        if "missing_landmarks" not in track:
                            track["missing_landmarks"] = [0] * len(points)
                        smooth_landmarks = []

                        # Hệ số làm mượt
                        smooth = 0.35

                        for i, p in enumerate(points):
                            old_x, old_y = track["smooth_landmarks"][i]

                            if p.visibility > 0.5:
                                new_x = old_x * (1 - smooth) + p.x * smooth
                                new_y = old_y * (1 - smooth) + p.y * smooth

                                track["missing_landmarks"][i] = 0

                            else:
                                track["missing_landmarks"][i] += 1

                                new_x, new_y = old_x, old_y

                                if track["missing_landmarks"][i] > 5:
                                    new_x, new_y = p.x, p.y

                            smooth_landmarks.append((new_x, new_y))
                        track["smooth_landmarks"] = smooth_landmarks

                        # Các cặp điểm cần nối thành khung xương
                        connections = [
                            (11, 12),
                            (11, 13), (13, 15),
                            (12, 14), (14, 16),
                            (11, 23), (12, 24),
                            (23, 24),
                            (23, 25), (25, 27),
                            (24, 26), (26, 28),
                            (27, 29), (29, 31),
                            (28, 30), (30, 32),
                            (15, 17), (15, 19),
                            (16, 18), (16, 20)
                        ]

                        # Vẽ đường nối các khớp
                        for start, end in connections:
                            if (
                                (
                                    points[start].visibility > 0.5
                                    or track["missing_landmarks"][start] <= 5
                                )
                                and
                                (
                                    points[end].visibility > 0.5
                                    or track["missing_landmarks"][end] <= 5
                                )
                            ):
                                x1 = int(smooth_landmarks[start][0] * width)
                                y1 = int(smooth_landmarks[start][1] * height)
                                x2 = int(smooth_landmarks[end][0] * width)
                                y2 = int(smooth_landmarks[end][1] * height)

                                cv2.line(
                                    frame,
                                    (x1, y1),
                                    (x2, y2),
                                    (0, 255, 0),
                                    2
                                )

                        # Vẽ các chấm xanh tại khớp
                        for i, p in enumerate(points):
                            if (
                                p.visibility > 0.5
                                or track["missing_landmarks"][i] <= 5
                            ):
                                x = int(smooth_landmarks[i][0] * width)
                                y = int(smooth_landmarks[i][1] * height)

                                cv2.circle(
                                    frame, (x, y), 4,
                                    (0, 255, 0), -1
                                )
                        if person_idx in assigned:
                            track_id = assigned[person_idx]
                            track = tracks[track_id]

                            if "display_center" not in track:
                                track["display_center"] = person["center"]

                            smooth = 0.35

                            old_x, old_y = track["display_center"]
                            new_x, new_y = person["center"]

                            track["display_center"] = (
                                old_x * (1 - smooth) + new_x * smooth,
                                old_y * (1 - smooth) + new_y * smooth
                            )

                            center_x = int(track["display_center"][0] * width)
                            center_y = int(track["display_center"][1] * height)

                            direction = detect_body_direction(
                                points, width, height
                            )                           
                            print("HUONG CO THE:", track_id, direction)

                            labels.append(
                                (center_x, center_y, track_id, direction)
                            )

                    # Chuyển ảnh sang Pillow để viết chữ tiếng Việt
                    frame_pil = Image.fromarray(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    )
                    draw = ImageDraw.Draw(frame_pil)

                    for center_x, center_y, track_id, direction in labels:
                        draw.text(
                            (center_x, center_y - 30),
                            f"ID: {track_id} | {direction}",
                            font=font,
                            fill=(255, 255, 0)
                        )

                    # Chuyển ảnh trở lại OpenCV
                    frame = cv2.cvtColor(
                        np.array(frame_pil),
                        cv2.COLOR_RGB2BGR
                    )

                    cv2.putText(
                        frame, f"PEOPLE: {len(people)}",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2
                    )

                    writer.write(frame)

                    preview = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )
                frame_no += 1

    finally:
        cap.release()
        writer.release()

    if total == 0:
        raise ValueError("Video không có khung hình đọc được.")

    h264_output = tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    ).name

    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", output,
                "-i", path,
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-shortest",
                "-movflags", "+faststart",
                h264_output
            ],
            check=True,
            capture_output=True,
            text=True
        )

    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Không chuyển mã được video: " + e.stderr[-1000:]
        )

    finally:
        if os.path.exists(output):
            os.remove(output)
    # Đưa lịch sử chuyển động cổ tay vào kết quả từng người
    for track_id, track in tracks.items():
        history = track.get("arm_history", [])

        if history:
            for item in reversed(pose_data):
                if item["id"] == track_id:
                    item["arm_history"] = history
                    break
    # Đưa lịch sử chuyển động hông vào kết quả từng người
    for track_id, track in tracks.items():
        hip_history = track.get("hip_history", [])

        if hip_history:
            for item in reversed(pose_data):
                if item["id"] == track_id:
                    item["hip_history"] = hip_history
                    break                    
    return h264_output, preview, total, detected, sorted(seen_ids), pose_data

# ==============================
# GIAO DIỆN AI COACH
# ==============================

st.subheader("Hệ thống nhận diện và phân tích kỹ thuật bóng chuyền")


st.markdown(
    """
    Phân tích chuyển động, nhận diện người chơi và hỗ trợ
    đánh giá kỹ thuật chuyền bóng thấp tay và cao tay bằng trí tuệ nhân tạo.
    """
)

st.divider()

# Lựa chọn chế độ phân tích
st.header("⚙️ Thiết lập phân tích")

mode = st.radio(
    "Chọn kỹ thuật cần phân tích:",
    [
        "Chuyền bóng thấp tay",
        "Chuyền bóng cao tay",
        "Phân tích cả hai kỹ thuật"
    ],
    horizontal=True
)

st.divider()

# Khu vực tải video
st.header("🎥 Video đầu vào")
# Lưu kết quả phân tích trong phiên làm việc
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
# Lưu dữ liệu video thầy làm mẫu tham chiếu
if "reference_pose_data" not in st.session_state:
    st.session_state.reference_pose_data = None

if "reference_video_name" not in st.session_state:
    st.session_state.reference_video_name = None
# Lưu kết quả phân tích tổng hợp của video thầy
if "reference_summary" not in st.session_state:
    st.session_state.reference_summary = None    

if "last_video_hash" not in st.session_state:
    st.session_state.last_video_hash = None

is_reference_video = st.checkbox(
    "Video này là video thầy thực hiện đúng kỹ thuật (mẫu chuẩn)",
    key="is_reference_video"
)

video = st.file_uploader(
    "Tải video cần phân tích lên",
    type=["mp4", "mov", "avi", "m4v"]
)
# Kiểm tra video mới
if video is not None:
    current_video_hash = hashlib.sha256(
        video.getvalue()
    ).hexdigest()

    if (
        st.session_state.last_video_hash is not None
        and current_video_hash != st.session_state.last_video_hash
    ):
        st.session_state.analysis_result = None

    st.session_state.last_video_hash = current_video_hash

if video:
    st.video(video)

    if st.button("🚀 Bắt đầu phân tích", use_container_width=True):
        temp = None
        normalized = None
        result_file = None

        try:
            suffix = Path(video.name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix
            ) as f:
                f.write(video.getbuffer())
                temp = f.name

            # Chuẩn hóa chiều video bằng FFmpeg
            normalized = tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ).name

            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", temp,
                    "-map", "0:v:0",
                    "-map", "0:a?",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-movflags", "+faststart",
                    normalized
                ],
                check=True,
                capture_output=True,
                text=True
            )

            with st.spinner("Đang nhận diện và phân tích video..."):
                result_file, preview, total, detected, player_ids, pose_data = analyze(normalized, mode)
            # Đọc video kết quả thành dữ liệu trong bộ nhớ
            with open(result_file, "rb") as f:
                result_video = f.read()

            # Lưu toàn bộ kết quả vào session_state
            st.session_state.analysis_result = {
                "preview": preview,
                "total": total,
                "detected": detected,
                "player_ids": player_ids,
                "pose_data": pose_data,
                "result_video": result_video
            }

            # Nếu đây là video thầy, lưu dữ liệu làm mẫu tham chiếu
            if is_reference_video:
                st.session_state.reference_pose_data = pose_data
                st.session_state.reference_video_name = video.name

                st.success("Đã lưu dữ liệu video thầy làm mẫu tham chiếu!")
            st.success("Đã xử lý video thành công!")

        except Exception as e:
            st.error("Phân tích thất bại:")
            st.code(str(e))

        finally:
            for file_path in (temp, normalized):
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)

    # Hiển thị kết quả đã lưu
    if st.session_state.analysis_result is not None:

        result = st.session_state.analysis_result

        json_data = json.dumps(
            result["pose_data"],
            ensure_ascii=False,
            indent=2
        )

        st.download_button(
            "📥 Tải dữ liệu khung xương (JSON)",
            data=json_data,
            file_name="du_lieu_khung_xuong.json",
            mime="application/json"
        )

        # Thông tin tổng quan
        st.header("📊 Kết quả tổng quan")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Tổng số khung hình", result["total"])

        with col2:
            st.metric(
                "Khung hình nhận diện được",
                result["detected"]
            )

        # Hình ảnh phân tích
        if result["preview"] is not None:
            st.subheader("🖼️ Hình ảnh nhận diện")
            st.image(
                result["preview"],
                caption="Khung hình phân tích cuối cùng"
            )

        # Video kết quả
        st.subheader("🎬 Video sau phân tích")
        st.video(result["result_video"])

        st.download_button(
            "⬇️ Tải video kết quả",
            data=result["result_video"],
            file_name="ket_qua.mp4",
            mime="video/mp4",
            use_container_width=True
        )

        # Khu vực kết quả từng người
        st.divider()
        st.header("👥 Kết quả theo từng người")

        player_ids = result["player_ids"]

        if player_ids:
            st.write(
                f"Tổng số người chơi đã nhận diện: {len(player_ids)}"
            )

            cols = st.columns(len(player_ids))

            for col, track_id in zip(cols, player_ids):
                with col:
                    st.metric(
                        f"Người chơi ID {track_id}",
                        "Đã nhận diện"
                    )
        else:
            st.warning("Chưa nhận diện được người chơi nào.")

        # Khu vực đánh giá kỹ thuật
        st.header("📝 Đánh giá kỹ thuật")

        pose_data = result["pose_data"]

        if pose_data:
            # Gom toàn bộ dữ liệu theo từng người chơi
            items_by_id = {}

            for item in pose_data:
                track_id = item["id"]

                if track_id not in items_by_id:
                    items_by_id[track_id] = []

                items_by_id[track_id].append(item)

            # Giữ dữ liệu khung hình cuối để làm thông tin gốc
            latest_by_id = {
                track_id: items[-1]
                for track_id, items in items_by_id.items()
            }
            # Tổng hợp tư thế bằng giá trị trung vị
            for track_id, item in latest_by_id.items():
                player_items = items_by_id[track_id]
                # Tổng hợp độ dịch chuyển của người chơi
                movement_values = [
                    x["center_movement"]
                    for x in player_items
                    if isinstance(x.get("center_movement"), (int, float))
                ]

                movement_values = [
                    x["center_movement"]
                    for x in player_items
                    if isinstance(x.get("center_movement"), (int, float))
                ]

                movement_pixels = [
                    x["center_movement_pixels"]
                    for x in player_items
                    if isinstance(
                        x.get("center_movement_pixels"), (int, float)
                    )
                ]
                movement_shoulder_ratios = [
                    x["center_movement_shoulder_ratio"]
                    for x in player_items
                    if isinstance(
                        x.get("center_movement_shoulder_ratio"),
                        (int, float)
                    )
                ]                

                item["movement_summary"] = {
                    "so_lan_do": len(movement_values),

                    "trung_binh": (
                        round(statistics.mean(movement_values), 4)
                        if movement_values else None
                    ),

                    "lon_nhat": (
                        round(max(movement_values), 4)
                        if movement_values else None
                    ),

                    "trung_binh_pixel": (
                        round(statistics.mean(movement_pixels), 2)
                        if movement_pixels else None
                    ),

                    "lon_nhat_pixel": (
                        round(max(movement_pixels), 2)
                        if movement_pixels else None
                    ),

                    "so_lan_do_theo_vai": len(movement_shoulder_ratios),
                    "so_lan_do_thieu_do_tin_cay_vai": sum(
                        1 for x in player_items
                        if x.get("movement_measurement_reason")
                        == "Độ tin cậy hai vai không đủ"
                    ),

                    "so_lan_do_vai_qua_nho": sum(
                        1 for x in player_items
                        if x.get("movement_measurement_reason")
                        == "Chiều rộng vai quá nhỏ"
                    ),                    
                     "so_lan_do_bi_loai": (
                        max(0, len(movement_pixels) - len(movement_shoulder_ratios))
                    ),

                    "ti_le_do_hop_le": (
                        round(
                            len(movement_shoulder_ratios)
                            / len(movement_pixels) * 100,
                            2
                        )
                        if movement_pixels else 0
                    ),                   

                    "trung_binh_theo_vai": (
                        round(statistics.mean(movement_shoulder_ratios), 4)
                        if movement_shoulder_ratios else None
                    ),
                    "trung_vi_theo_vai": (
                        round(statistics.median(movement_shoulder_ratios), 4)
                        if movement_shoulder_ratios else None
                    ),                    

                    "lon_nhat_theo_vai": (
                        round(max(movement_shoulder_ratios), 4)
                        if movement_shoulder_ratios else None
                    ),

                    # Thống kê hướng di chuyển
                    "huong_di_chuyen": {
                        huong: sum(
                            1 for x in player_items
                            if x.get("movement_measurement_reason") == "Hợp lệ"
                            and x.get("movement_direction") == huong
                        )
                        for huong in [
                            "Sang trái trên hình",
                            "Sang phải trên hình",
                            "Lên trên hình",
                            "Xuống dưới hình",
                            "Di chuyển chéo",
                            "Ít di chuyển"
                        ]
                    }
                
                }
                valid_ready = [
                    x["ready_posture"]
                    for x in player_items
                    if x.get("ready_posture", {}).get("trang_thai")
                    == "Đủ dữ liệu đo"
                ]
                # Trích xuất góc gối theo từng khung hình
                knee_angle_series = []

                for x in player_items:
                    ready_data = x.get("ready_posture", {})

                    left = ready_data.get("goc_goi_trai")
                    right = ready_data.get("goc_goi_phai")

                    if (
                        ready_data.get("trang_thai") == "Đủ dữ liệu đo"
                        and isinstance(left, (int, float))
                        and isinstance(right, (int, float))
                    ):
                        knee_angle_series.append({
                            "frame": x.get("frame"),
                            "timestamp": x.get("timestamp"),
                            "goc_goi_trai": left,
                            "goc_goi_phai": right,
                            "goc_goi_trung_binh": round(
                                (left + right) / 2, 2
                            )
                        })

                item["knee_angle_series"] = knee_angle_series
                # Trích xuất vị trí hông theo từng khung hình
                hip_position_series = []

                for point in item.get("hip_history", []):
                    hip_position = point.get("hip_position")

                    if isinstance(hip_position, (int, float)):
                        hip_position_series.append({
                            "timestamp": point.get("timestamp"),
                            "vi_tri_hong": hip_position
                        })

                item["hip_position_series"] = hip_position_series
                # Nhận diện xu hướng thay đổi vị trí hông
                hip_phase_series = []

                for i, point in enumerate(hip_position_series):
                    start = max(0, i - 2)
                    end = min(len(hip_position_series), i + 3)

                    nearby_positions = [
                        x["vi_tri_hong"]
                        for x in hip_position_series[start:end]
                    ]

                    smoothed_position = statistics.mean(
                        nearby_positions
                    )

                    phase = "Chưa xác định"
                    position_change = None

                    if i >= 3:
                        previous_start = max(0, i - 5)
                        previous_end = i - 2

                        previous_positions = [
                            x["vi_tri_hong"]
                            for x in hip_position_series[
                                previous_start:previous_end
                            ]
                        ]

                        if previous_positions:
                            previous_position = statistics.mean(
                                previous_positions
                            )

                            position_change = round(
                                smoothed_position - previous_position,
                                4
                            )

                            if position_change > 0.01:
                                phase = "Hông đang hạ xuống"

                            elif position_change < -0.01:
                                phase = "Hông đang nâng lên"

                            else:
                                phase = "Vị trí hông tương đối ổn định"

                    hip_phase_series.append({
                        "timestamp": point.get("timestamp"),
                        "vi_tri_hong": point.get("vi_tri_hong"),
                        "bien_thien_vi_tri": position_change,
                        "giai_doan": phase
                    })

                item["hip_phase_series"] = hip_phase_series
                # Gom các khung hình thành giai đoạn chuyển động của hông
                hip_phase_intervals = []
                current_hip_phase = None
                hip_phase_start = None
                hip_phase_end = None

                for point in hip_phase_series:
                    phase = point.get("giai_doan")
                    timestamp = point.get("timestamp")

                    if phase not in [
                        "Hông đang hạ xuống",
                        "Vị trí hông tương đối ổn định",
                        "Hông đang nâng lên"
                    ]:
                        phase = None

                    if phase != current_hip_phase:
                        if (
                            current_hip_phase is not None
                            and hip_phase_start is not None
                            and hip_phase_end is not None
                            and hip_phase_end - hip_phase_start >= 0.2
                        ):
                            hip_phase_intervals.append({
                                "giai_doan": current_hip_phase,
                                "bat_dau": round(hip_phase_start, 2),
                                "ket_thuc": round(hip_phase_end, 2),
                                "thoi_luong": round(
                                    hip_phase_end - hip_phase_start, 2
                                )
                            })

                        current_hip_phase = phase
                        hip_phase_start = timestamp if phase else None
                        hip_phase_end = timestamp if phase else None

                    elif phase is not None:
                        hip_phase_end = timestamp

                # Lưu giai đoạn cuối cùng
                if (
                    current_hip_phase is not None
                    and hip_phase_start is not None
                    and hip_phase_end is not None
                    and hip_phase_end - hip_phase_start >= 0.2
                ):
                    hip_phase_intervals.append({
                        "giai_doan": current_hip_phase,
                        "bat_dau": round(hip_phase_start, 2),
                        "ket_thuc": round(hip_phase_end, 2),
                        "thoi_luong": round(
                            hip_phase_end - hip_phase_start, 2
                        )
                    })

                # Gộp các giai đoạn cùng loại nếu khoảng cách không quá 0.3 giây
                merged_hip_intervals = []

                for interval in hip_phase_intervals:
                    if merged_hip_intervals:
                        previous = merged_hip_intervals[-1]

                        gap = (
                            interval["bat_dau"]
                            - previous["ket_thuc"]
                        )

                        if (
                            interval["giai_doan"] == previous["giai_doan"]
                            and 0 <= gap <= 0.3
                        ):
                            previous["ket_thuc"] = interval["ket_thuc"]
                            previous["thoi_luong"] = round(
                                previous["ket_thuc"]
                                - previous["bat_dau"],
                                2
                            )
                            continue

                    merged_hip_intervals.append(interval.copy())

                item["hip_phase_intervals"] = merged_hip_intervals
                # Tổng hợp số lượng và thời lượng các giai đoạn hông
                hip_phase_summary = {}

                for phase_name in [
                    "Hông đang hạ xuống",
                    "Vị trí hông tương đối ổn định",
                    "Hông đang nâng lên"
                ]:
                    phase_intervals = [
                        x for x in merged_hip_intervals
                        if x["giai_doan"] == phase_name
                    ]

                    hip_phase_summary[phase_name] = {
                        "so_giai_doan": len(phase_intervals),
                        "tong_thoi_luong": round(
                            sum(
                                x["thoi_luong"]
                                for x in phase_intervals
                            ),
                            2
                        )
                    }

                item["hip_phase_summary"] = hip_phase_summary                
                # Nhận diện xu hướng chuyển động của gối
                knee_phase_series = []
                # Xác định góc gối thấp nhất trong video
                minimum_knee_angle = (
                    min(
                        x["goc_goi_trung_binh"]
                        for x in knee_angle_series
                    )
                    if knee_angle_series else None
                )                

                for i, point in enumerate(knee_angle_series):
                    # Làm mượt góc gối bằng trung bình các khung hình lân cận
                    start = max(0, i - 2)
                    end = min(len(knee_angle_series), i + 3)

                    nearby_angles = [
                        x["goc_goi_trung_binh"]
                        for x in knee_angle_series[start:end]
                    ]

                    smoothed_angle = statistics.mean(nearby_angles)

                    phase = "Chưa xác định"
                    angle_change = None

                    # So sánh với dữ liệu trước đó
                    if i >= 3:
                        previous_start = max(0, i - 5)
                        previous_end = min(len(knee_angle_series), i - 2)

                        previous_angles = [
                            x["goc_goi_trung_binh"]
                            for x in knee_angle_series[
                                previous_start:previous_end
                            ]
                        ]

                        if previous_angles:
                            previous_angle = statistics.mean(
                                previous_angles
                            )

                            angle_change = round(
                                smoothed_angle - previous_angle, 2
                            )

                            if (
                                minimum_knee_angle is not None
                                and smoothed_angle <= minimum_knee_angle + 15
                                and abs(angle_change) < 5
                            ):
                                phase = "Đang giữ tư thế thấp"

                            elif angle_change <= -5:
                                phase = "Đang khụy gối"

                            elif angle_change >= 5:
                                phase = "Đang duỗi gối"

                            else:
                                phase = "Góc gối tương đối ổn định"
                    knee_phase_series.append({
                        "frame": point.get("frame"),
                        "timestamp": point.get("timestamp"),
                        "goc_goi_trung_binh": point.get(
                            "goc_goi_trung_binh"
                        ),
                        "bien_thien_goc": angle_change,
                        "giai_doan": phase
                    })

                item["knee_phase_series"] = knee_phase_series  
                # Gom các khung hình thành giai đoạn chuyển động
                knee_phase_intervals = []
                current_phase = None
                phase_start = None
                phase_end = None

                for point in knee_phase_series:
                    phase = point.get("giai_doan")
                    timestamp = point.get("timestamp")

                    if phase not in [
                        "Đang khụy gối",
                        "Đang giữ tư thế thấp",
                        "Đang duỗi gối"
                    ]:
                        phase = None
                    if phase != current_phase:
                        if (
                            current_phase is not None
                            and phase_start is not None
                            and phase_end is not None
                            and phase_end - phase_start >= 0.2
                        ):
                            knee_phase_intervals.append({
                                "giai_doan": current_phase,
                                "bat_dau": round(phase_start, 2),
                                "ket_thuc": round(phase_end, 2),
                                "thoi_luong": round(
                                    phase_end - phase_start, 2
                                )
                            })

                        current_phase = phase
                        phase_start = timestamp if phase else None
                        phase_end = timestamp if phase else None

                    elif phase is not None:
                        phase_end = timestamp

                # Lưu giai đoạn cuối cùng
                if (
                    current_phase is not None
                    and phase_start is not None
                    and phase_end is not None
                    and phase_end - phase_start >= 0.2
                ):
                    knee_phase_intervals.append({
                        "giai_doan": current_phase,
                        "bat_dau": round(phase_start, 2),
                        "ket_thuc": round(phase_end, 2),
                        "thoi_luong": round(
                            phase_end - phase_start, 2
                        )
                    })

                item["knee_phase_intervals"] = knee_phase_intervals
                # Gộp các giai đoạn cùng loại nếu khoảng cách ngắn
                merged_intervals = []

                for phase in knee_phase_intervals:
                    if (
                        merged_intervals
                        and merged_intervals[-1]["giai_doan"]
                        == phase["giai_doan"]
                        and phase["bat_dau"]
                        - merged_intervals[-1]["ket_thuc"] <= 0.3
                    ):
                        merged_intervals[-1]["ket_thuc"] = (
                            phase["ket_thuc"]
                        )

                        merged_intervals[-1]["thoi_luong"] = round(
                            merged_intervals[-1]["ket_thuc"]
                            - merged_intervals[-1]["bat_dau"],
                            2
                        )

                    else:
                        merged_intervals.append(phase.copy())

                item["knee_phase_intervals"] = merged_intervals                
                # Đối chiếu chuyển động hông và gối
                hip_knee_comparison = []

                hip_intervals = item.get(
                    "hip_phase_intervals", []
                )

                knee_intervals = item.get(
                    "knee_phase_intervals", []
                )

                for hip in hip_intervals:
                    for knee in knee_intervals:
                        overlap_start = max(
                            hip["bat_dau"],
                            knee["bat_dau"]
                        )

                        overlap_end = min(
                            hip["ket_thuc"],
                            knee["ket_thuc"]
                        )

                        overlap_duration = overlap_end - overlap_start

                        if overlap_duration >= 0.2:
                            hip_phase = hip["giai_doan"]
                            knee_phase = knee["giai_doan"]

                            if (
                                hip_phase == "Hông đang hạ xuống"
                                and knee_phase == "Đang khụy gối"
                            ):
                                assessment = "Hông hạ xuống đồng thời với gối khụy"

                            elif (
                                hip_phase == "Hông đang nâng lên"
                                and knee_phase == "Đang duỗi gối"
                            ):
                                assessment = "Hông nâng lên đồng thời với gối duỗi"

                            elif (
                                hip_phase == "Vị trí hông tương đối ổn định"
                                and knee_phase == "Đang giữ tư thế thấp"
                            ):
                                assessment = (
                                    "Hông giữ vị trí tương đối ổn định "
                                    "trong khi gối duy trì tư thế thấp"
                                )
                            else:
                                assessment = "Chuyển động hông và gối chưa tương ứng"

                            hip_knee_comparison.append({
                                "bat_dau": round(overlap_start, 2),
                                "ket_thuc": round(overlap_end, 2),
                                "thoi_luong": round(overlap_duration, 2),
                                "giai_doan_hong": hip_phase,
                                "giai_doan_goi": knee_phase,
                                "nhan_xet": assessment
                            })

                item["hip_knee_comparison"] = hip_knee_comparison
                # Thống kê kết quả đối chiếu hông và gối
                corresponding_count = sum(
                    1 for x in hip_knee_comparison
                    if x.get("nhan_xet") in [
                        "Hông hạ xuống đồng thời với gối khụy",
                        "Hông nâng lên đồng thời với gối duỗi",
                        "Hông giữ vị trí tương đối ổn định trong khi gối duy trì tư thế thấp"
                    ]
                )

                not_corresponding_count = (
                    len(hip_knee_comparison) - corresponding_count
                )

                item["hip_knee_summary"] = {
                    "so_giai_doan_tuong_ung": corresponding_count,
                    "so_giai_doan_chua_tuong_ung": not_corresponding_count
                }

                if valid_ready:                

                    ready_summary = {
                        "trang_thai": "Đủ dữ liệu đo"
                    }

                    for key in [
                        "goc_goi_trai",
                        "goc_goi_phai",
                        "chenh_lech_goc_goi",
                        "do_rong_chan_so_voi_vai",
                        "do_nghieng_than_trong_hinh",
                        "vi_tri_hong_tuong_doi"
                    ]:
                        values = [
                            x.get(key)
                            for x in valid_ready
                            if isinstance(x.get(key), (int, float))
                        ]

                        ready_summary[key] = (
                            round(statistics.median(values), 3)
                            if values else None
                        )
                    goc_quay_values = [
                        x.get("goc_quay")
                        for x in valid_ready
                        if x.get("goc_quay") is not None
                    ]

                    ready_summary["goc_quay"] = (
                        statistics.mode(goc_quay_values)
                        if goc_quay_values else None
                    )
                    goc_goi_values = [
                        (x["goc_goi_trai"] + x["goc_goi_phai"]) / 2
                        for x in valid_ready
                        if isinstance(x.get("goc_goi_trai"), (int, float))
                        and isinstance(x.get("goc_goi_phai"), (int, float))
                    ]

                    ready_summary["goc_goi_trung_binh"] = (
                        round(statistics.median(goc_goi_values), 2)
                        if goc_goi_values else None
                    )

                    ready_summary["goc_goi_nho_nhat"] = (
                        round(min(goc_goi_values), 2)
                        if goc_goi_values else None
                    )

                    ready_summary["goc_goi_lon_nhat"] = (
                        round(max(goc_goi_values), 2)
                        if goc_goi_values else None
                    )  
                    item["ready_summary"] = ready_summary                    
                    # Đánh giá độ rộng chân theo giá trị trung vị
                    stance_ratio = ready_summary.get(
                        "do_rong_chan_so_voi_vai"
                    )

                    ready_summary["danh_gia_do_rong_chan"] = (
                        "Đã đo được tỉ lệ độ rộng chân so với vai"
                        if stance_ratio is not None
                        else "Chưa đủ dữ liệu để đo độ rộng chân"
                    )
                    # Ghi nhận số đo góc gối, không tự kết luận khuỵu gối
                    average_knee = ready_summary.get(
                        "goc_goi_trung_binh"
                    )

                    ready_summary["danh_gia_khuỵu_goi"] = (
                        "Đã đo được góc gối trung bình"
                        if average_knee is not None
                        else "Chưa đủ dữ liệu để đo góc gối"
                    )
                    item["ready_posture"] = ready_summary                    
                # Tổng hợp dữ liệu cánh tay
                # Lọc dữ liệu từng tay độc lập
                valid_left_arm = [
                    x["arm_posture"]["tay_trai"]
                    for x in player_items
                    if x.get("arm_posture", {})
                    .get("tay_trai", {})
                    .get("trang_thai") == "Đủ dữ liệu đo"
                ]

                valid_right_arm = [
                    x["arm_posture"]["tay_phai"]
                    for x in player_items
                    if x.get("arm_posture", {})
                    .get("tay_phai", {})
                    .get("trang_thai") == "Đủ dữ liệu đo"
                ]

                # Chỉ lấy khung hình có đủ dữ liệu cả hai tay
                valid_arm = [
                    x["arm_posture"]
                    for x in player_items
                    if (
                        x.get("arm_posture", {})
                        .get("tay_trai", {})
                        .get("trang_thai") == "Đủ dữ liệu đo"
                        and
                        x.get("arm_posture", {})
                        .get("tay_phai", {})
                        .get("trang_thai") == "Đủ dữ liệu đo"
                    )
                ]

                # Tổng hợp độ tin cậy từng điểm khung xương
                visibility_summary = {}

                for key in [
                    "vai_trai",
                    "vai_phai",
                    "khuyu_tay_trai",
                    "khuyu_tay_phai",
                    "co_tay_trai",
                    "co_tay_phai"
                ]:
                    values = [
                        x["arm_posture"]["visibility"][key]
                        for x in player_items
                        if (
                            "visibility" in x.get("arm_posture", {})
                            and key in x["arm_posture"]["visibility"]
                        )
                    ]

                    visibility_summary[key] = (
                        round(statistics.mean(values), 3)
                        if values else None
                    )

                # Hàm tổng hợp dữ liệu của một tay
                def summarize_arm_side(valid_data):
                    result = {
                        "trang_thai": (
                            "Đủ dữ liệu đo"
                            if valid_data else "Chưa đủ dữ liệu"
                        )
                    }
                    
                    for key in [
                        "khoang_cach_vai_co_tay",
                        "co_tay_y",
                        "goc_khuyu_tay"
                    ]:
                        values = [
                            x[key]
                            for x in valid_data
                            if isinstance(x.get(key), (int, float))
                        ]

                        result[key] = (
                            round(statistics.median(values), 3)
                            if values else None
                        )

                    values = [
                        x["co_tay_cao_hon_vai"]
                        for x in valid_data
                        if isinstance(
                            x.get("co_tay_cao_hon_vai"), bool
                        )
                    ]

                    result["co_tay_cao_hon_vai"] = (
                        sum(values) > len(values) / 2
                        if values else None
                    )

                    return result

                arm_summary = {
                    "trang_thai": (
                        "Đủ dữ liệu đo"
                        if valid_arm
                        else "Đủ dữ liệu một phần"
                        if valid_left_arm or valid_right_arm
                        else "Chưa đủ dữ liệu"
                    ),
                    "visibility_trung_binh": visibility_summary,
                    "tay_trai": summarize_arm_side(valid_left_arm),
                    "tay_phai": summarize_arm_side(valid_right_arm)
                }

                # Tổng hợp số đo khi cả hai tay cùng đủ dữ liệu
                for key in [
                    "khoang_cach_hai_co_tay",
                    "ti_le_khoang_cach_co_tay_va_vai"
                ]:
                    values = [
                        x[key]
                        for x in valid_arm
                        if isinstance(x.get(key), (int, float))
                    ]

                    arm_summary[key] = (
                        round(statistics.median(values), 2)
                        if values else None
                    )

                # Tổng hợp vị trí hai cổ tay so với mũi
                values = [
                    x["hai_co_tay_cao_hon_mui"]
                    for x in valid_arm
                    if isinstance(
                        x.get("hai_co_tay_cao_hon_mui"), bool
                    )
                ]

                arm_summary["hai_co_tay_cao_hon_mui"] = (
                    sum(values) > len(values) / 2
                    if values else None
                )

                item["arm_posture"] = arm_summary

                item["so_khung_hinh_canh_tay_hop_le"] = len(valid_arm)

                item["ti_le_nhan_dien_canh_tay"] = round(
                    len(valid_arm) / len(player_items) * 100, 1
                ) if player_items else 0

                item["ti_le_tay_trai"] = round(
                    len(valid_left_arm) / len(player_items) * 100, 1
                ) if player_items else 0

                item["ti_le_tay_phai"] = round(
                    len(valid_right_arm) / len(player_items) * 100, 1
                ) if player_items else 0
                # Thống kê số khung hình
                item["so_khung_hinh_hop_le"] = len(valid_ready)
                item["tong_so_khung_hinh"] = len(player_items)

                item["ti_le_nhan_dien"] = round(
                    len(valid_ready) / len(player_items) * 100, 1
                ) if player_items else 0

            # Lưu kết quả tổng hợp video thầy làm mẫu
            if st.session_state.get("is_reference_video", False):
                st.session_state.reference_summary = latest_by_id

                st.success(
                    "Đã lưu đầy đủ kết quả phân tích video thầy làm mẫu!"
                )

            # Kiểm tra dữ liệu đã lưu
            st.write("🔍 KIỂM TRA DỮ LIỆU THAM CHIẾU")
            st.write(
                "Đã lưu reference_summary:",
                st.session_state.reference_summary is not None
            )
            st.write(
                "Số người chơi đã lưu:",
                len(st.session_state.reference_summary)
                if st.session_state.reference_summary else 0
            )

            for track_id, item in latest_by_id.items():
                st.subheader(f"Người chơi ID {track_id}")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Khung hình đủ dữ liệu",
                        item.get("so_khung_hinh_hop_le", 0)
                    )

                with col2:
                    st.metric(
                        "Khung hình đã nhận diện",
                        item.get("tong_so_khung_hinh", 0)
                    )

                with col3:
                    st.metric(
                        "Tỉ lệ phân tích tư thế",
                        f"{item.get('ti_le_nhan_dien', 0)}%"
                    )
                # Thống kê hướng di chuyển
                movement = item.get("movement_summary", {})
                directions = movement.get("huong_di_chuyen", {})

                st.markdown("### 🏃 Hướng di chuyển")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Sang trái",
                        directions.get("Sang trái trên hình", 0)
                    )

                with col2:
                    st.metric(
                        "Sang phải",
                        directions.get("Sang phải trên hình", 0)
                    )

                with col3:
                    st.metric(
                        "Di chuyển chéo",
                        directions.get("Di chuyển chéo", 0)
                    )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Lên trên hình",
                        directions.get("Lên trên hình", 0)
                    )

                with col2:
                    st.metric(
                        "Xuống dưới hình",
                        directions.get("Xuống dưới hình", 0)
                    )

                with col3:
                    st.metric(
                        "Ít di chuyển",
                        directions.get("Ít di chuyển", 0)
                    )

                st.caption(
                    "Số liệu thể hiện số khung hình ghi nhận từng hướng, "
                    "không phải số bước di chuyển thực tế."
                )                
                arm = item.get("arm_posture", {})

                st.metric(
                    "Tỉ lệ nhận diện đồng thời hai tay",
                    f"{item.get('ti_le_nhan_dien_canh_tay', 0)}%"
                )

                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "Độ tin cậy tay trái",
                        f"{item.get('ti_le_tay_trai', 0)}%"
                    )

                with col2:
                    st.metric(
                        "Độ tin cậy tay phải",
                        f"{item.get('ti_le_tay_phai', 0)}%"
                    )                    
                visibility = arm.get("visibility_trung_binh", {})

                if visibility:
                    st.markdown("**🔍 Độ tin cậy khung xương cánh tay**")

                    labels = {
                        "vai_trai": "Vai trái",
                        "vai_phai": "Vai phải",
                        "khuyu_tay_trai": "Khuỷu tay trái",
                        "khuyu_tay_phai": "Khuỷu tay phải",
                        "co_tay_trai": "Cổ tay trái",
                        "co_tay_phai": "Cổ tay phải"
                    }

                    cols = st.columns(3)

                    for index, (key, label) in enumerate(labels.items()):
                        with cols[index % 3]:
                            value = visibility.get(key)

                            st.metric(
                                label,
                                f"{value * 100:.1f}%"
                                if value is not None else "Chưa có dữ liệu"
                            )               
                # Đánh giá riêng độ tin cậy từng tay
                left_arm = arm.get("tay_trai", {})
                right_arm = arm.get("tay_phai", {})

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### ✋ Tay trái")
                    left_confidence = item.get(
                        "ti_le_tay_trai", 0
                    )

                    if left_confidence >= 70:
                        st.success(
                            f"Độ tin cậy: {left_confidence}%"
                        )
                    elif left_confidence >= 40:
                        st.warning(
                            f"Độ tin cậy: {left_confidence}%"
                        )
                    else:
                        st.error(
                            f"Độ tin cậy: {left_confidence}%"
                        )

                    if left_arm.get("trang_thai") == "Đủ dữ liệu đo":
                        distance_left = left_arm.get(
                            "khoang_cach_vai_co_tay"
                        )
                        wrist_left = left_arm.get(
                            "co_tay_cao_hon_vai"
                        )

                        st.metric(
                            "Khoảng cách vai - cổ tay",
                            f"{distance_left} px"
                            if distance_left is not None
                            else "Chưa đo được"
                        )
                        elbow_left = left_arm.get(
                            "goc_khuyu_tay"
                        )

                        st.metric(
                            "Góc khuỷu tay trái",
                            f"{elbow_left}°"
                            if elbow_left is not None
                            else "Chưa đo được"
                        )                        

                        st.metric(
                            "Cổ tay cao hơn vai",
                            "Có" if wrist_left else "Không"
                            if wrist_left is not None
                            else "Chưa xác định"
                        )
                    else:
                        st.info("Tay trái chưa đủ dữ liệu đo.")

                with col2:
                    st.markdown("### ✋ Tay phải")
                    right_confidence = item.get(
                        "ti_le_tay_phai", 0
                    )

                    if right_confidence >= 70:
                        st.success(
                            f"Độ tin cậy: {right_confidence}%"
                        )
                    elif right_confidence >= 40:
                        st.warning(
                            f"Độ tin cậy: {right_confidence}%"
                        )
                    else:
                        st.error(
                            f"Độ tin cậy: {right_confidence}%"
                        )

                    if right_arm.get("trang_thai") == "Đủ dữ liệu đo":
                        distance_right = right_arm.get(
                            "khoang_cach_vai_co_tay"
                        )
                        wrist_right = right_arm.get(
                            "co_tay_cao_hon_vai"
                        )

                        st.metric(
                            "Khoảng cách vai - cổ tay",
                            f"{distance_right} px"
                            if distance_right is not None
                            else "Chưa đo được"
                        )
                        elbow_right = right_arm.get(
                            "goc_khuyu_tay"
                        )

                        st.metric(
                            "Góc khuỷu tay phải",
                            f"{elbow_right}°"
                            if elbow_right is not None
                            else "Chưa đo được"
                        )                        

                        st.metric(
                            "Cổ tay cao hơn vai",
                            (
                                "Có" if wrist_right else "Không"
                            )
                            if wrist_right is not None
                            else "Chưa xác định"
                        )
                    else:
                        st.info("Tay phải chưa đủ dữ liệu đo.")

                # Số đo cần dữ liệu đồng thời từ cả hai tay
                if arm.get("trang_thai") == "Đủ dữ liệu đo":
                    st.markdown("### 📏 Số đo kết hợp hai tay")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        distance_both = arm.get(
                            "khoang_cach_hai_co_tay"
                        )
                        st.metric(
                            "Khoảng cách hai cổ tay",
                            f"{distance_both} px"
                            if distance_both is not None
                            else "Chưa đo được"
                        )

                    with col2:
                        ratio = arm.get(
                            "ti_le_khoang_cach_co_tay_va_vai"
                        )
                        st.metric(
                            "Tỉ lệ cổ tay/vai",
                            ratio if ratio is not None
                            else "Chưa đo được"
                        )

                    with col3:
                        both_above = arm.get(
                            "hai_co_tay_cao_hon_mui"
                        )
                        st.metric(
                            "Hai cổ tay cao hơn mũi",
                            (
                                "Có" if both_above else "Không"
                            )
                            if both_above is not None
                            else "Chưa xác định"
                        )
                else:
                    st.info(
                        "Chưa có đủ dữ liệu đồng thời từ hai tay "
                        "để tính các số đo kết hợp."
                    )

                st.caption(
                    "Các số đo trên phản ánh vị trí khớp trong hình ảnh, "
                    "không thay thế việc đánh giá đầy đủ kỹ thuật bóng chuyền."
                )
                # Đánh giá tư thế chuẩn bị
                st.markdown("### 🧍 Tư thế chuẩn bị")

                ready = item.get("ready_posture", {})

                if ready.get("trang_thai") == "Đủ dữ liệu đo":

                    # Các thông số đo được
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        left_knee = ready.get("goc_goi_trai")
                        st.metric(
                            "Góc gối trái",
                            f"{left_knee}°" if left_knee is not None else "Chưa đo"
                        )

                    with col2:
                        right_knee = ready.get("goc_goi_phai")
                        st.metric(
                            "Góc gối phải",
                            f"{right_knee}°" if right_knee is not None else "Chưa đo"
                        )

                    with col3:
                        stance = ready.get("do_rong_chan_so_voi_vai")
                        st.metric(
                            "Tỉ lệ rộng chân/vai",
                            stance if stance is not None else "Chưa đo"
                        )

                    with col4:
                        torso = ready.get("do_nghieng_than_trong_hinh")
                        st.metric(
                            "Độ lệch ngang tâm vai - tâm hông",
                            f"{torso}°" if torso is not None else "Chưa đo"
                        )
                    col5, col6 = st.columns(2)

                    with col5:
                        hip_position = ready.get("vi_tri_hong_tuong_doi")
                        st.metric(
                            "Vị trí hông tương đối",
                            f"{hip_position:.3f}"
                            if hip_position is not None else "Chưa đo"
                        )

                    with col6:
                        knee_difference = ready.get("chenh_lech_goc_goi")
                        st.metric(
                            "Độ chênh lệch góc hai gối",
                            f"{knee_difference}°"
                            if knee_difference is not None else "Chưa đo"
                        )
                        st.markdown("#### 📊 Thống kê góc gối")

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric(
                                "Góc gối trung vị",
                                f'{ready.get("goc_goi_trung_binh")}°'
                                if ready.get("goc_goi_trung_binh") is not None
                                else "Chưa đo"
                            )

                        with col2:
                            st.metric(
                                "Góc gối nhỏ nhất",
                                f'{ready.get("goc_goi_nho_nhat")}°'
                                if ready.get("goc_goi_nho_nhat") is not None
                                else "Chưa đo"
                            )

                        with col3:
                            st.metric(
                                "Góc gối lớn nhất",
                                f'{ready.get("goc_goi_lon_nhat")}°'
                                if ready.get("goc_goi_lon_nhat") is not None
                                else "Chưa đo"
                            )                        
                        # Dữ liệu góc gối theo từng khung hình
                        knee_series = item.get("knee_angle_series", [])

                        st.markdown("#### 📋 Góc gối theo thời gian")

                        if knee_series:
                            knee_table = [
                                {
                                    "Khung hình": x.get("frame"),
                                    "Thời gian (giây)": x.get("timestamp"),
                                    "Gối trái (°)": x.get("goc_goi_trai"),
                                    "Gối phải (°)": x.get("goc_goi_phai"),
                                    "Góc gối trung bình (°)": x.get(
                                        "goc_goi_trung_binh"
                                    )
                                }
                                for x in knee_series
                            ]

                            table_html = """
                            <table style="width:100%; border-collapse:collapse;">
                                <tr>
                                    <th>Khung hình</th>
                                    <th>Thời gian (giây)</th>
                                    <th>Gối trái (°)</th>
                                    <th>Gối phải (°)</th>
                                    <th>Góc trung bình (°)</th>
                                </tr>
                            """

                            for row in knee_table:
                                table_html += f"""
                                <tr>
                                    <td>{row["Khung hình"]}</td>
                                    <td>{row["Thời gian (giây)"]}</td>
                                    <td>{row["Gối trái (°)"]}</td>
                                    <td>{row["Gối phải (°)"]}</td>
                                    <td>{row["Góc gối trung bình (°)"]}</td>
                                </tr>
                                """

                            table_html += "</table>"

                            st.components.v1.html(
                                table_html,
                                height=500,
                                scrolling=True
                            )
                        else:
                            st.info(
                                "Chưa có dữ liệu góc gối theo khung hình."
                            )  
                        # Dữ liệu nhận diện giai đoạn chuyển động của gối
                        knee_phase_series = item.get(
                            "knee_phase_series", []
                        )

                        st.markdown("#### 🔄 Nhận diện giai đoạn chuyển động")

                        if knee_phase_series:
                            phase_table = [
                                {
                                    "Khung hình": x.get("frame"),
                                    "Thời gian (giây)": x.get("timestamp"),
                                    "Góc gối trung bình (°)": x.get(
                                        "goc_goi_trung_binh"
                                    ),
                                    "Biến thiên góc (°)": x.get(
                                        "bien_thien_goc"
                                    ),
                                    "Giai đoạn": x.get("giai_doan")
                                }
                                for x in knee_phase_series
                            ]

                            phase_html = """
                            <table style="width:100%; border-collapse:collapse;">
                                <tr>
                                    <th>Khung hình</th>
                                    <th>Thời gian (giây)</th>
                                    <th>Góc gối (°)</th>
                                    <th>Biến thiên (°)</th>
                                    <th>Giai đoạn</th>
                                </tr>
                            """

                            for row in phase_table:
                                phase_html += f"""
                                <tr>
                                    <td>{row["Khung hình"]}</td>
                                    <td>{row["Thời gian (giây)"]}</td>
                                    <td>{row["Góc gối trung bình (°)"]}</td>
                                    <td>{row["Biến thiên góc (°)"]}</td>
                                    <td>{row["Giai đoạn"]}</td>
                                </tr>
                                """

                            phase_html += "</table>"

                            st.components.v1.html(
                                phase_html,
                                height=500,
                                scrolling=True
                            )
                        else:
                            st.info(
                                "Chưa có dữ liệu nhận diện giai đoạn chuyển động."
                            )  
                        # Hiển thị các giai đoạn chuyển động đã gom
                        intervals = item.get(
                            "knee_phase_intervals", []
                        )

                        st.markdown("#### 📌 Tổng hợp giai đoạn chuyển động")

                        if intervals:
                            for index, phase in enumerate(intervals, 1):
                                st.write(
                                    f"**Giai đoạn {index}: "
                                    f"{phase['giai_doan']}**"
                                )

                                st.write(
                                    f"- Bắt đầu: {phase['bat_dau']} giây"
                                )
                                st.write(
                                    f"- Kết thúc: {phase['ket_thuc']} giây"
                                )
                                st.write(
                                    f"- Thời lượng: {phase['thoi_luong']} giây"
                                )
                        else:
                            st.info(
                                "Chưa phát hiện giai đoạn khụy hoặc duỗi gối liên tục."
                            )                            
                    # Nhận xét độ rộng chân và khuỵu gối
                    st.markdown("#### 📌 Nhận xét các dấu hiệu tư thế")

                    stance_assessment = ready.get(
                        "danh_gia_do_rong_chan",
                        "Chưa xác định"
                    )

                    knee_assessment = ready.get(
                        "danh_gia_khuỵu_goi",
                        "Chưa xác định"
                    )

                    st.write(f"• **Độ rộng chân:** {stance_assessment}")
                    st.write(f"• **Đầu gối:** {knee_assessment}")
                    # Nhận xét quá trình khụy, giữ thấp và duỗi gối
                    knee_intervals = item.get(
                        "knee_phase_intervals",
                        []
                    )

                    bending_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang khụy gối"
                    )

                    holding_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang giữ tư thế thấp"
                    )

                    extending_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang duỗi gối"
                    )

                    st.markdown("**📊 Phân tích chuyển động gối:**")

                    st.write(
                        f"• Số giai đoạn khụy gối: {bending_count}"
                    )

                    st.write(
                        f"• Số giai đoạn giữ tư thế thấp: {holding_count}"
                    )

                    st.write(
                        f"• Số giai đoạn duỗi gối: {extending_count}"
                    )
                    bending_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in knee_intervals
                        if x.get("giai_doan") == "Đang khụy gối"
                    )

                    holding_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in knee_intervals
                        if x.get("giai_doan") == "Đang giữ tư thế thấp"
                    )

                    extending_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in knee_intervals
                        if x.get("giai_doan") == "Đang duỗi gối"
                    )

                    st.write(
                        f"• Tổng thời gian khụy gối: {bending_duration:.2f} giây"
                    )

                    st.write(
                        f"• Tổng thời gian giữ tư thế thấp: {holding_duration:.2f} giây"
                    )

                    st.write(
                        f"• Tổng thời gian duỗi gối: {extending_duration:.2f} giây"
                    )
                    st.caption(
                        "Các giai đoạn được nhận diện dựa trên sự thay đổi "
                        "góc gối trong video 2D. Ngưỡng phân loại là quy tắc "
                        "thử nghiệm của chương trình, không phải tiêu chuẩn "
                        "chấm điểm của giáo viên. Thời lượng được tính theo "
                        "khoảng bắt đầu và kết thúc của các giai đoạn đã gộp."
                    )                    
                    # Nhận xét xu hướng chuyển động gối
                    if (
                        bending_count > 0
                        and holding_count > 0
                        and extending_count > 0
                    ):
                        st.info(
                            "Video ghi nhận đủ ba giai đoạn chuyển động "
                            "của gối: khụy gối, giữ tư thế thấp và duỗi gối. "
                            "Đây là kết quả phân tích chuyển động trên video 2D, "
                            "không đồng nghĩa với việc đã đạt tiêu chí kỹ thuật."
                        )

                    elif bending_count > 0 and holding_count > 0:
                        st.info(
                            "Video ghi nhận giai đoạn khụy gối và giữ "
                            "tư thế thấp. Chưa ghi nhận rõ giai đoạn duỗi gối."
                        )

                    elif bending_count > 0 and extending_count > 0:
                        st.info(
                            "Video ghi nhận xu hướng khụy và duỗi gối. "
                            "Chưa xác định rõ giai đoạn giữ tư thế thấp."
                        )

                    else:
                        st.warning(
                            "Chưa đủ dữ liệu để nhận diện đầy đủ "
                            "quá trình khụy, giữ tư thế thấp và duỗi gối."
                        )
                    # Thống kê các giai đoạn chuyển động hông
                    hip_intervals = item.get(
                        "hip_phase_intervals",
                        []
                    )

                    lowering_count = sum(
                        1 for x in hip_intervals
                        if x.get("giai_doan") == "Hông đang hạ xuống"
                    )

                    stable_hip_count = sum(
                        1 for x in hip_intervals
                        if x.get("giai_doan")
                        == "Vị trí hông tương đối ổn định"
                    )

                    raising_count = sum(
                        1 for x in hip_intervals
                        if x.get("giai_doan") == "Hông đang nâng lên"
                    )

                    lowering_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in hip_intervals
                        if x.get("giai_doan") == "Hông đang hạ xuống"
                    )

                    stable_hip_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in hip_intervals
                        if x.get("giai_doan")
                        == "Vị trí hông tương đối ổn định"
                    )

                    raising_duration = sum(
                        x.get("thoi_luong", 0)
                        for x in hip_intervals
                        if x.get("giai_doan") == "Hông đang nâng lên"
                    )

                    st.markdown("**📊 Phân tích chuyển động hông:**")

                    st.write(
                        f"• Số giai đoạn hông hạ xuống: {lowering_count}"
                    )

                    st.write(
                        f"• Số giai đoạn giữ vị trí hông: {stable_hip_count}"
                    )

                    st.write(
                        f"• Số giai đoạn hông nâng lên: {raising_count}"
                    )

                    st.write(
                        f"• Tổng thời gian hông hạ xuống: "
                        f"{lowering_duration:.2f} giây"
                    )

                    st.write(
                        f"• Tổng thời gian giữ vị trí hông: "
                        f"{stable_hip_duration:.2f} giây"
                    )

                    st.write(
                        f"• Tổng thời gian hông nâng lên: "
                        f"{raising_duration:.2f} giây"
                    )

                    st.caption(
                        "Đây là xu hướng thay đổi vị trí hông trên hình ảnh "
                        "2D, không phải phép đo trực tiếp trọng tâm cơ thể."
                    )
                    # Đối chiếu chuyển động hông và gối
                    st.markdown("**🔄 Đối chiếu chuyển động hông và gối:**")

                    comparison = item.get(
                        "hip_knee_comparison", []
                    )

                    if comparison:
                        for index, phase in enumerate(comparison, 1):
                            st.write(
                                f"**Giai đoạn {index}: "
                                f"{phase['bat_dau']:.2f} – "
                                f"{phase['ket_thuc']:.2f} giây**"
                            )

                            st.write(
                                f"• Chuyển động hông: "
                                f"{phase['giai_doan_hong']}"
                            )

                            st.write(
                                f"• Chuyển động gối: "
                                f"{phase['giai_doan_goi']}"
                            )

                            st.write(
                                f"• Thời gian trùng nhau: "
                                f"{phase['thoi_luong']:.2f} giây"
                            )

                            st.info(phase["nhan_xet"])

                    else:
                        st.warning(
                            "Chưa ghi nhận khoảng thời gian trùng nhau "
                            "giữa các giai đoạn chuyển động hông và gối."
                        )

                    # Tổng kết đối chiếu chuyển động hông và gối
                    hip_knee_summary = item.get(
                        "hip_knee_summary", {}
                    )

                    st.markdown("**📋 Tổng kết đối chiếu:**")

                    st.write(
                        f"• Số giai đoạn có chuyển động trùng khớp "
                        f"theo quy tắc: "
                        f"{hip_knee_summary.get('so_giai_doan_tuong_ung', 0)}"
                    )

                    st.write(
                        f"• Số giai đoạn chưa trùng khớp "
                        f"theo quy tắc: "
                        f"{hip_knee_summary.get('so_giai_doan_chua_tuong_ung', 0)}"
                    )                    
                    st.caption(
                        "Kết quả thể hiện sự trùng khớp về thời gian "
                        "giữa hai chuyển động, không khẳng định trực tiếp "
                        "học sinh thực hiện đúng kỹ thuật."
                    )
                    # Hiển thị tổng hợp chuyển động hông
                    hip_phase_summary = item.get(
                        "hip_phase_summary", {}
                    )

                    # Lấy dữ liệu video thầy làm mẫu tham chiếu
                    reference_summary = st.session_state.get(
                        "reference_summary"
                    )

                    reference_item = None
                    reference_ready = {}

                    if reference_summary:
                        reference_item = next(
                            iter(reference_summary.values()),
                            None
                        )
                    st.text(
                        "🔍 Các trường dữ liệu tham chiếu: "
                        + str(list(reference_item.keys()))
                        if reference_item
                        else "Không có dữ liệu tham chiếu"
                    )

                    st.text(
                        "🔍 Dữ liệu ready_summary: "
                        + str(
                            reference_item.get("ready_summary")
                        )
                        if reference_item
                        else "Không có dữ liệu"
                    )            

                    if reference_item:
                        reference_ready = reference_item.get(
                            "ready_summary",
                            {}
                        )

                    # Lấy hướng quay của học sinh và video thầy
                    student_direction = ready.get("goc_quay")
                    teacher_direction = reference_ready.get(
                        "goc_quay"
                    )

                    st.markdown("**🎥 Dữ liệu video mẫu của thầy:**")

                    if reference_item and reference_ready:
                        st.write(
                            f"• Hướng quay video thầy: "
                            f"{teacher_direction or 'Không xác định'}"
                        )
                        st.write(
                            f"• Hướng quay video học sinh: "
                            f"{student_direction or 'Không xác định'}"
                        )
                    else:
                        st.warning(
                            "Chưa có dữ liệu tư thế tham chiếu của thầy. "
                            "Em cần phân tích video thầy trước."
                        )
                    # Tổng hợp và kết luận phân tích tiêu chí 1
                    st.markdown("**📋 Kết luận phân tích tiêu chí 1:**")

                    goc_quay_summary = ready.get("goc_quay")

                stance_ratio_summary = ready.get(
                    "do_rong_chan_so_voi_vai"
                )
                st.text(
                    f"Kiểm tra số đo chân học sinh: {stance_ratio_summary}"
                )
                # Lấy số đo độ rộng chân của video thầy
                teacher_stance_ratio = reference_ready.get(
                    "do_rong_chan_so_voi_vai"
                )

                # Kiểm tra khả năng đối chiếu theo hướng quay
                if (
                    student_direction is not None
                    and teacher_direction is not None
                    and student_direction == teacher_direction
                ):
                    stance_quality_summary = "Có thể đối chiếu"
                else:
                    stance_quality_summary = "Không thể đối chiếu"
                knee_angle_summary = ready.get(
                    "goc_goi_trung_binh"
                )

                torso_lean_summary = ready.get(
                    "do_nghieng_than_trong_hinh"
                )

                hip_position_summary = ready.get(
                    "vi_tri_hong_tuong_doi"
                )

                # Hiển thị các thông số đã đo
                if stance_ratio_summary is not None:
                    if isinstance(teacher_stance_ratio, (int, float)):
                        st.write(
                            f"• Tỉ lệ độ rộng chân của thầy: "
                            f"{teacher_stance_ratio}"
                        )
                    else:
                        st.warning(
                            "Video thầy chưa có số đo độ rộng chân."
                        )

                    st.write(
                        f"• Tỉ lệ độ rộng chân so với vai: "
                        f"{stance_ratio_summary}"
                    )

                    if stance_quality_summary == "Có thể đối chiếu":
                        st.info(
                            "Hai video có cùng hướng quay. "
                            "Có thể đặt hai số đo cạnh nhau để tham khảo, "
                            "nhưng góc quay 2D vẫn có thể gây sai lệch."
                        )
                    else:
                        st.warning(
                            "Hai video khác hướng quay hoặc chưa xác định "
                            "được hướng quay. Không nên đối chiếu trực tiếp."
                        )

                else:
                    st.write(
                        "• Độ rộng chân: Chưa đủ dữ liệu đo"
                    )
                if knee_angle_summary is not None:
                    st.write(
                        f"• Góc gối trung bình: "
                        f"{knee_angle_summary}°"
                    )
                else:
                    st.write("• Góc gối: Chưa đủ dữ liệu đo")

                if torso_lean_summary is not None:
                    st.write(
                        f"• Độ lệch thân trên hình chiếu 2D: "
                        f"{torso_lean_summary}°"
                    )

                if hip_position_summary is not None:
                    st.write(
                        f"• Vị trí hông tương đối trên hình 2D: "
                        f"{hip_position_summary}"
                    )
                    # ĐÁNH GIÁ 5 NỘI DUNG TIÊU CHÍ 1
                    st.markdown("#### 📋 Đánh giá 5 nội dung tiêu chí 1")

                    movement_summary = item.get(
                        "movement_summary", {}
                    )

                    danh_gia_tieu_chi_1 = []

                    # 1. Độ rộng chân
                    st.markdown("**1. Hai chân rộng bằng hoặc hơn vai**")

                    if (
                        stance_ratio_summary is None
                        or not isinstance(
                            teacher_stance_ratio, (int, float)
                        )
                    ):
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Không có đủ số đo "
                            "độ rộng chân của học sinh và video thầy."
                        )

                    elif stance_quality_summary == "Có thể đối chiếu":
                        difference = round(
                            stance_ratio_summary - teacher_stance_ratio,
                            3
                        )

                        st.write(
                            f"• Video thầy: {teacher_stance_ratio}"
                        )
                        st.write(
                            f"• Video học sinh: {stance_ratio_summary}"
                        )
                        st.write(
                            f"• Chênh lệch so với video thầy: "
                            f"{difference}"
                        )

                        st.info(
                            "Hai video có cùng hướng quay. "
                            "Số đo học sinh thấp hơn số đo video thầy."
                            if difference < 0
                            else
                            "Hai video có cùng hướng quay. "
                            "Số đo học sinh bằng hoặc cao hơn số đo video thầy."
                            if difference >= 0
                            else ""
                        )

                        st.caption(
                            "Đây là đối chiếu số đo hình chiếu 2D, "
                            "không phải kết luận đạt hoặc chưa đạt. "
                            "Cần xem xét thêm tư thế thực tế trong video."
                        )

                    else:
                        st.warning(
                            "CHƯA ĐỦ CƠ SỞ ĐỐI CHIẾU: "
                            "Hai video khác hướng quay hoặc chưa xác định "
                            "được hướng quay."
                        )

                    danh_gia_tieu_chi_1.append(
                        "CHƯA ĐỦ DỮ LIỆU"
                    )
                    # 2. Khụy gối
                    st.markdown("**2. Hai gối khụy xuống hợp lý**")

                    knee_intervals = item.get(
                        "knee_phase_intervals", []
                    )

                    bending_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang khụy gối"
                    )

                    holding_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang giữ tư thế thấp"
                    )

                    extending_count = sum(
                        1 for x in knee_intervals
                        if x.get("giai_doan") == "Đang duỗi gối"
                    )

                    knee_series = item.get(
                        "knee_angle_series", []
                    )

                    valid_knee_angles = [
                        x.get("goc_goi_trung_binh")
                        for x in knee_series
                        if isinstance(
                            x.get("goc_goi_trung_binh"),
                            (int, float)
                        )
                    ]
                    if valid_knee_angles:
                        minimum_knee_angle = round(
                            min(valid_knee_angles), 2
                        )

                        maximum_knee_angle = round(
                            max(valid_knee_angles), 2
                        )

                        knee_angle_range = round(
                            maximum_knee_angle - minimum_knee_angle, 2
                        )

                        st.write(
                            f"• Góc gối nhỏ nhất: "
                            f"{minimum_knee_angle}°"
                        )

                        st.write(
                            f"• Góc gối lớn nhất: "
                            f"{maximum_knee_angle}°"
                        )

                        st.write(
                            f"• Khoảng biến thiên góc gối: "
                            f"{knee_angle_range}°"
                        )

                    else:
                        st.warning(
                            "Chưa có chuỗi dữ liệu góc gối "
                            "để xác định giá trị nhỏ nhất và lớn nhất."
                        )

                    if (
                        knee_angle_summary is not None
                        and bending_count > 0
                        and holding_count > 0
                    ):
                        st.info(
                            "ĐÃ GHI NHẬN: Có "
                            f"{bending_count} giai đoạn khụy gối, "
                            f"{holding_count} giai đoạn giữ thấp và "
                            f"{extending_count} giai đoạn duỗi gối. "
                            f"Góc gối trung bình: {knee_angle_summary}°. "
                            "Các số đo hỗ trợ theo dõi diễn biến chuyển động. "
                            "Cần quan sát trực tiếp để xác nhận "
                            "mức độ khụy gối có hợp lý hay không."
                        )
                    else:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Chưa ghi nhận đầy đủ "
                            "diễn biến khụy và giữ tư thế thấp."
                        )

                    danh_gia_tieu_chi_1.append(
                        "CHƯA ĐỦ DỮ LIỆU"
                    )

                    # 3. Hạ thấp trọng tâm
                    st.markdown("**3. Hạ thấp trọng tâm cơ thể**")

                    hip_intervals = item.get(
                        "hip_phase_intervals", []
                    )

                    hip_lowering_count = sum(
                        1 for x in hip_intervals
                        if x.get("giai_doan") == "Hông đang hạ xuống"
                    )

                    if hip_position_summary is not None:
                        st.info(
                            "ĐÃ GHI NHẬN vị trí hông trên hình 2D là "
                            f"{hip_position_summary}, với "
                            f"{hip_lowering_count} giai đoạn hông hạ xuống. "
                            "Dữ liệu này hỗ trợ quan sát chuyển động hông, "
                            "chưa xác định trực tiếp trọng tâm cơ thể."
                        )
                    else:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Không có số đo vị trí hông."
                        )

                    danh_gia_tieu_chi_1.append(
                        "CHƯA ĐỦ DỮ LIỆU"
                    )

                    # 4. Thân hơi ngả về trước
                    st.markdown("**4. Thân người hơi ngả về trước**")

                    if torso_lean_summary is not None:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Độ lệch vai và hông "
                            f"trên ảnh 2D là {torso_lean_summary}°. "
                            "Thông số này chưa xác định được hướng "
                            "ngả trước của thân người."
                        )
                    else:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Thiếu số đo thân người."
                        )

                    danh_gia_tieu_chi_1.append(
                        "CHƯA ĐỦ DỮ LIỆU"
                    )

                    # 5. Di chuyển đến vị trí bóng rơi
                    st.markdown("**5. Di chuyển đến vị trí bóng rơi**")

                    movement_count = movement_summary.get(
                        "so_lan_do", 0
                    )

                    if movement_count > 0:
                        st.info(
                            f"ĐÃ GHI NHẬN {movement_count} lần đo "
                            "dịch chuyển cơ thể. Tuy nhiên, hệ thống "
                            "chưa nhận diện vị trí bóng nên chưa thể "
                            "xác định người chơi có di chuyển đến điểm "
                            "rơi bóng hay không."
                        )
                    else:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU: Chưa ghi nhận "
                            "dịch chuyển cơ thể."
                        )

                    danh_gia_tieu_chi_1.append(
                        "CHƯA ĐỦ DỮ LIỆU"
                    )

                    # KẾT LUẬN CHUNG
                    st.markdown("#### 🎯 Kết luận chung tiêu chí 1")

                    if all(
                        x == "ĐẠT"
                        for x in danh_gia_tieu_chi_1
                    ):
                        st.success("ĐẠT TIÊU CHÍ 1")

                    elif any(
                        x == "CHƯA ĐẠT"
                        for x in danh_gia_tieu_chi_1
                    ):
                        st.error(
                            "CHƯA ĐẠT TIÊU CHÍ 1: "
                            "Có ít nhất một nội dung chưa đáp ứng."
                        )

                    else:
                        st.warning(
                            "CHƯA ĐỦ DỮ LIỆU KẾT LUẬN TIÊU CHÍ 1. "
                            "Một số nội dung cần được quan sát trực tiếp "
                            "hoặc bổ sung khả năng nhận diện."
                        )

                    st.caption(
                        "Kết quả đánh giá dựa trên dữ liệu video 2D "
                        "và các quy tắc phân tích của chương trình. "
                        "Những nội dung chưa đủ bằng chứng không được "
                        "tự động kết luận đạt hoặc chưa đạt. Hướng quay: "
                        f"{goc_quay_summary or 'Không xác định'}."
                    )


                # Phân tích và đánh giá tư thế chuẩn bị
                st.markdown("### 🤖 Phân tích và đánh giá")

                comments = []
                left_knee = ready.get("goc_goi_trai")
                right_knee = ready.get("goc_goi_phai")
                stance = ready.get("do_rong_chan_so_voi_vai")
                torso = ready.get("do_nghieng_than_trong_hinh")
                knee_diff = ready.get("chenh_lech_goc_goi")

                confidence = item.get("ti_le_nhan_dien", 0)

                if confidence >= 70:
                    st.success(
                        f"Tỉ lệ nhận diện khung xương: {confidence}%. "
                        "Dữ liệu đáp ứng mức lọc thử nghiệm "
                        "để tiến hành đo các thông số."
                    )

                elif confidence >= 40:
                    st.warning(
                        f"Tỉ lệ nhận diện khung xương: {confidence}%. "
                        "Dữ liệu còn hạn chế, các phép đo "
                        "cần được xem xét thận trọng."
                    )

                else:
                    st.error(
                        f"Tỉ lệ nhận diện khung xương: {confidence}%. "
                        "Dữ liệu chưa đáp ứng mức lọc thử nghiệm "
                        "để tiến hành phân tích."
                    )
                if confidence >= 40:

                    if left_knee is not None and right_knee is not None:
                        comments.append(
                            f"Hai góc gối đo được lần lượt là "
                            f"{left_knee}° và {right_knee}°. "
                            "Đây là số đo góc khớp gối trên hình chiếu 2D, "
                            "chỉ hỗ trợ quan sát tư thế, "
                            "không phải ngưỡng chấm điểm của giáo viên."
                        )
                    if knee_diff is not None:
                        comments.append(
                            f"Độ chênh lệch góc hai gối là {knee_diff}°."
                        )

                    if stance is not None:
                        comments.append(
                            f"Tỉ lệ độ rộng chân so với vai đo được là "
                            f"{stance}. Đây là số đo trên hình chiếu 2D, "
                            "cần xem xét ảnh hưởng của góc quay camera "
                            "và quan sát trực tiếp trước khi đánh giá "
                            "theo tiêu chí của giáo viên."
                        )
                    if torso is not None:
                        comments.append(
                            f"Độ lệch ngang giữa tâm vai và tâm hông "
                            f"trên ảnh 2D là {torso}°. "
                            "Thông số này chỉ phản ánh hình chiếu trên ảnh, "
                            "không xác định được thân người nghiêng về phía trước."
                        )

                    if comments:
                        for comment in comments:
                            st.write("• " + comment)
                    else:
                        st.info("Chưa có thông số phù hợp để phân tích.")

                else:
                    st.info(
                        "Hãy thử video có góc quay rõ hơn "
                        "để cải thiện khả năng nhận diện."
                    )

                st.caption(
                    "Ngưỡng 70% và 40% là mức lọc dữ liệu thử nghiệm, "
                    "không phải tiêu chuẩn chấm điểm kỹ thuật. "
                    "Các giai đoạn khụy gối, giữ tư thế thấp và duỗi gối "
                    "được nhận diện dựa trên sự thay đổi góc gối theo thời gian, "
                    "chỉ phản ánh xu hướng chuyển động trên video 2D. "
                    "Các phép đo không thay thế việc quan sát trực tiếp "
                    "theo tiêu chí của giáo viên."
                )
                st.warning(
                    "Chưa thể tự động kết luận toàn bộ tiêu chí 1: "
                    "hệ thống chưa xác định được hướng nhìn của mắt, "
                    "vị trí bóng và việc di chuyển đúng đến điểm rơi bóng."
                )
                # Thống kê di chuyển của người chơi
                st.markdown("#### 🏃 Di chuyển của người chơi")

                movement = item.get("movement_summary", {})

                # Thống kê dịch chuyển theo pixel
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Số lần đo dịch chuyển",
                        movement.get("so_lan_do", 0)
                    )

                with col2:
                    average_movement = movement.get("trung_binh_pixel")

                    st.metric(
                        "Dịch chuyển trung bình",
                        f"{average_movement} px"
                        if average_movement is not None
                        else "Chưa đo được"
                    )

                with col3:
                    max_movement = movement.get("lon_nhat_pixel")

                    st.metric(
                        "Dịch chuyển lớn nhất",
                        f"{max_movement} px"
                        if max_movement is not None
                        else "Chưa đo được"
                    )
                median_ratio = movement.get("trung_vi_theo_vai")

                st.metric(
                    "Trung vị dịch chuyển",
                    f"{median_ratio} lần"
                    if median_ratio is not None
                    else "Chưa đo được"
                )                        

                # Thống kê dịch chuyển tương đối theo chiều rộng vai
                st.markdown("**📏 Dịch chuyển tương đối theo chiều rộng vai**")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Số lần đo",
                        movement.get("so_lan_do_theo_vai", 0)
                    )

                with col2:
                    average_ratio = movement.get("trung_binh_theo_vai")

                    st.metric(
                        "Trung bình",
                        f"{average_ratio} lần"
                        if average_ratio is not None
                        else "Chưa đo được"
                    )

                with col3:
                    max_ratio = movement.get("lon_nhat_theo_vai")

                    st.metric(
                        "Lớn nhất",
                        f"{max_ratio} lần"
                        if max_ratio is not None
                        else "Chưa đo được"
                    )
                st.markdown("**🔎 Kiểm tra chất lượng phép đo**")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Số lần đo hợp lệ",
                        movement.get("so_lan_do_theo_vai", 0)
                    )

                with col2:
                    st.metric(
                        "Số lần không có tỉ lệ hợp lệ",
                        movement.get("so_lan_do_bi_loai", 0)
                    )

                with col3:
                    st.metric(
                        "Tỷ lệ hợp lệ",
                        f"{movement.get('ti_le_do_hop_le', 0)}%"
                    ) 
                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Không đủ độ tin cậy vai",
                        movement.get(
                            "so_lan_do_thieu_do_tin_cay_vai", 0
                        )
                    )

                with col2:
                    st.metric(
                        "Chiều rộng vai quá nhỏ",
                        movement.get(
                            "so_lan_do_vai_qua_nho", 0
                        )
                    )                        
                st.caption(
                    "Các số đo thể hiện sự thay đổi vị trí tâm cơ thể "
                    "giữa hai khung hình phân tích liên tiếp. "
                    "Chúng chưa xác định được người chơi có di chuyển "
                    "đúng đến điểm rơi của bóng hay không."
                )
                # Thống kê chuyển động cổ tay trong toàn video
                st.markdown("### 📊 Thống kê chuyển động cổ tay")

                history = item.get("arm_history", [])

                def count_arm_movements(history, key):
                    raises = 0
                    lowers = 0
                    direction = 0
                    threshold = 0.015
                    max_gap = 0.5

                    previous_y = None
                    previous_time = None

                    for item in history:
                        current_y = item.get(key)
                        current_time = item.get("timestamp")

                        if current_y is None or current_time is None:
                            previous_y = None
                            previous_time = None
                            direction = 0
                            continue

                        if (
                            previous_y is not None
                            and previous_time is not None
                        ):
                            time_gap = current_time - previous_time

                            if 0 < time_gap <= max_gap:
                                change = previous_y - current_y

                                if change >= threshold:
                                    new_direction = 1
                                elif change <= -threshold:
                                    new_direction = -1
                                else:
                                    new_direction = direction

                                if new_direction != direction:
                                    if new_direction == 1:
                                        raises += 1
                                    elif new_direction == -1:
                                        lowers += 1

                                    direction = new_direction
                            else:
                                direction = 0

                        previous_y = current_y
                        previous_time = current_time

                    return raises, lowers
                # Thống kê riêng từng cổ tay
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**✋ Cổ tay trái**")

                    raises, lowers = count_arm_movements(
                        history, "left_y"
                    )

                    st.metric("Số lần nâng lên", raises)
                    st.metric("Số lần hạ xuống", lowers)

                with col2:
                    st.markdown("**✋ Cổ tay phải**")

                    raises, lowers = count_arm_movements(
                        history, "right_y"
                    )

                    st.metric("Số lần nâng lên", raises)
                    st.metric("Số lần hạ xuống", lowers)

                # Lọc dữ liệu riêng từng cổ tay
                left_history = [
                    x for x in history
                    if x.get("left_y") is not None
                ]

                right_history = [
                    x for x in history
                    if x.get("right_y") is not None
                ]

                # Biểu đồ chuyển động hai cổ tay theo thời gian
                if left_history or right_history:
                    st.markdown("### 📈 Biểu đồ chuyển động cổ tay")

                    chart_data = {
                        "Thời gian (giây)": [
                            x["timestamp"] for x in history
                        ],
                        "Cổ tay trái": [
                            x.get("left_y") for x in history
                        ],
                        "Cổ tay phải": [
                            x.get("right_y") for x in history
                        ]
                    }

                    # Vẽ biểu đồ SVG, không sử dụng pyarrow
                    valid_points = [
                        x for x in history
                        if isinstance(x.get("timestamp"), (int, float))
                    ]

                    if len(valid_points) >= 2:
                        width_svg = 800
                        height_svg = 320
                        margin = 45

                        times = [
                            x["timestamp"] for x in valid_points
                        ]

                        values = [
                            x[key]
                            for x in valid_points
                            for key in ["left_y", "right_y"]
                            if isinstance(x.get(key), (int, float))
                        ]

                        if values:
                            min_time = min(times)
                            max_time = max(times)
                            min_y = min(values)
                            max_y = max(values)

                            if max_time == min_time:
                                max_time += 1

                            if max_y == min_y:
                                max_y += 0.01

                            def make_svg_points(key):
                                points = []

                                for x in valid_points:
                                    value = x.get(key)

                                    if not isinstance(value, (int, float)):
                                        continue

                                    px = margin + (
                                        (x["timestamp"] - min_time)
                                        / (max_time - min_time)
                                    ) * (width_svg - 2 * margin)

                                    py = margin + (
                                        (value - min_y)
                                        / (max_y - min_y)
                                    ) * (height_svg - 2 * margin)

                                    points.append(
                                        f"{px:.1f},{py:.1f}"
                                    )

                                return " ".join(points)

                            left_points = make_svg_points("left_y")
                            right_points = make_svg_points("right_y")

                            svg = f"""
                            <svg viewBox="0 0 {width_svg} {height_svg}"
                                 width="100%"
                                 height="{height_svg}"
                                 xmlns="http://www.w3.org/2000/svg">
                                <rect width="100%" height="100%"
                                      fill="white"/>

                                <line x1="{margin}" y1="{margin}"
                                      x2="{margin}"
                                      y2="{height_svg-margin}"
                                      stroke="black"/>

                                <line x1="{margin}"
                                      y1="{height_svg-margin}"
                                      x2="{width_svg-margin}"
                                      y2="{height_svg-margin}"
                                      stroke="black"/>

                                <polyline points="{left_points}"
                                    fill="none"
                                    stroke="#2196F3"
                                    stroke-width="2.5"/>

                                <polyline points="{right_points}"
                                    fill="none"
                                    stroke="#E67E22"
                                    stroke-width="2.5"/>

                                <text x="{width_svg/2}" y="305"
                                      text-anchor="middle"
                                      font-size="13">
                                    Thời gian (giây)
                                </text>

                                <text x="15" y="{height_svg/2}"
                                      transform="rotate(-90 15 {height_svg/2})"
                                      text-anchor="middle"
                                      font-size="13">
                                    Tọa độ Y
                                </text>

                                <text x="{width_svg-220}" y="20"
                                      fill="#2196F3" font-size="13">
                                    ━ Cổ tay trái
                                </text>

                                <text x="{width_svg-100}" y="20"
                                      fill="#E67E22" font-size="13">
                                    ━ Cổ tay phải
                                </text>
                            </svg>
                            """
                            st.components.v1.html(
                                svg,
                                height=height_svg,
                                scrolling=False
                            )
                    st.caption(
                        "Biểu đồ thể hiện sự thay đổi tọa độ cổ tay "
                        "theo thời gian. Hai đường biểu diễn hai tay riêng biệt. "
                        "Tọa độ Y tăng theo hướng xuống dưới."
                    )

                else:
                    st.info("Chưa đủ dữ liệu để vẽ biểu đồ.")
