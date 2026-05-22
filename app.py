import os
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"   # doit être avant tout import mediapipe/dlib

import cv2
import threading
import time
import face_recognition

from flask import Flask, render_template, Response, jsonify, request
from database import (
    init_db, add_person, get_all_persons, delete_person,
    get_today_attendance, get_all_attendance, get_persons_count
)
from video_processor import VideoProcessor, _inference_lock

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Camera & processor singleton
# ---------------------------------------------------------------------------

_camera = None
_camera_lock = threading.Lock()
_processor = None

_raw_frame = None          # Latest captured frame (unprocessed)
_att_frame = None          # Annotated attendance frame
_cnt_frame = None          # Annotated counter frame
_cnt_count = 0             # Latest people count
_frame_lock = threading.Lock()


def _open_camera():
    global _camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    _camera = cap
    return cap


def _camera_thread():
    global _raw_frame, _att_frame, _cnt_frame, _cnt_count

    print("[Camera] Ouverture de la caméra...")
    with _camera_lock:
        cam = _open_camera()

    for _ in range(50):
        if cam.isOpened():
            break
        time.sleep(0.1)

    if not cam.isOpened():
        print("[Camera] ERREUR: impossible d'ouvrir la caméra.")
        print("[Camera] → Vérifiez Réglages Système > Confidentialité > Caméra")
        print("[Camera] → Accordez l'accès à Terminal puis relancez.")
        return

    print("[Camera] Caméra ouverte.")

    while True:
        try:
            ret, frame = cam.read()
            if not ret:
                time.sleep(0.1)
                continue

            with _frame_lock:
                _raw_frame = frame.copy()

            att = _processor.process_attendance(frame.copy())
            cnt, count = _processor.process_counter(frame.copy())

            with _frame_lock:
                _att_frame = att
                _cnt_frame = cnt
                _cnt_count = count

        except Exception as e:
            print(f"[Camera] Erreur traitement frame: {e}")
            import traceback; traceback.print_exc()

        time.sleep(0.033)


# ---------------------------------------------------------------------------
# MJPEG stream generator
# ---------------------------------------------------------------------------

def _stream(mode: str):
    while True:
        with _frame_lock:
            if mode == 'attendance':
                frame = _att_frame
            else:
                frame = _cnt_frame

        if frame is None:
            time.sleep(0.05)
            continue

        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                buf.tobytes() +
                b'\r\n'
            )
        time.sleep(0.033)


# ---------------------------------------------------------------------------
# Routes – pages
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/register')
def register_page():
    persons = get_all_persons()
    return render_template('register.html', persons=persons)


@app.route('/attendance')
def attendance_page():
    records = get_today_attendance()
    all_records = get_all_attendance()
    return render_template('attendance.html', records=records, all_records=all_records)


@app.route('/counter')
def counter_page():
    return render_template('counter.html')


# ---------------------------------------------------------------------------
# Routes – video streams
# ---------------------------------------------------------------------------

@app.route('/video/attendance')
def video_attendance():
    return Response(
        _stream('attendance'),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/video/counter')
def video_counter():
    return Response(
        _stream('counter'),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# Re-use the attendance stream for the register page (shows live face detection)
@app.route('/video/register')
def video_register():
    return Response(
        _stream('attendance'),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------------------------------------------------------------------------
# Routes – API
# ---------------------------------------------------------------------------

@app.route('/api/register', methods=['POST'])
def api_register():
    name = (request.json or {}).get('name', '').strip()
    if not name:
        return jsonify({'success': False, 'message': 'Le nom est requis.'}), 400

    # Attendre jusqu'à 4 secondes que la caméra produise un frame
    frame = None
    for _ in range(40):
        with _frame_lock:
            if _raw_frame is not None:
                frame = _raw_frame.copy()
                break
        time.sleep(0.1)

    if frame is None:
        return jsonify({
            'success': False,
            'message': 'Caméra non disponible. Vérifiez les permissions caméra sur macOS.'
        }), 503

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with _inference_lock:
        locations = face_recognition.face_locations(rgb)

    if len(locations) == 0:
        return jsonify({
            'success': False,
            'message': 'Aucun visage détecté. Positionnez-vous face à la caméra.'
        })
    if len(locations) > 1:
        return jsonify({
            'success': False,
            'message': f'{len(locations)} visages détectés. Un seul visage à la fois.'
        })

    with _inference_lock:
        encoding = face_recognition.face_encodings(rgb, locations)[0]
    pid = add_person(name, encoding)
    _processor.reload_faces()

    return jsonify({
        'success': True,
        'message': f'✓ {name} enregistré(e) avec succès !',
        'id': pid
    })


@app.route('/api/persons', methods=['GET'])
def api_persons():
    return jsonify(get_all_persons())


@app.route('/api/persons/<int:pid>', methods=['DELETE'])
def api_delete_person(pid):
    delete_person(pid)
    _processor.reload_faces()
    return jsonify({'success': True})


@app.route('/api/attendance')
def api_attendance():
    return jsonify(get_today_attendance())


@app.route('/api/count')
def api_count():
    with _frame_lock:
        count = _cnt_count
    return jsonify({'count': count})


@app.route('/api/stats')
def api_stats():
    return jsonify({
        'total_persons': get_persons_count(),
        'present_today': len(get_today_attendance()),
    })


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    init_db()
    _processor = VideoProcessor()

    cam_thread = threading.Thread(target=_camera_thread, daemon=True)
    cam_thread.start()

    print("\n" + "="*50)
    print("  Système de Pointage – ESP")
    print("  http://localhost:5000")
    print("="*50 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
