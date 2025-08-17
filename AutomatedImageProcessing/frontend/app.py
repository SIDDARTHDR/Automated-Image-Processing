from flask import Flask, render_template, Response, request, jsonify
import cv2
import threading
import socket
import webbrowser
import sys

# Include face recognition logic from backend
sys.path.append('../backend')
from face_recognition import process_frame_for_recognition  # ✅ Correct import

app = Flask(__name__)
camera = None
streaming = False
lock = threading.Lock()

user_details = {}

def generate_frames():
    global camera, streaming, user_details
    camera = cv2.VideoCapture(0)

    while streaming:
        success, frame = camera.read()
        if not success:
            break

        frame, recognized_details = process_frame_for_recognition(frame)  # ✅ Correct
        user_details = recognized_details  # ✅ Save recognized user details globally

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    camera.release()


#def generate_frames():
#    global camera, streaming
#    camera = cv2.VideoCapture(0)#
#
#    while streaming:
#        success, frame = camera.read()
#        if not success:
#            break
#
#        frame, user_details = process_frame_for_recognition(frame)  # Get frame and user details
#
#        ret, buffer = cv2.imencode('.jpg', frame)
#        frame = buffer.tobytes()
#
#        # Send user info to the frontend as well (using user_details)
#       yield (b'--frame\r\n'
#              b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
#
#        if user_details:
#            # Optionally, you could send the user details in some other manner like websockets
#            # or save them in a session and access from the frontend.
#            pass
#
#    camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start', methods=['POST'])
def start_camera():
    global streaming
    with lock:
        streaming = True
    return '', 204

@app.route('/stop', methods=['POST'])
def stop_camera():
    global streaming
    with lock:
        streaming = False
    return '', 204

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/recognized_user', methods=['GET'])
def recognized_user():
    """Route to return the most recent recognized user info"""
    global user_details
    if user_details:
        return jsonify(user_details)  # Send recognized user info as JSON
    return jsonify({'error': 'No user recognized'}), 404

def get_local_ip():
    """Get the local IP address of this machine."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = "127.0.0.1"
    finally:
        s.close()
    return IP

if __name__ == '__main__':
    host_ip = get_local_ip()
    port = 5000
    url = f"http://{host_ip}:{port}"

    print(f"🚀 Opening browser at {url}")
    webbrowser.open(url)

    app.run(host=host_ip, port=port, debug=False)
