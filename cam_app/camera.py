import json
from datetime import datetime
from pathlib import Path

import cv2

from lip_reader_ai.prediction import VideoCapture
from .AsyncVideoCapture import AsyncVideoCapture

video_directory = 'word_videos/'
video_name = "word"
video_extension = ".mp4"
camera_device_code = 0


class VideoCamera(object):
    def __init__(self):
        self.video = cv2.VideoCapture(camera_device_code)
        self.current_video_frames = []

    def __del__(self):
        video = getattr(self, 'video', None)
        if video is not None:
            video.release()

    def get_frame_with_detection(self):
        check, frame = self.video.read()
        if not check or frame is None:
            return None, None
        success, encoded = cv2.imencode('.jpg', frame)
        if not success:
            return None, None
        self.current_video_frames.append(frame)
        print(len(self.current_video_frames))
        return encoded.tobytes(), frame

    def createVideoSnippet(self):
        now = datetime.now()
        datetime_clicked = now.strftime("%d-%m-%Y_%H-%M-%S")
        print("Video snippet button clicked at time: ", datetime_clicked)

        output_dir = Path(video_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        full_video_name = output_dir / f"{video_name}-{datetime_clicked}{video_extension}"
        copied_frames = self.current_video_frames.copy()
        self.current_video_frames = []

        width = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.video.get(cv2.CAP_PROP_FPS) or 0.0)
        if width <= 0 or height <= 0 or fps <= 0:
            return json.dumps({'error': 'camera stream is not ready'})
        if not copied_frames:
            return json.dumps({'error': 'no frames captured yet'})

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(str(full_video_name), fourcc, fps, (width, height))
        if not video.isOpened():
            return json.dumps({'error': 'failed to open video writer'})
        try:
            for frame in copied_frames:
                if frame is not None:
                    video.write(frame)
        finally:
            video.release()
        print("Video Released at " + str(full_video_name))
        return json.dumps({'videoName': str(full_video_name)})

    def start_rec(self):
        if not self.video.isOpened():
            self.video = cv2.VideoCapture(camera_device_code)
        return json.dumps({"status": "started recording"})

    def stop_rec(self):
        if self.video is not None:
            self.video.release()
        return json.dumps({"status": "stopped recording"})


def generate_frames(camera):
    try:
        while True:
            frame, img = camera.get_frame_with_detection()
            if frame is None:
                break
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
    except Exception as e:
        print(e)
    finally:
        print("Reached finally, detection stopped")
        cv2.destroyAllWindows()
