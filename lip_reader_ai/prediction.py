import json
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import face_alignment
import numpy as np
import torch
import uuid
from torchvision.transforms.functional import to_tensor
from django.http import HttpResponse

from lip_reader_core import resolve_video_path, safe_resolve_child

from .lipreading.model import Lipreading
from .preprocessing.transform import cut_patch, warp_img

AI_ROOT = Path(__file__).resolve().parent
REPO_ROOT = AI_ROOT.parent
STD_SIZE = (256, 256)
STABLE_PNTS_IDS = [33, 36, 39, 42, 45]
START_IDX = 48
STOP_IDX = 68
CROP_WIDTH = CROP_HEIGHT = 96
debug = True

@contextmanager
def VideoCapture(*args, **kwargs):
    cap = cv2.VideoCapture(*args, **kwargs)
    try:
        yield cap
    finally:
        cap.release()


# parse config and return LipReading Object
def load_model(config_path: Path, numClasses):
    with config_path.open() as fp:
        tcn_options = {}
        densetcn_options = {}

        config = json.load(fp)
        if config['tcn_type'] == 'shallow':
            tcn_options = {
                'num_layers': config['tcn_num_layers'],
                'kernel_size': config['tcn_kernel_size'],
                'dropout': config['tcn_dropout'],
                'dwpw': config['tcn_dwpw'],
                'width_mult': config['tcn_width_mult'],
            }

        elif config['tcn_type'] == 'dense':
            densetcn_options = {
                'block_config' : config['densetcn_block_config'],
                'growth_rate_set': config['densetcn_growth_rate_set'],
                'reduced_size': config['densetcn_reduced_size'],
                'kernel_size_set': config['densetcn_kernel_size_set'],
                'dilation_size_set': config['densetcn_dilation_size_set'],
                'dropout': config['densetcn_dropout'],
                'squeeze_excitation': config['densetcn_se']
            }
        
        else:
            raise NotImplementedError

    return Lipreading(
        num_classes=int(numClasses),
        tcn_options=tcn_options,
        densetcn_options=densetcn_options,
        backbone_type=config['backbone_type'],
        relu_type=config['relu_type'],
        width_mult=config['width_mult'],
        extract_feats=False,
    )


def visualize_probs(vocab, probs, col_width=4, col_height=300):
    num_classes = len(probs)
    out = np.zeros((col_height, num_classes * col_width + (num_classes - 1), 3), dtype=np.uint8)
    for i, p in enumerate(probs):
        x = (col_width + 1) * i
        cv2.rectangle(out, (x, 0), (x + col_width - 1, round(p * col_height)), (255, 255, 255), 1)
    top = np.argmax(probs)
    print(f'Prediction: {vocab[top]}')
    print(f'Confidence: {probs[top]:.3f}')
    cv2.putText(out, f'Prediction: {vocab[top]}', (10, out.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, fontScale=.5,color=(255, 255, 255))
    cv2.putText(out, f'Confidence: {probs[top]:.3f}', (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, fontScale=.5,color=(255, 255, 255))
    return out


def getPrediction(response, puType, numClasses, modelPath, configPath, wordListPath, videoPath):
    def error(message, status=400):
        return HttpResponse(
            json.dumps({'error': message}),
            status=status,
            content_type='application/json',
        )

    try:
        if int(puType) not in (0, 1):
            return error('puType must be 0 (cpu) or 1 (cuda)')
        if int(numClasses) < 1:
            return error('numClasses must be positive')
        fullWordListPath = safe_resolve_child(AI_ROOT / 'labels', wordListPath)
        fullConfigPath = safe_resolve_child(AI_ROOT / 'configs', configPath)
        fullModelPath = safe_resolve_child(AI_ROOT / 'models', modelPath)
        resolved_video = resolve_video_path(videoPath, base_dir=REPO_ROOT)
    except ValueError as exc:
        return error(str(exc))

    for label, asset in (
        ('word list', fullWordListPath),
        ('config', fullConfigPath),
        ('model', fullModelPath),
        ('video', resolved_video),
    ):
        if not asset.is_file():
            return error(f'{label} not found', status=404)

    current_uuid = str(uuid.uuid4())
    result_path = REPO_ROOT / 'result_images' / current_uuid
    result_path.mkdir(parents=True, exist_ok=True)

    configPath = fullConfigPath
    modelPath = fullModelPath
    deviceType = 'cpu' if int(puType) == 0 else 'cuda'
    print(deviceType)

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, device=deviceType)
    model = load_model(configPath, numClasses)
    model.load_state_dict(torch.load(modelPath, map_location=deviceType)['model_state_dict'])
    model = model.to(deviceType)

    # load face landmarks
    mean_face_landmarks = np.load(AI_ROOT / 'landmarks/words_mean_face.npy')

    with fullWordListPath.open() as fp:
        vocab = [line.strip() for line in fp if line.strip()]
    if not vocab:
        return error('word list is empty')

    with VideoCapture(str(resolved_video)) as cap:
        occurrences = {}
        highest_confidence = {}
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if length <= 0:
            return error('video has no decodable frames')
        queueLength = length
        queue = deque(maxlen=queueLength)
        print("Length of video: ", length)
        counter = 0

        while True:
            ret, image_np = cap.read()
            if not ret:
                break
            image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

            all_landmarks = fa.get_landmarks(image_np)
            if all_landmarks:
                landmarks = all_landmarks[0]

                # BEGIN PROCESSING
                trans_frame, trans = warp_img(landmarks[STABLE_PNTS_IDS, :], mean_face_landmarks[STABLE_PNTS_IDS, :], image_np, STD_SIZE)
                trans_landmarks = trans(landmarks)
                patch = cut_patch(trans_frame, trans_landmarks[START_IDX:STOP_IDX], CROP_HEIGHT // 2, CROP_WIDTH // 2)

                if debug == True:
                    counter = counter + 1
                    current_path = str(result_path / f'{counter}.png')
                    print('File Written to ' + current_path if cv2.imwrite(current_path, patch) else 'Could not write file ' + current_path)

                patch_torch = to_tensor(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)).to(deviceType)
                queue.append(patch_torch)

                print(len(queue))
                if len(queue) >= queueLength:
                    with torch.no_grad():
                        model_input = torch.stack(list(queue), dim=1).unsqueeze(0)
                        logits = model(model_input, lengths=[queueLength])
                        probs = torch.nn.functional.softmax(logits, dim=-1)
                        probs = probs[0].detach().cpu().numpy() if int(puType) == 0 else probs[0].detach().cuda().cpu().numpy()
                    top = np.argmax(probs)

                    label = vocab[top]
                    print(f'Prediction: {label}')
                    print(f'Confidence: {probs[top]:.3f}')

                    occurrences[label] = occurrences.get(label, 0) + 1
                    previous = highest_confidence.get(label)
                    if previous is None or previous < float(probs[top]):
                        highest_confidence[label] = float(probs[top])

                for x, y in landmarks:
                    cv2.circle(image_np, (int(x), int(y)), 2, (0, 0, 255))

        print("Prediction Occurrences: ", occurrences)
        if occurrences:
            highest_occurrence = max(occurrences, key=occurrences.get)
            print("Prediction with highest occurrence: ", highest_occurrence)

        print("Added confidence: ", highest_confidence)
        highest_confidence_prediction = ''
        highest_confidence_value = 0.0
        if highest_confidence:
            highest_confidence_prediction = max(highest_confidence, key=highest_confidence.get)
            print("Prediction with highest added confidence: ", highest_confidence_prediction)
            highest_confidence_value = highest_confidence[highest_confidence_prediction]

    cv2.destroyAllWindows()
    return HttpResponse(json.dumps({'videoName': videoPath, 'confidence': str(highest_confidence_value), 'prediction': highest_confidence_prediction}))