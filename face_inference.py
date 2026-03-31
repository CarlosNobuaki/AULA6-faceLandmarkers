import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from flask import Flask, render_template, Response
import os
import urllib.request

app = Flask(__name__)

# Definição das conexões do face mesh (substituindo solutions.face_mesh)
# Contorno do rosto
FACEMESH_CONTOURS = frozenset([
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389),
    (389, 356), (356, 454), (454, 323), (323, 361), (361, 288), (288, 397),
    (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
    (152, 148), (148, 176), (176, 149), (149, 150), (150, 136), (136, 172),
    (172, 58), (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10)
])

# Olho esquerdo
FACEMESH_LEFT_EYE = frozenset([
    (263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381),
    (381, 382), (382, 362), (362, 263), (466, 388), (388, 387), (387, 386),
    (386, 385), (385, 384), (384, 398), (398, 466)
])

# Olho direito
FACEMESH_RIGHT_EYE = frozenset([
    (33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154),
    (154, 155), (155, 133), (133, 33), (246, 161), (161, 160), (160, 159),
    (159, 158), (158, 157), (157, 173), (173, 246)
])

# Lábios
FACEMESH_LIPS = frozenset([
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314), (314, 405),
    (405, 321), (321, 375), (375, 291), (291, 61), (78, 95), (95, 88), (88, 178),
    (178, 87), (87, 14), (14, 317), (317, 402), (402, 318), (318, 324), (324, 308), (308, 78)
])

# Íris
FACEMESH_IRISES = frozenset([
    (468, 469), (469, 470), (470, 471), (471, 472),
    (473, 474), (474, 475), (475, 476), (476, 477)
])

# Sobrancelhas
FACEMESH_LEFT_EYEBROW = frozenset([
    (276, 283), (283, 282), (282, 295), (295, 285),
    (300, 293), (293, 334), (334, 296), (296, 336)
])

FACEMESH_RIGHT_EYEBROW = frozenset([
    (46, 53), (53, 52), (52, 65), (65, 55),
    (70, 63), (63, 105), (105, 66), (66, 107)
])

# Oval do rosto (contorno externo)
FACEMESH_FACE_OVAL = frozenset([
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389),
    (389, 356), (356, 454), (454, 323), (323, 361), (361, 288), (288, 397),
    (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
    (152, 148), (148, 176), (176, 149), (149, 150), (150, 136), (136, 172),
    (172, 58), (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10)
])

class FaceDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Download do modelo se não existir
        self._download_model_if_needed()
        
        # Usar MediaPipe Tasks para Face Landmarker
        base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=10,  # Detectar até 10 faces
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        print("MediaPipe Face Landmarker inicializado para 10 faces!")
    
    def _download_model_if_needed(self):
        """Download do modelo face_landmarker.task se não existir"""
        model_path = 'face_landmarker.task'
        if not os.path.exists(model_path):
            print("Baixando modelo face_landmarker.task...")
            url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
            try:
                urllib.request.urlretrieve(url, model_path)
                print("Modelo baixado com sucesso!")
            except Exception as e:
                print(f"Erro ao baixar modelo: {e}")
                raise Exception("Não foi possível baixar o modelo")
    
    def _draw_connections(self, frame, landmarks, connections, color, thickness=1):
        """Desenha conexões entre landmarks usando OpenCV"""
        h, w = frame.shape[:2]
        for connection in connections:
            start_idx, end_idx = connection
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                cv2.line(frame, start_point, end_point, color, thickness)
    
    def _draw_landmarks_points(self, frame, landmarks, color, radius=1):
        """Desenha pontos dos landmarks usando OpenCV"""
        h, w = frame.shape[:2]
        for landmark in landmarks:
            point = (int(landmark.x * w), int(landmark.y * h))
            cv2.circle(frame, point, radius, color, -1)
    
    def detect_face(self, frame):
        """Detecta faces na imagem e desenha os landmarks"""
        # Converter frame para RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detectar faces
        detection_result = self.detector.detect(mp_image)
        
        face_count = 0
        if detection_result.face_landmarks:
            face_count = len(detection_result.face_landmarks)
            
            # Desenhar landmarks para cada face detectada
            for face_landmarks in detection_result.face_landmarks:
                # Desenhar todos os pontos de landmarks (478 pontos)
                self._draw_landmarks_points(frame, face_landmarks, (200, 200, 200), 1)
                
                # Desenhar oval do rosto
                self._draw_connections(frame, face_landmarks, FACEMESH_FACE_OVAL, (0, 255, 0), 2)
                
                # Desenhar contornos faciais
                self._draw_connections(frame, face_landmarks, FACEMESH_CONTOURS, (0, 255, 0), 1)
                
                # Desenhar sobrancelhas
                self._draw_connections(frame, face_landmarks, FACEMESH_LEFT_EYEBROW, (255, 200, 0), 1)
                self._draw_connections(frame, face_landmarks, FACEMESH_RIGHT_EYEBROW, (255, 200, 0), 1)
                
                # Desenhar contorno dos olhos
                self._draw_connections(frame, face_landmarks, FACEMESH_LEFT_EYE, (255, 0, 0), 2)
                self._draw_connections(frame, face_landmarks, FACEMESH_RIGHT_EYE, (255, 0, 0), 2)
                
                # Desenhar contorno dos lábios
                self._draw_connections(frame, face_landmarks, FACEMESH_LIPS, (0, 0, 255), 2)
                
                # Desenhar íris
                self._draw_connections(frame, face_landmarks, FACEMESH_IRISES, (0, 255, 255), 2)
        
        # Adicionar contador de faces detectadas
        cv2.putText(frame, f'Faces detectadas: {face_count}/10', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return frame
    
    def generate_frames(self):
        """Gera frames para streaming"""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            # Flip horizontal para efeito espelho
            frame = cv2.flip(frame, 1)
            
            # Detectar face
            frame = self.detect_face(frame)
            
            # Codificar frame para JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()

# Instância global do detector
detector = None

def get_detector():
    """Inicializa o detector de face sob demanda"""
    global detector
    if detector is None:
        detector = FaceDetector()
    return detector

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Feed de vídeo"""
    return Response(get_detector().generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("🚀 Iniciando Face Landmarker - CIAg")
    print("📱 Detecção para até 10 faces simultâneas")
    print("📱 Acesse: http://localhost:8888")
    
    app.run(debug=True, host='0.0.0.0', port=8888)