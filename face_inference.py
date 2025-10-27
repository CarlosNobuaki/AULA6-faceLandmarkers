import cv2
import mediapipe as mp
from mediapipe import solutions
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
import numpy as np
from flask import Flask, render_template, Response
import os
import urllib.request

app = Flask(__name__)

# Inicializar MediaPipe
mp_drawing = solutions.drawing_utils
mp_drawing_styles = solutions.drawing_styles
mp_face_mesh = solutions.face_mesh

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
        print("✅ MediaPipe Face Landmarker inicializado para 10 faces!")
    
    def _download_model_if_needed(self):
        """Download do modelo face_landmarker.task se não existir"""
        model_path = 'face_landmarker.task'
        if not os.path.exists(model_path):
            print("📥 Baixando modelo face_landmarker.task...")
            url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
            try:
                urllib.request.urlretrieve(url, model_path)
                print("✅ Modelo baixado com sucesso!")
            except Exception as e:
                print(f"❌ Erro ao baixar modelo: {e}")
                raise Exception("Não foi possível baixar o modelo")
    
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
                # Converter landmarks para formato compatível
                landmark_list = landmark_pb2.NormalizedLandmarkList()
                for landmark in face_landmarks:
                    landmark_proto = landmark_pb2.NormalizedLandmark()
                    landmark_proto.x = landmark.x
                    landmark_proto.y = landmark.y
                    landmark_proto.z = landmark.z
                    landmark_list.landmark.append(landmark_proto)
                
                # Desenhar contornos faciais
                mp_drawing.draw_landmarks(
                    frame,
                    landmark_list,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
                )
                
                # Desenhar contorno dos olhos
                mp_drawing.draw_landmarks(
                    frame,
                    landmark_list,
                    mp_face_mesh.FACEMESH_LEFT_EYE,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=1)
                )
                
                mp_drawing.draw_landmarks(
                    frame,
                    landmark_list,
                    mp_face_mesh.FACEMESH_RIGHT_EYE,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=1)
                )
                
                # Desenhar contorno dos lábios
                mp_drawing.draw_landmarks(
                    frame,
                    landmark_list,
                    mp_face_mesh.FACEMESH_LIPS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1, circle_radius=1)
                )
                
                # Desenhar íris (olhos detalhados)
                mp_drawing.draw_landmarks(
                    frame, landmark_list, mp_face_mesh.FACEMESH_IRISES,
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=1, circle_radius=1),
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=1)
                )

                # Desenhar a malha completa
                mp_drawing.draw_landmarks(
                    frame, landmark_list, mp_face_mesh.FACEMESH_TESSELATION,
                    mp_drawing.DrawingSpec(color=(0, 128, 255), thickness=1, circle_radius=1),
                    mp_drawing.DrawingSpec(color=(0, 128, 255), thickness=1)
                )

        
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
    print("📱 Acesse: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)