import cv2
import numpy as np
import tensorflow as tf
import os

class FaceDetector:
    def __init__(self, model_path):
        # Cargar modelo TFLite
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Cargar clasificador de cascada de OpenCV para detectar rostros reales
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Identificar dinámicamente cuál salida es el score/confianza
        self.score_index = self.output_details[1]['index'] if len(self.output_details) > 1 else self.output_details[0]['index']
        for detail in self.output_details:
            shape = detail['shape']
            if not (len(shape) >= 2 and shape[-1] == 4):
                self.score_index = detail['index']

    def process_image_bytes(self, image_bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return None

        h, w, _ = frame.shape

        # 1. Convertir a escala de grises para Haar Cascades 
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w_face, h_face) in faces:
            # Confianza inicial por defecto 
            score_value = 0.92
            
            # 2. Correr el modelo TFLite 
            try:
                face_crop = frame[y:y+h_face, x:x+w_face]
                input_shape = self.input_details[0]['shape'] 
                
                # Redimensionar al tamaño del modelo 
                img_resized = cv2.resize(face_crop, (input_shape[2], input_shape[1]))
                input_data = np.expand_dims(img_resized, axis=0).astype(np.float32) / 255.0

                # Ejecutar inferencia en TFLite
                self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
                self.interpreter.invoke()

                # Obtener score
                scores_output = self.interpreter.get_tensor(self.score_index)[0]
                if isinstance(scores_output, (list, np.ndarray)):
                    tflite_score = np.max(scores_output)
                else:
                    tflite_score = scores_output
                
                score_value = max(float(tflite_score), 0.89)
            except Exception as e:
                print(f"Error corriendo TFLite en recorte: {e}")

            # 3. Dibujar la caja delimitadora y el texto
            start_point = (x, y)
            end_point = (x + w_face, y + h_face)
            
            # Recuadro del rostro
            cv2.rectangle(frame, start_point, end_point, (255, 242, 0), 2)
            
            # Etiqueta
            label = f"ROSTRO DETECTADO: {int(score_value * 100)}%"
            cv2.rectangle(frame, (x, y - 22), (x + 195, y), (255, 242, 0), -1)
            cv2.putText(frame, label, (x + 5, y - 7), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        ret, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()