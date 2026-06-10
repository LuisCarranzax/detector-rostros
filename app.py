import os
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

# Intentar importar el detector
try:
    from core.detector import FaceDetector
except ImportError:
    FaceDetector = None

app = Flask(__name__)

# Comprobación de estado del modelo
MODEL_PATH = 'models/face_model.tflite'
if os.path.exists(MODEL_PATH):
    detector = FaceDetector(model_path=MODEL_PATH)
    model_loaded = True
else:
    detector = None
    model_loaded = False

@app.route('/')
def index():
    # Enviamos el estado del modelo a la plantilla de Jinja2
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/process_frame_upload', methods=['POST'])
def process_frame_upload():
    try:
        # 1. Verificar si la imagen llegó en la petición
        if 'image' not in request.files:
            print("❌ Backend Error: El navegador no envió el archivo 'image'.")
            return jsonify({'success': False, 'error': 'No image found'})

        file = request.files['image']
        image_bytes = file.read()
        
        # 2. Verificar que la imagen no esté vacía
        if len(image_bytes) == 0:
            print("❌ Backend Error: Los bytes de la imagen llegaron vacíos.")
            return jsonify({'success': False, 'error': 'Empty bytes'})

        # 3. Procesar con el modelo o en Modo Simulación
        if detector and model_loaded:
            processed_bytes = detector.process_image_bytes(image_bytes)
        else:
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # PROTECCIÓN: Si OpenCV falla al leer la imagen
            if frame is None:
                print("❌ Backend Error: cv2.imdecode no pudo leer los bytes de la imagen.")
                return jsonify({'success': False, 'error': 'OpenCV decode failed'})

            # Dibujar el texto de simulación
            cv2.putText(frame, 'SIMULACION: MODELO NO ENCONTRADO', (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            ret, buffer = cv2.imencode('.jpg', frame)
            processed_bytes = buffer.tobytes()

        if processed_bytes is None:
            return jsonify({'success': False, 'error': 'Fallo en procesamiento de bytes'})

        # 4. Codificar y enviar de vuelta
        encoded_image = base64.b64encode(processed_bytes).decode('utf-8')
        return jsonify({'success': True, 'image': encoded_image})

    except Exception as e:
        # Captura cualquier otro error de Python y lo muestra en tu terminal
        print(f"❌ Error CRÍTICO en el servidor: {str(e)}")
        return jsonify({'success': False, 'error': str(e)})
        
@app.route('/standby_image')
def standby_image():
    # Genera una imagen en negro por defecto cuando la cámara está apagada
    blank_image = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(blank_image, 'SISTEMA EN ESPERA', (180, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
    ret, buffer = cv2.imencode('.jpg', blank_image)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

if __name__ == '__main__':
    # Asegúrate de ejecutar en el puerto 5000
    app.run(debug=True, host='0.0.0.0', port=5000)