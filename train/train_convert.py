import tensorflow as tf

def convert_model_to_tflite(keras_model_path, tflite_save_path):
    # Cargar el modelo entrenado con tu dataset de Kaggle
    model = tf.keras.models.load_model(keras_model_path)
    
    # Convertir a TensorFlow Lite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimizaciones para inferencia más rápida en tiempo real
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open(tflite_save_path, "wb") as f:
        f.write(tflite_model)
        
    print("Modelo convertido y guardado exitosamente.")

if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    keras_path = os.path.join(base_dir, 'models', 'face_model.keras')
    tflite_path = os.path.join(base_dir, 'models', 'face_model.tflite')
    
    if os.path.exists(keras_path):
        print(f"Convirtiendo {keras_path} a TFLite...")
        convert_model_to_tflite(keras_path, tflite_path)
    else:
        print(f"Error: No se encontró el modelo Keras en {keras_path}. Primero ejecuta train_model.py")