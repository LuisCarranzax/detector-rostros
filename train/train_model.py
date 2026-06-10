import os
import cv2
import numpy as np
import tensorflow as tf
from train_convert import convert_model_to_tflite

# Definir el tamaño de las imágenes para la red neuronal
IMG_SIZE = 128

def parse_wider_face_annotations(annotation_file, images_dir):

    print("Analizando anotaciones de WIDER FACE...")
    data = []
    
    with open(annotation_file, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        # La línea actual es el nombre de la imagen 
        filename = lines[i].strip()
        img_path = os.path.join(images_dir, filename)
        
        i += 1
        # La siguiente línea es la cantidad de rostros en la imagen
        num_faces = int(lines[i].strip())
        i += 1
        
        boxes = []
        if num_faces == 0:

            i += 1
        else:
            for _ in range(num_faces):
                box_info = list(map(int, lines[i].strip().split()[:4])) 
                boxes.append(box_info)
                i += 1
                
        # Solo guardamos imágenes que existen y tienen al menos un rostro
        if os.path.exists(img_path) and len(boxes) > 0:
            data.append({
                'path': img_path,
                'boxes': boxes
            })
            
    print(f"Se encontraron {len(data)} imágenes válidas con rostros.")
    return data

def load_and_preprocess_data(data, max_samples=2000):
   
    print(f"Cargando y procesando hasta {max_samples} imágenes...")
    X = []
    y_class = []
    y_box = []
    
    # Limitamos las muestras para no saturar la memoria 
    data = data[:max_samples]
    
    for item in data:
        img = cv2.imread(item['path'])
        if img is None:
            continue
            
        orig_h, orig_w = img.shape[:2]
        
        # Redimensionar la imagen para la red neuronal
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        largest_box = None
        max_area = 0
        
        for box in item['boxes']:
            x_min, y_min, w, h = box
            area = w * h
            if area > max_area:
                max_area = area
                largest_box = box
                
        if largest_box:
            orig_x_min, orig_y_min, w, h = largest_box
            orig_x_max = orig_x_min + w
            orig_y_max = orig_y_min + h
            
            # Normalizar coordenadas de la caja al rango [0, 1]
            x_min_norm = orig_x_min / orig_w
            y_min_norm = orig_y_min / orig_h
            x_max_norm = orig_x_max / orig_w
            y_max_norm = orig_y_max / orig_h
            
            # Asegurar que las coordenadas no se salgan de [0, 1]
            x_min_norm = max(0.0, min(1.0, x_min_norm))
            y_min_norm = max(0.0, min(1.0, y_min_norm))
            x_max_norm = max(0.0, min(1.0, x_max_norm))
            y_max_norm = max(0.0, min(1.0, y_max_norm))
            
            X.append(img_resized / 255.0) # Normalizar píxeles
            y_class.append(1.0)
            y_box.append([y_min_norm, x_min_norm, y_max_norm, x_max_norm])

    X = np.array(X, dtype=np.float32)
    y_class = np.array(y_class, dtype=np.float32).reshape(-1, 1)  
    y_box = np.array(y_box, dtype=np.float32).reshape(-1, 1, 4)    
    
    print(f"Datos cargados en memoria. Formato final: {X.shape}")
    return X, y_class, y_box

def build_model(img_size=128):
    # (El modelo CNN se mantiene igual que en tu código original)
    print("Construyendo el modelo CNN...")
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name='image_input')
    
    x = tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    
    box_output = tf.keras.layers.Dense(4, activation='sigmoid', name='box_dense')(x)
    class_output = tf.keras.layers.Dense(1, activation='sigmoid', name='class_dense')(x)
    
    box_reshaped = tf.keras.layers.Reshape((1, 4), name='boxes')(box_output)
    class_reshaped = tf.keras.layers.Reshape((1,), name='scores')(class_output)
    
    model = tf.keras.Model(inputs=inputs, outputs=[box_reshaped, class_reshaped])
    return model

def main():
    # 1. Definir rutas relativas
    base_dir = os.path.dirname(__file__)
    project_root = os.path.join(base_dir, '..')
    
    dataset_dir = os.path.join(project_root, 'dataset')
    images_dir = os.path.join(dataset_dir, 'images')
    annotations_file = os.path.join(dataset_dir, 'wider_face_train_bbx_gt.txt')
    
    models_dir = os.path.join(project_root, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    keras_model_path = os.path.join(models_dir, 'face_model.keras')
    tflite_model_path = os.path.join(models_dir, 'face_model.tflite')
    
    # Validar que los archivos existan antes de empezar
    if not os.path.exists(annotations_file):
        print(f"❌ ERROR: No se encontró el archivo de anotaciones en {annotations_file}")
        print("Por favor, descarga WIDER FACE y colócalo en la carpeta 'dataset'")
        return

    # 2. Parsear el dataset
    parsed_data = parse_wider_face_annotations(annotations_file, images_dir)
    
    # 3. Cargar las imágenes a la RAM
    X, y_class, y_box = load_and_preprocess_data(parsed_data, max_samples=2000)
    
    # 4. Construir y compilar modelo
    model = build_model(img_size=IMG_SIZE)
    model.compile(
        optimizer='adam',
        loss={'boxes': 'mean_squared_error', 'scores': 'binary_crossentropy'},
        loss_weights={'boxes': 2.0, 'scores': 1.0}
    )
    
    # 5. Entrenar
    print("\nIniciando el entrenamiento...")
    model.fit(
        X, 
        {'boxes': y_box, 'scores': y_class}, 
        epochs=15, 
        batch_size=32,
        validation_split=0.2
    )
    
    # 6. Guardar y Convertir
    print(f"\nGuardando modelo Keras: {keras_model_path}")
    model.save(keras_model_path)
    
    print(f"Convirtiendo a TFLite: {tflite_model_path}")
    convert_model_to_tflite(keras_model_path, tflite_model_path)
    
    print("\n✅ ¡Entrenamiento con WIDER FACE completado exitosamente!")

if __name__ == "__main__":
    main()