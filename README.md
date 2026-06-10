# Proyecto Rostros

## Descripción del Proyecto

Este proyecto es una aplicación web basada en Flask diseñada para el procesamiento de imágenes y la detección o análisis facial. El sistema recibe fotogramas a través de una interfaz de usuario, los procesa en el servidor utilizando visión por computadora e inteligencia artificial, y devuelve la imagen con los resultados superpuestos.

La finalidad principal de la aplicación es proveer un entorno funcional para integrar modelos de Machine Learning (específicamente modelos de TensorFlow Lite) en un flujo web interactivo. Esto permite realizar inferencias sobre imágenes enviadas por el usuario. Además, el proyecto está preparado con un modo de simulación o "fallback" que permite probar la comunicación entre el frontend y el backend incluso si el modelo de IA no se encuentra disponible momentáneamente.

Cabe destacar que para este proyecto utilizamos imágenes provenientes del dataset **WIDER FACE** de **Kaggle**, lo cual nos proporciona una fuente amplia y variada de rostros para poner a prueba el sistema y garantizar un buen rendimiento en la detección facial.

## Tecnologías Utilizadas

Para el desarrollo del sistema hemos utilizado el siguiente stack tecnológico:

- **Python**: Lenguaje principal de la lógica del servidor (backend).
- **Flask**: Microframework web para gestionar las rutas, la carga de plantillas y la API de procesamiento.
- **TensorFlow**: Utilizado para la carga e inferencia del modelo pre-entrenado de detección facial (`face_model.tflite`).
- **OpenCV (`opencv-contrib-python`)**: Librería fundamental para la decodificación, procesamiento y manipulación de las imágenes en tiempo real.
- **NumPy**: Para la conversión y el manejo eficiente de los arreglos de bytes de las imágenes.

## Instalación y Configuración

Para poner en marcha este proyecto en tu entorno de desarrollo local, debes instalar las dependencias necesarias. Te recomendamos seguir estos pasos:

1. Asegúrate de tener Python instalado en tu equipo.
2. Abre una terminal y navega hasta la carpeta principal del proyecto (`proyecto_rostros`).
3. (Opcional) Crea y activa un entorno virtual.
4. Instala todos los requerimientos ejecutando el siguiente comando:

```bash
pip install -r requirements.txt
```

## Ejecución del Proyecto

Una vez que todas las dependencias se hayan instalado correctamente, puedes iniciar el servidor web local. Para hacerlo, ejecuta el archivo principal desde tu terminal:

```bash
python app.py
```

Cuando el servidor esté corriendo, la consola te mostrará la dirección local donde se aloja la aplicación. Para utilizar el sistema y visualizar la interfaz, debes abrir tu navegador web e ingresar a la dirección que se indica (por defecto es el puerto 5000):

**http://localhost:5000** o **http://127.0.0.1:5000**

Allí podrás interactuar con la cámara o enviar imágenes para comprobar el funcionamiento del detector de rostros.
