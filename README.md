# TechAssist

**Chatbot inteligente para soporte técnico de computadoras**

TechAssist es un chatbot desarrollado en Python que utiliza técnicas de Procesamiento de Lenguaje Natural (PLN) y aprendizaje automático para identificar las necesidades de usuarios que buscan ayuda con problemas comunes de computadoras.

El sistema clasifica los mensajes del usuario en distintas categorías de soporte técnico y proporciona respuestas o guías orientadas a cada situación. Está diseñado para mantener el contexto de la conversación, reconocer solicitudes ambiguas y distinguir consultas relacionadas con el soporte técnico de aquellas que están fuera de su dominio.

## Funcionalidades

- Clasificación automática de mensajes mediante modelos de aprendizaje automático.
- Identificación de 13 intenciones relacionadas con soporte técnico.
- Procesamiento de texto en español.
- Manejo del contexto durante conversaciones de varios turnos.
- Detección de mensajes ambiguos y solicitudes fuera de dominio.
- Respuestas y flujos de atención organizados por tipo de problema.
- Interfaz conversacional desarrollada con Streamlit.

## Tecnologías utilizadas

- **Python:** lenguaje principal.
- **Pandas:** manipulación y análisis de datos.
- **NLTK:** procesamiento y normalización lingüística.
- **Scikit-learn:** vectorización TF-IDF, entrenamiento y evaluación de modelos.
- **Streamlit:** interfaz de usuario.
- **Joblib:** almacenamiento y carga de modelos entrenados.

## Intenciones del sistema

El chatbot contempla las siguientes categorías:

| Intención | Descripción |
|---|---|
| `wifi_connection` | Problemas para conectarse a una red Wi-Fi. |
| `internet_failure` | Fallas de conexión a Internet. |
| `slow_computer` | Rendimiento lento del equipo. |
| `software_installation` | Instalación de programas. |
| `software_error` | Errores en aplicaciones. |
| `boot_or_os_failure` | Problemas de arranque o del sistema operativo. |
| `hardware_problem` | Fallas relacionadas con componentes físicos. |
| `storage_problem` | Problemas de almacenamiento y espacio en disco. |
| `password_access` | Problemas de acceso y contraseñas. |
| `system_restore` | Restauración del sistema. |
| `greeting` | Saludos e inicio de conversación. |
| `goodbye` | Despedidas y cierre de conversación. |
| `out_of_domain` | Consultas ajenas al soporte técnico de computadoras. |

## Modelos de aprendizaje automático

Durante la experimentación se evaluaron dos clasificadores:

- Naive Bayes.
- Regresión Logística.

Los modelos utilizaron representaciones TF-IDF para transformar los mensajes en vectores numéricos. La selección del modelo final se realizó considerando los resultados de validación cruzada.

**Resultados de evaluación en el conjunto de prueba:**

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| Naive Bayes | 0.885 | 0.890 | 0.885 | 0.881 |
| Logistic Regression | 0.892 | 0.899 | 0.892 | 0.892 |

Se seleccionó Regresión Logística como modelo final.

## Estructura del proyecto

```text
chatbot/
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── responses.json
│   └── flows.json
├── docs/
│   └── dataset.md
├── models/
├── notebooks/
│   └── experimentation.ipynb
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── prediction.py
│   ├── conversation.py
│   ├── chat_console.py
│   └── eval_conversacional.py
├── app.py
└── requirements.txt
```

## Instalación y ejecución

Clona el repositorio:

```bash
git clone https://github.com/AlbertoGarciaToro/TechAssist.git
cd TechAssist
```

Crea un entorno virtual:

```bash
python3 -m venv venv
```

Actívalo en Linux:

```bash
source venv/bin/activate
```

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Ejecuta la aplicación:

```bash
streamlit run app.py
```

## Dataset

El conjunto de datos está compuesto por 878 ejemplos distribuidos entre entrenamiento y prueba:

- Entrenamiento: 748 registros.
- Prueba: 130 registros.
- Número de intenciones: 13.

Los ejemplos están escritos en español e incluyen distintas formas de expresar problemas técnicos. El conjunto fue construido con asistencia de herramientas generativas y sometido a revisión manual.

Para conocer su procedencia, distribución, construcción y controles de calidad, consulta [`docs/dataset.md`](docs/dataset.md).

## Pruebas conversacionales

El proyecto incorpora pruebas para verificar el comportamiento del sistema ante mensajes no vistos, conversaciones de varios turnos, consultas ambiguas, solicitudes fuera de dominio y reinicio de conversación.

El conjunto de pruebas conversacionales implementado contiene 49 verificaciones.

## Alcance y limitaciones

TechAssist está orientado al diagnóstico inicial y la orientación sobre problemas comunes de computadoras con Windows y Linux.

No realiza reparaciones automáticas, no accede directamente al equipo del usuario y no solicita credenciales ni información privada. Tampoco está diseñado para ofrecer soporte sobre teléfonos, impresoras, consolas, programación o compras de hardware.

---

**Proyecto académico individual — Ingeniería en Computación**

UNAM · Facultad de Estudios Superiores Aragón   