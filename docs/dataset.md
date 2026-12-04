# Documentación del dataset – TechAssist

## 1. Descripción general

TechAssist utiliza un conjunto de datos propio para entrenar un clasificador de intenciones en español. Su propósito es identificar qué tipo de problema informático describe el usuario a partir de un mensaje escrito.

El conjunto está organizado en dos archivos:

- `data/train.csv`: datos utilizados para entrenar y seleccionar el modelo.
- `data/test.csv`: datos independientes reservados para la evaluación final.

El dataset contiene 878 ejemplos distribuidos en 13 intenciones.

## 2. Procedencia de los datos

Los datos no proceden de un corpus público ni de conversaciones reales recopiladas de usuarios. Fueron construidos específicamente para este proyecto mediante herramientas generativas, principalmente Claude y otra herramienta de generación de texto.

Los ejemplos se generaron siguiendo las definiciones y los límites establecidos para cada intención. Posteriormente, se realizó una revisión manual para corregir inconsistencias, eliminar duplicados y verificar que cada mensaje correspondiera a su etiqueta.

No se incorporaron datos personales, contraseñas ni información sensible.

## 3. Definición de las intenciones

Cada intención representa una necesidad comunicativa del usuario relacionada con el soporte técnico informático.

| Intención | Descripción |
|---|---|
| `wifi_connection` | Problemas para detectar o conectarse a una red Wi-Fi. |
| `internet_failure` | El equipo está conectado, pero no tiene acceso a internet. |
| `slow_computer` | Lentitud, bloqueos o consumo elevado de recursos. |
| `software_installation` | Problemas al instalar, desinstalar o actualizar programas. |
| `software_error` | Aplicaciones que no abren, fallan o muestran errores. |
| `boot_or_os_failure` | Problemas de arranque o funcionamiento del sistema operativo. |
| `hardware_problem` | Fallas físicas en componentes del equipo. |
| `storage_problem` | Problemas de espacio, discos, memorias o archivos. |
| `password_access` | Problemas de contraseña, acceso o inicio de sesión. |
| `system_restore` | Solicitudes para restaurar o restablecer el sistema. |
| `greeting` | Saludos y presentaciones sin describir un problema. |
| `goodbye` | Despedidas y agradecimientos. |
| `out_of_domain` | Consultas ajenas al soporte técnico de computadoras. |

Las etiquetas se asignaron considerando la intención principal del mensaje y las diferencias entre categorías cercanas. Por ejemplo, no poder conectarse a una red Wi-Fi corresponde a `wifi_connection`, mientras que estar conectado sin acceso a internet corresponde a `internet_failure`.

## 4. Construcción y organización

Para obtener variedad lingüística, se incorporaron expresiones formales e informales, preguntas, afirmaciones, tecnicismos, expresiones coloquiales y algunas variaciones ortográficas.

También se consideraron expresiones habituales del español mexicano, con el propósito de aproximar los mensajes a la manera en que una persona podría describir un problema informático.

El conjunto de entrenamiento se generó por lotes y se complementó con ejemplos orientados a situaciones límite y consultas fuera del dominio.

El conjunto de prueba se elaboró por separado, utilizando un estilo distinto y expresiones más coloquiales. Su objetivo fue evaluar la capacidad del clasificador para reconocer mensajes que no hubiera visto durante el entrenamiento.

## 5. Distribución de los datos

| Conjunto | Ejemplos | Porcentaje |
|---|---:|---:|
| Entrenamiento | 748 | 85.2 % |
| Prueba | 130 | 14.8 % |
| **Total** | **878** | **100 %** |

La distribución por intención es la siguiente:

| Intención | Train | Test |
|---|---:|---:|
| `boot_or_os_failure` | 54 | 10 |
| `goodbye` | 50 | 10 |
| `greeting` | 49 | 10 |
| `hardware_problem` | 55 | 10 |
| `internet_failure` | 56 | 10 |
| `out_of_domain` | 98 | 10 |
| `password_access` | 56 | 10 |
| `slow_computer` | 54 | 10 |
| `software_error` | 55 | 10 |
| `software_installation` | 54 | 10 |
| `storage_problem` | 56 | 10 |
| `system_restore` | 56 | 10 |
| `wifi_connection` | 55 | 10 |
| **Total** | **748** | **130** |

La categoría `out_of_domain` contiene más ejemplos porque representa una variedad amplia de consultas que no pertenecen al dominio del sistema.

## 6. Validación y control de calidad

Antes del entrenamiento se realizaron diferentes verificaciones para mejorar la consistencia del conjunto de datos:

- Comprobación de valores nulos y textos vacíos.
- Eliminación de duplicados exactos.
- Detección de mensajes con etiquetas contradictorias.
- Identificación y eliminación de casi duplicados después de normalizar el texto.
- Verificación de que no existieran frases compartidas entre entrenamiento y prueba, incluso después de normalizarlas.

Los controles finales reportaron cero valores faltantes, cero duplicados y cero contradicciones de etiquetas.

También se verificó que los 130 ejemplos de prueba no estuvieran presentes en el conjunto de entrenamiento después de la normalización.

## 7. Consideraciones y limitaciones

El conjunto de datos fue generado con asistencia de herramientas de inteligencia artificial y no mediante la recopilación de conversaciones reales. Por ello, aunque contiene distintas formas de expresión, podría no representar toda la diversidad del lenguaje utilizado por personas en situaciones reales de soporte técnico.

Además, durante la primera evaluación se detectó que la intención `slow_computer` no estaba representada en el conjunto de prueba. Por esta razón, se incorporaron diez ejemplos de dicha categoría antes de la evaluación final.

La ampliación también incluyó algunas frases parafraseadas de ejemplos existentes, por lo que ciertos tipos de error pueden aparecer representados más de una vez.

Estas limitaciones deben considerarse al interpretar los resultados del clasificador.