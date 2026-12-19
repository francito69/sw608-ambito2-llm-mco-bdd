# language: es
Característica: Asistente LLM con Function Calling y Verificación de Fidelidad (Ámbito 2 / HU-08)
  Como desarrollador de ML en SW608U
  Quiero un asistente basado en LLM que delegue todos los cálculos MCO al motor determinístico en Go
  Para obtener una resolución guiada paso a paso con exactitud numérica y análisis probabilístico

  Escenario: Resolución guiada paso a paso con delegación determinística (HU-08)
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando solicito al asistente LLM explicar paso a paso y predecir para X = 5 con umbral 11
    Entonces el asistente invoca 2 herramientas determinísticas
    Y la auditoría de fidelidad numérica es verdadera
    Y la explicación incluye la ecuación "Ŷ = 0.5 + 2.2·X"
    Y la predicción probabilística tiene probabilidad de aprobar mayor al 50%

  Escenario: Detección de alucinaciones aritméticas en una respuesta LLM
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando audito una explicación LLM alucinada con pendiente 3.9 e intercepto 1.4
    Entonces la auditoría de fidelidad numérica es falsa

  Escenario: Comparación de Descenso de Gradiente frente a MCO
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando entreno el perceptrón con learning_rate 0.02 y 3000 épocas
    Entonces el entrenamiento converge cerca de β1 = 2.2 y β0 = 0.5
    Y con learning_rate 0.5 el entrenamiento diverge
