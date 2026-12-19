# language: es
Característica: Motor determinístico MCO para Regresión Lineal Simple (HU-01 a HU-05)
  Como docente y desarrollador de SW608U
  Quiero validar las 5 historias de usuario de CodeLAB-10d con precisión float64 (< 1e-9)
  Para garantizar que el Ámbito 2 delegue toda aritmética a una herramienta exacta

  Escenario: Carga exitosa desde CSV (HU-01)
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando cargo el dataset para regresión lineal
    Entonces el sistema carga 4 observaciones válidas

  Escenario: Datos insuficientes en CSV (HU-01)
    Dado un CSV con una sola observación
    Cuando cargo el dataset para regresión lineal
    Entonces el sistema reporta el error "Se requieren al menos 2 observaciones"

  Escenario: Valores no numéricos en CSV (HU-01)
    Dado un CSV con el valor "abc" en la columna "horas"
    Cuando cargo el dataset para regresión lineal
    Entonces el sistema reporta el error "valor no numérico"

  Escenario: Varianza nula en X (HU-01)
    Dado un conjunto de datos donde todos los valores de X son iguales
    Cuando cargo el dataset para regresión lineal
    Entonces el sistema reporta el error "Σ(X−X̄)2 = 0, no se puede calcular la pendiente"

  Escenario: Cálculo de promedios, desviaciones, parámetros, MSE y R2 (HU-02 a HU-05)
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando ejecuto el ajuste determinístico por MCO
    Entonces X̄ es 2.5 y Ȳ es 6.0
    Y Σ(X−X̄)(Y−Ȳ) es 11 y Σ(X−X̄)2 es 5
    Y β1 es 2.2 y β0 es 0.5 con precisión menor a 1e-9
    Y SCE es 1.80, SCT es 26 y MSE es 0.45
    Y R2 es 0.9308 con tolerancia de 0.0001
    Y la predicción para X = 5 es 11.5

  Escenario: Ajuste perfecto con puntos colineales (HU-05)
    Dado puntos perfectamente colineales Y = 2*X
    Cuando ejecuto el ajuste determinístico por MCO
    Entonces R2 es 1.0 con tolerancia de 0.0001
    Y SCE es 0.0

  Escenario: Variable Y constante produce R2 no definido (HU-05)
    Dado que todos los valores de Y son iguales a 5
    Cuando ejecuto el ajuste determinístico por MCO
    Entonces el sistema informa "R2 no definido (SCT = 0)"
