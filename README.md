# SW608U — Ámbito 2 (`Épica E2` / `HU-08`): Asistente LLM con Function Calling + Regresión Lineal Probabilística (MCO / BDD en Go)

**Curso:** SW608U — Lenguajes de Dominio Específico (DSL) · UNI — FIIS (2026-II)  
**Docente:** Ing. Jorge Medianero Acosta  
**Laboratorio:** `CodeLAB-10d` — *Aprendizaje Automático / Regresión Lineal (Ámbito 2: IA / LLM + Gherkin BDD)*  
**Autor:** Inga Champi Franz Joe (`20231302G`)

- **Demo Web en vivo (Cloudflare Workers):** https://sw608-ambito2-llm-mco-bdd.franz1005zzz.workers.dev
- **Repositorio Público (Issues + PRs + CI):** https://github.com/francito69/sw608-ambito2-llm-mco-bdd
- **Notebook Google Colab (`HU-08`):** [`colab/SW608_HU08_Asistente_LLM_MCO.ipynb`](colab/SW608_HU08_Asistente_LLM_MCO.ipynb)

---

## Arquitectura del Ámbito 2 (Decisión de diseño de `CodeLAB-10d`)

Los LLM pueden equivocarse en aritmética. Por ello, este proyecto implementa una **arquitectura híbrida con Function Calling determinístico**:

1. **Herramienta determinística en Go (`internal/ols`):** ejecuta todos los cálculos de `HU-01..HU-05` en aritmética `float64` (`< 1e-9` de precisión analítica), además del modelo probabilístico `Y = β₀ + β₁X + ε` (`ε ~ N(0, σ²)`, bandas de confianza/predicción al 95% y `P(Y ≥ umbral | X)`) y un comparador iterativo de **Descenso de Gradiente / Perceptrón**.
2. **Orquestador LLM (`internal/llm`):** delega los cálculos a las herramientas determinísticas (`calcular_mco`, `predecir_valor_probabilistico`), solicita al LLM (**Gemini 2.5 Flash** si se define `GEMINI_API_KEY`, o explicador determinístico offline sin credenciales) la explicación pedagógica paso a paso, y ejecuta un **Verificador de Fidelidad Numérica** que detecta alucinaciones aritméticas.
3. **Contrato ejecutable Gherkin / BDD (`features/` + `bdd_test.go`):** especifica y verifica en español (`# language: es`) los **10 escenarios / 40 pasos** con `cucumber/godog`.
4. **Interfaz Web Interactivo (`web/`):** desplegada en Cloudflare (funciona 100% online y también se conecta automáticamente al backend Go local `http://localhost:8080`).

---

## Requisitos Previos

- **Go 1.22+** (`go version`)
- *(Opcional)* Variable de entorno `GEMINI_API_KEY` para activar explicaciones con Gemini 2.5 Flash vía Function Calling (sin clave, el sistema utiliza automáticamente el explicador determinístico exacto).

---

## Instrucciones de Compilación y Ejecución

### 1. Clonar el repositorio
```bash
git clone https://github.com/francito69/sw608-ambito2-llm-mco-bdd.git
cd sw608-ambito2-llm-mco-bdd
```

### 2. Compilar el binario en Go
```bash
go build -o bin/asistente ./cmd/asistente
```
*(En Windows PowerShell: `go build -o bin/asistente.exe ./cmd/asistente`)*

### 3. Ejecutar la CLI (Ámbito 2 — Resolución guiada paso a paso `HU-08`)
```bash
# Dataset oficial de CodeLAB-10d (n=4) + predicción probabilística para X=5 y umbral=11
./bin/asistente --input data/estudiantes.csv --predict 5 --threshold 11

# Salida completa en JSON (incluye tool_calls y auditoría de fidelidad)
./bin/asistente --input data/estudiantes.csv --predict 5 --json

# Otro dominio real (Latencia de API vs. Usuarios Concurrentes)
./bin/asistente --input data/latencia_api.csv --predict 350 --threshold 200
```

### 4. Levantar el Backend Local en Go (API REST + Frontend local)
```bash
./bin/asistente serve --port 8080
```
- Endpoints disponibles (con CORS habilitado para conectar desde el frontend en Cloudflare):
  - `GET  http://localhost:8080/api/health`
  - `POST http://localhost:8080/api/regress`
  - `POST http://localhost:8080/api/explain`
- También sirve la interfaz web localmente en `http://localhost:8080`.
- Desde el enlace en vivo de Cloudflare (`https://sw608-ambito2-llm-mco-bdd.franz1005zzz.workers.dev`), basta hacer clic en **"Conectar Go Local"** para delegar el cálculo y el Tool Calling a tu servidor Go local.

### 5. Ejecutar todas las Pruebas (Unitarias + Integración + BDD Gherkin `godog`)
```bash
go vet ./...
go test -v ./...
```
Resultado esperado de la suite BDD:
- `10 scenarios (10 passed)` · `40 steps (40 passed)`

---

## Resultados Verificados sobre el Dataset Oficial (`data/estudiantes.csv`)

| Métrica | Valor Exacto (`float64`) |
|---|---|
| `n` | `4` (`X = [1, 2, 3, 4]`, `Y = [3, 5, 6, 10]`) |
| Medias `X̄` / `Ȳ` | `2.5` / `6.0` |
| `Σ(X−X̄)(Y−Ȳ)` / `Σ(X−X̄)²` | `11` / `5` |
| Pendiente `β₁` / Intercepto `β₀` | `2.2` / `0.5` |
| Recta Óptima | `Ŷ = 0.5 + 2.2·X` |
| Predicciones | `[2.7, 4.9, 7.1, 9.3]` |
| `SCE` / `SCT` / `MSE` | `1.80` / `26` / `0.45` |
| Coeficiente `R²` | `0.9308` (`93.1%` explicado; `6.9%` otros factores) |
| Inferencia `X = 5` | `Ŷ = 11.5`, `PI 95% = [5.05, 17.95]`, `P(nota ≥ 11) = 63.1%` |

---

## Trazabilidad de Historias de Usuario, Issues y Pull Requests

| Historia | Descripción | Archivo(s) clave |
|---|---|---|
| `HU-01` | Carga CSV, `n<2`, no numéricos con fila/columna, `Σ(X−X̄)²=0` | `internal/ols/dataset.go`, `features/hu01_a_hu05_mco.feature` |
| `HU-02..05` | MCO `float64`, `MSE`, `SCE`, `SCT`, `R²`, `SCT=0`, colinealidad | `internal/ols/regression.go`, `internal/ols/regression_test.go` |
| `HU-08` | Orquestador LLM Function Calling + Fidelidad + Colab + Web | `internal/llm/orchestrator.go`, `colab/SW608_HU08_Asistente_LLM_MCO.ipynb`, `web/` |
