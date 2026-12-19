package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/ols"
)

// ToolCallTrace records a deterministic tool invocation made on behalf of the LLM.
type ToolCallTrace struct {
	ToolName    string          `json:"tool_name"`
	Arguments   json.RawMessage `json:"arguments"`
	Result      json.RawMessage `json:"result"`
	ExecutionMs float64         `json:"execution_ms"`
}

// FidelityReport audits whether an LLM explanation matches deterministic tool outputs.
type FidelityReport struct {
	Verified       bool     `json:"verified"`
	CheckedMetrics []string `json:"checked_metrics"`
	MissingMetrics []string `json:"missing_metrics,omitempty"`
}

// ExplainRequest configures an HU-08 guided explanation request.
type ExplainRequest struct {
	XName     string    `json:"x_name"`
	YName     string    `json:"y_name"`
	X         []float64 `json:"x"`
	Y         []float64 `json:"y"`
	PredictX  *float64  `json:"predict_x,omitempty"`
	Threshold *float64  `json:"threshold,omitempty"`
	Question  string    `json:"question,omitempty"`
	APIKey    string    `json:"-"` // optional per-request Gemini API key; never serialized
	Model     string    `json:"model,omitempty"`
}

// ExplainResponse returns deterministic OLS results, tool trace, explanation, and fidelity audit.
type ExplainResponse struct {
	Mode        string                `json:"mode"`
	Model       string                `json:"model"`
	OLS         *ols.Result           `json:"ols"`
	Prediction  *ols.PredictionDetail `json:"prediction,omitempty"`
	ToolCalls   []ToolCallTrace       `json:"tool_calls"`
	Explanation string                `json:"explanation"`
	Fidelity    FidelityReport        `json:"fidelity"`
	Warning     string                `json:"warning,omitempty"`
}

// Orchestrator coordinates deterministic OLS tool execution and LLM explanation (Épica E2 / HU-08).
type Orchestrator struct {
	HTTPClient *http.Client
	BaseURL    string // overrideable for tests
}

// NewOrchestrator constructs a default Orchestrator.
func NewOrchestrator() *Orchestrator {
	return &Orchestrator{
		HTTPClient: &http.Client{Timeout: 25 * time.Second},
		BaseURL:    "https://generativelanguage.googleapis.com/v1beta/models",
	}
}

// Explain validates inputs, delegates all math to internal/ols tools, generates a guided explanation,
// and audits numerical fidelity against the deterministic tool outputs.
func (o *Orchestrator) Explain(ctx context.Context, req ExplainRequest) (*ExplainResponse, error) {
	ds, err := ols.NewDataset(req.XName, req.YName, req.X, req.Y)
	if err != nil {
		return nil, err
	}

	var traces []ToolCallTrace

	// Tool 1: calcular_mco (HU-01..HU-05)
	t0 := time.Now()
	res, err := ols.Fit(ds)
	if err != nil {
		return nil, err
	}
	fitMs := float64(time.Since(t0).Microseconds()) / 1000.0
	fitArgs, _ := json.Marshal(map[string]any{
		"x_name": ds.XName,
		"y_name": ds.YName,
		"n":      len(ds.Observations),
		"x":      req.X,
		"y":      req.Y,
	})
	fitResJSON, _ := json.Marshal(res)
	traces = append(traces, ToolCallTrace{
		ToolName:    "calcular_mco",
		Arguments:   fitArgs,
		Result:      fitResJSON,
		ExecutionMs: fitMs,
	})

	// Tool 2: predecir_valor_probabilistico (optional inference + 95% bands + P(Y >= threshold))
	var pred *ols.PredictionDetail
	if req.PredictX != nil {
		th := 11.0
		if req.Threshold != nil {
			th = *req.Threshold
		}
		t1 := time.Now()
		p := res.Predict(*req.PredictX, th)
		predMs := float64(time.Since(t1).Microseconds()) / 1000.0
		pred = &p

		pArgs, _ := json.Marshal(map[string]any{
			"x":         *req.PredictX,
			"threshold": th,
		})
		pResJSON, _ := json.Marshal(p)
		traces = append(traces, ToolCallTrace{
			ToolName:    "predecir_valor_probabilistico",
			Arguments:   pArgs,
			Result:      pResJSON,
			ExecutionMs: predMs,
		})
	}

	apiKey := strings.TrimSpace(req.APIKey)
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("GEMINI_API_KEY"))
	}
	model := strings.TrimSpace(req.Model)
	if model == "" {
		model = "gemini-2.5-flash"
	}

	resp := &ExplainResponse{
		OLS:        res,
		Prediction: pred,
		ToolCalls:  traces,
	}

	if apiKey != "" {
		text, llmErr := o.callGemini(ctx, apiKey, model, req.Question, res, pred)
		if llmErr == nil && strings.TrimSpace(text) != "" {
			resp.Mode = "gemini-tool-calling"
			resp.Model = model
			resp.Explanation = text
			resp.Fidelity = VerifyFidelity(text, res, pred)
			if !resp.Fidelity.Verified {
				resp.Warning = "El LLM omitió o alteró algún valor exacto; se adjunta auditoría de fidelidad."
			}
			return resp, nil
		}
		resp.Warning = fmt.Sprintf("Fallback determinístico activado (Gemini API no disponible: %v)", llmErr)
	}

	resp.Mode = "deterministic-fallback"
	resp.Model = "sw608-deterministic-explainer-v1"
	resp.Explanation = BuildDeterministicExplanation(res, pred, req.Question)
	resp.Fidelity = VerifyFidelity(resp.Explanation, res, pred)
	return resp, nil
}

// VerifyFidelity checks that the explanation preserves exact deterministic values from internal/ols.
func VerifyFidelity(explanation string, res *ols.Result, pred *ols.PredictionDetail) FidelityReport {
	type check struct {
		label      string
		candidates []string
	}

	checks := []check{
		{label: "mean_x", candidates: []string{fmt.Sprintf("%.4g", res.MeanX), fmt.Sprintf("%.2f", res.MeanX)}},
		{label: "mean_y", candidates: []string{fmt.Sprintf("%.4g", res.MeanY), fmt.Sprintf("%.2f", res.MeanY)}},
		{label: "beta1", candidates: []string{fmt.Sprintf("%.4g", res.Beta1), fmt.Sprintf("%.2f", res.Beta1)}},
		{label: "beta0", candidates: []string{fmt.Sprintf("%.4g", res.Beta0), fmt.Sprintf("%.2f", res.Beta0)}},
		{label: "sce", candidates: []string{fmt.Sprintf("%.2f", res.SCE), fmt.Sprintf("%.4g", res.SCE)}},
		{label: "mse", candidates: []string{fmt.Sprintf("%.2f", res.MSE), fmt.Sprintf("%.4g", res.MSE)}},
	}

	if res.R2Defined && res.R2 != nil {
		checks = append(checks, check{
			label:      "r2",
			candidates: []string{fmt.Sprintf("%.4f", *res.R2), fmt.Sprintf("%.1f", res.R2Percent)},
		})
	} else {
		checks = append(checks, check{
			label:      "r2_undefined",
			candidates: []string{"SCT = 0", "no definido"},
		})
	}

	if pred != nil {
		checks = append(checks, check{
			label:      "prediction_yhat",
			candidates: []string{fmt.Sprintf("%.4g", pred.YHat), fmt.Sprintf("%.2f", pred.YHat)},
		})
	}

	var checked, missing []string
	for _, c := range checks {
		found := false
		for _, cand := range c.candidates {
			if cand != "" && strings.Contains(explanation, cand) {
				found = true
				break
			}
		}
		if found {
			checked = append(checked, c.label)
		} else {
			missing = append(missing, c.label)
		}
	}

	return FidelityReport{
		Verified:       len(missing) == 0,
		CheckedMetrics: checked,
		MissingMetrics: missing,
	}
}

// BuildDeterministicExplanation produces a structured, zero-hallucination HU-08 pedagogical guide.
func BuildDeterministicExplanation(res *ols.Result, pred *ols.PredictionDetail, question string) string {
	var b strings.Builder
	b.WriteString("## Resolución Guiada Paso a Paso — Regresión Lineal Simple (MCO + Modelo Probabilístico)\n\n")
	if strings.TrimSpace(question) != "" {
		fmt.Fprintf(&b, "> **Consulta:** %s\n\n", strings.TrimSpace(question))
	}

	fmt.Fprintf(&b, "### Paso 1 (HU-01 y HU-02) — Datos, Promedios y Desviaciones\n")
	fmt.Fprintf(&b, "- Observaciones cargadas: **n = %d** (`%s` → `%s`).\n", res.N, res.XName, res.YName)
	fmt.Fprintf(&b, "- Promedios muestrales: **X̄ = %.4g**, **Ȳ = %.4g**.\n", res.MeanX, res.MeanY)
	fmt.Fprintf(&b, "- Sumatorias MCO: **Σ(X−X̄)(Y−Ȳ) = %.4g** y **Σ(X−X̄)² = %.4g**.\n\n", res.SumDXDY, res.SumDX2)

	fmt.Fprintf(&b, "### Paso 2 (HU-03) — Estimación de Parámetros por MCO\n")
	fmt.Fprintf(&b, "- Pendiente: **β₁ = %.4g / %.4g = %.4g** (*%s*).\n", res.SumDXDY, res.SumDX2, res.Beta1, res.InterpretationBeta1)
	fmt.Fprintf(&b, "- Intercepto: **β₀ = %.4g − (%.4g)(%.4g) = %.4g** (*%s*).\n", res.MeanY, res.Beta1, res.MeanX, res.Beta0, res.InterpretationBeta0)
	fmt.Fprintf(&b, "- Recta óptima ajustada: **%s**.\n\n", res.Equation)

	fmt.Fprintf(&b, "### Paso 3 (HU-04) — Predicciones, Residuos y Error Cuadrático Medio (MSE)\n")
	fmt.Fprintf(&b, "- Suma de errores `Σ(Y − Ŷ)` = **%.4g** (propiedad exacta de MCO).\n", res.SumError)
	fmt.Fprintf(&b, "- Suma de Cuadrados del Error: **SCE = %.2f**.\n", res.SCE)
	fmt.Fprintf(&b, "- Error Cuadrático Medio: **MSE = %.2f / %d = %.4g** (RMSE = %.4f).\n\n", res.SCE, res.N, res.MSE, res.RMSE)

	fmt.Fprintf(&b, "### Paso 4 (HU-05) — Coeficiente de Determinación R²\n")
	fmt.Fprintf(&b, "- Suma de Cuadrados Total: **SCT = %.4g**.\n", res.SCT)
	if res.R2Defined && res.R2 != nil {
		fmt.Fprintf(&b, "- **R² = 1 − (%.2f / %.4g) = %.4f (%.1f%%)**.\n", res.SCE, res.SCT, *res.R2, res.R2Percent)
	}
	fmt.Fprintf(&b, "- Interpretación: %s\n\n", res.R2Interpretation)

	if pred != nil {
		fmt.Fprintf(&b, "### Paso 5 (Inferencia Probabilística — Y = β₀ + β₁X + ε)\n")
		fmt.Fprintf(&b, "- Para **%s = %.4g**, la estimación puntual es **Ŷ = %.4g**.\n", res.XName, pred.X, pred.YHat)
		fmt.Fprintf(&b, "- Desviación estándar residual `σ̂ = %.4f` (t crítico 95%% = %.3f).\n", res.SigmaHat, pred.TCritical)
		fmt.Fprintf(&b, "- **Intervalo de Confianza 95%% (media):** `[%.2f, %.2f]`.\n", pred.CI95Low, pred.CI95High)
		fmt.Fprintf(&b, "- **Intervalo de Predicción 95%% (nuevo individuo):** `[%.2f, %.2f]`.\n", pred.PI95Low, pred.PI95High)
		fmt.Fprintf(&b, "- **Probabilidad estimada `P(%s ≥ %.4g | %s = %.4g)`:** **%.1f%%**.\n", res.YName, pred.Threshold, res.XName, pred.X, pred.ProbAbove*100.0)
	}

	return b.String()
}

func (o *Orchestrator) callGemini(ctx context.Context, apiKey, model, question string, res *ols.Result, pred *ols.PredictionDetail) (string, error) {
	toolPayload, _ := json.MarshalIndent(map[string]any{
		"ols":        res,
		"prediction": pred,
	}, "", "  ")

	prompt := fmt.Sprintf(`Eres un tutor experto de SW608U (Lenguajes de Dominio Específico).
REGLA ESTRICTA DE FIDELIDAD NUMÉRICA (Épica E2 / HU-08):
NO recalcules ni inventes ningún número. Usa EXCLUSIVAMENTE los valores exactos devueltos por las herramientas determinísticas en Go:

%s

Consulta del estudiante: %q

Redacta una explicación pedagógica clara en español con los 5 pasos:
1. Promedios y desviaciones (citando X̄, Ȳ, sumatorias).
2. Pendiente β₁ e intercepto β₀ con su interpretación.
3. Predicciones, SCE y MSE exactos.
4. SCT y R² exactos (o indicar "R2 no definido (SCT = 0)" si corresponde) con interpretación.
5. Si existe prediction, explicar la estimación puntual Ŷ, los intervalos probabilísticos del 95%% y la probabilidad P(Y >= umbral).`, string(toolPayload), question)

	bodyBytes, _ := json.Marshal(map[string]any{
		"contents": []map[string]any{
			{"parts": []map[string]string{{"text": prompt}}},
		},
		"generationConfig": map[string]any{
			"temperature": 0.2,
		},
	})

	endpoint := fmt.Sprintf("%s/%s:generateContent?key=%s", strings.TrimRight(o.BaseURL, "/"), model, apiKey)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	httpResp, err := o.HTTPClient.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer httpResp.Body.Close()

	raw, _ := io.ReadAll(httpResp.Body)
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		return "", fmt.Errorf("HTTP %d: %s", httpResp.StatusCode, string(raw))
	}

	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", err
	}
	if len(parsed.Candidates) == 0 || len(parsed.Candidates[0].Content.Parts) == 0 {
		return "", fmt.Errorf("respuesta vacía de Gemini")
	}
	return parsed.Candidates[0].Content.Parts[0].Text, nil
}
