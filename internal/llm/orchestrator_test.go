package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/ols"
)

func TestOrchestrator_DeterministicFallback_OfficialDataset(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	orch := NewOrchestrator()

	x5 := 5.0
	th := 11.0
	resp, err := orch.Explain(context.Background(), ExplainRequest{
		XName:     "horas",
		YName:     "nota",
		X:         []float64{1, 2, 3, 4},
		Y:         []float64{3, 5, 6, 10},
		PredictX:  &x5,
		Threshold: &th,
		Question:  "Explica paso a paso el modelo MCO y predice para 5 horas",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Mode != "deterministic-fallback" {
		t.Fatalf("expected deterministic-fallback mode, got %s", resp.Mode)
	}
	if len(resp.ToolCalls) != 2 {
		t.Fatalf("expected 2 tool calls (calcular_mco + predecir_valor_probabilistico), got %d", len(resp.ToolCalls))
	}
	if !resp.Fidelity.Verified {
		t.Fatalf("expected 100%% verified fidelity, missing: %v", resp.Fidelity.MissingMetrics)
	}
	if resp.Prediction == nil || resp.Prediction.YHat != 11.5 {
		t.Fatalf("expected prediction 11.5, got %+v", resp.Prediction)
	}
}

func TestVerifyFidelity_DetectsHallucinatedLLMNumbers(t *testing.T) {
	ds, _ := ols.NewDataset("horas", "nota", []float64{1, 2, 3, 4}, []float64{3, 5, 6, 10})
	res, _ := ols.Fit(ds)
	pred := res.Predict(5, 11)

	hallucinated := "La pendiente es 3.9, el intercepto es 1.4, el R2 es 0.50 y para 5 horas sacará 19.0."
	report := VerifyFidelity(hallucinated, res, &pred)
	if report.Verified {
		t.Fatalf("expected fidelity check to FAIL on hallucinated numbers")
	}
	if len(report.MissingMetrics) == 0 {
		t.Fatalf("expected missing metrics list to be non-empty")
	}
}

func TestOrchestrator_GeminiMockServer_Verified(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"text": "Promedios: X=2.5, Y=6.0. Pendiente beta1=2.2, intercepto beta0=0.5. SCE=1.80, MSE=0.45, R2=0.9308 (93.1%). Predicción X=5: 11.5."
					}]
				}
			}]
		}`))
	}))
	defer srv.Close()

	orch := NewOrchestrator()
	orch.BaseURL = srv.URL

	x5 := 5.0
	resp, err := orch.Explain(context.Background(), ExplainRequest{
		XName:    "horas",
		YName:    "nota",
		X:        []float64{1, 2, 3, 4},
		Y:        []float64{3, 5, 6, 10},
		PredictX: &x5,
		APIKey:   "test-key",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.Mode != "gemini-tool-calling" {
		t.Fatalf("expected gemini-tool-calling mode, got %s", resp.Mode)
	}
	if !resp.Fidelity.Verified {
		t.Fatalf("expected verified fidelity on grounded response, missing: %v", resp.Fidelity.MissingMetrics)
	}
}

func TestOrchestrator_PropagatesValidationErrors(t *testing.T) {
	orch := NewOrchestrator()
	_, err := orch.Explain(context.Background(), ExplainRequest{
		X: []float64{1},
		Y: []float64{3},
	})
	if !ols.IsValidationCode(err, "INSUFFICIENT_DATA") {
		t.Fatalf("expected INSUFFICIENT_DATA error, got %v", err)
	}
}
