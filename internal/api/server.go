package api

import (
	"encoding/json"
	"net/http"
	"os"
	"strings"

	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/llm"
	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/ols"
)

type regressRequest struct {
	XName     string    `json:"x_name"`
	YName     string    `json:"y_name"`
	X         []float64 `json:"x"`
	Y         []float64 `json:"y"`
	PredictX  *float64  `json:"predict_x,omitempty"`
	Threshold *float64  `json:"threshold,omitempty"`
	GDLR      float64   `json:"gd_lr,omitempty"`
	GDEpochs  int       `json:"gd_epochs,omitempty"`
}

type explainHTTPRequest struct {
	XName     string    `json:"x_name"`
	YName     string    `json:"y_name"`
	X         []float64 `json:"x"`
	Y         []float64 `json:"y"`
	PredictX  *float64  `json:"predict_x,omitempty"`
	Threshold *float64  `json:"threshold,omitempty"`
	Question  string    `json:"question,omitempty"`
	APIKey    string    `json:"api_key,omitempty"`
	Model     string    `json:"model,omitempty"`
}

// NewHandler creates the HTTP mux with CORS enabled for Cloudflare/local frontend integration.
func NewHandler(orch *llm.Orchestrator) http.Handler {
	if orch == nil {
		orch = llm.NewOrchestrator()
	}
	mux := http.NewServeMux()

	mux.HandleFunc("/api/health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{
			"status":            "ok",
			"service":           "sw608-ambito2-llm-mco-bdd",
			"gemini_configured": strings.TrimSpace(os.Getenv("GEMINI_API_KEY")) != "",
		})
	})

	mux.HandleFunc("/api/regress", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "Use POST")
			return
		}
		var req regressRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "INVALID_JSON", "JSON de entrada inválido")
			return
		}
		ds, err := ols.NewDataset(req.XName, req.YName, req.X, req.Y)
		if err != nil {
			writeValidationError(w, err)
			return
		}
		res, err := ols.Fit(ds)
		if err != nil {
			writeValidationError(w, err)
			return
		}

		var pred *ols.PredictionDetail
		if req.PredictX != nil {
			th := 11.0
			if req.Threshold != nil {
				th = *req.Threshold
			}
			p := res.Predict(*req.PredictX, th)
			pred = &p
		}

		lr := req.GDLR
		if lr <= 0 {
			lr = 0.02
		}
		epochs := req.GDEpochs
		if epochs <= 0 {
			epochs = 500
		}
		gd := ols.RunGradientDescent(ds, lr, epochs)

		writeJSON(w, http.StatusOK, map[string]any{
			"ols":              res,
			"prediction":       pred,
			"gradient_descent": gd,
		})
	})

	mux.HandleFunc("/api/explain", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "Use POST")
			return
		}
		var req explainHTTPRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "INVALID_JSON", "JSON de entrada inválido")
			return
		}

		resp, err := orch.Explain(r.Context(), llm.ExplainRequest{
			XName:     req.XName,
			YName:     req.YName,
			X:         req.X,
			Y:         req.Y,
			PredictX:  req.PredictX,
			Threshold: req.Threshold,
			Question:  req.Question,
			APIKey:    req.APIKey,
			Model:     req.Model,
		})
		if err != nil {
			writeValidationError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, resp)
	})

	return withCORS(mux)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeValidationError(w http.ResponseWriter, err error) {
	if ve, ok := err.(*ols.ValidationError); ok {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"error":  ve.Message,
			"code":   ve.Code,
			"row":    ve.Row,
			"column": ve.Column,
		})
		return
	}
	writeError(w, http.StatusBadRequest, "VALIDATION_ERROR", err.Error())
}

func writeError(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{
		"error": msg,
		"code":  code,
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
