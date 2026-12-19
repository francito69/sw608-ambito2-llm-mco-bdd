package api

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/llm"
)

func TestAPI_HealthAndCORS(t *testing.T) {
	h := NewHandler(llm.NewOrchestrator())

	req := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if rec.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Fatalf("expected CORS header *")
	}

	opt := httptest.NewRequest(http.MethodOptions, "/api/explain", nil)
	optRec := httptest.NewRecorder()
	h.ServeHTTP(optRec, opt)
	if optRec.Code != http.StatusNoContent {
		t.Fatalf("expected 204 for OPTIONS, got %d", optRec.Code)
	}
}

func TestAPI_ExplainValidAndInvalid(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	h := NewHandler(llm.NewOrchestrator())

	body := []byte(`{"x_name":"horas","y_name":"nota","x":[1,2,3,4],"y":[3,5,6,10],"predict_x":5,"threshold":11}`)
	req := httptest.NewRequest(http.MethodPost, "/api/explain", bytes.NewReader(body))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var parsed llm.ExplainResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &parsed); err != nil {
		t.Fatalf("invalid json response: %v", err)
	}
	if !parsed.Fidelity.Verified || parsed.Prediction == nil || parsed.Prediction.YHat != 11.5 {
		t.Fatalf("unexpected explain payload: %+v", parsed)
	}

	bad := []byte(`{"x":[1],"y":[3]}`)
	badReq := httptest.NewRequest(http.MethodPost, "/api/explain", bytes.NewReader(bad))
	badRec := httptest.NewRecorder()
	h.ServeHTTP(badRec, badReq)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for n=1, got %d", badRec.Code)
	}
}
