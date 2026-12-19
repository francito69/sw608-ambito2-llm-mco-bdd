package ols

import (
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadCSV_OfficialDataset(t *testing.T) {
	path := filepath.Join("..", "..", "data", "estudiantes.csv")
	ds, err := LoadCSV(path)
	if err != nil {
		t.Fatalf("unexpected error loading estudiantes.csv: %v", err)
	}
	if len(ds.Observations) != 4 {
		t.Fatalf("expected n=4 observations, got %d", len(ds.Observations))
	}
	if ds.XName != "horas" || ds.YName != "nota" {
		t.Fatalf("unexpected headers: %q, %q", ds.XName, ds.YName)
	}
}

func TestParseCSV_BoundaryAndNegativeCases(t *testing.T) {
	tests := []struct {
		name     string
		csv      string
		wantCode string
		wantSub  string
	}{
		{
			name:     "empty_csv",
			csv:      "",
			wantCode: "INSUFFICIENT_DATA",
			wantSub:  "Se requieren al menos 2 observaciones",
		},
		{
			name:     "only_one_observation",
			csv:      "horas,nota\n1,3\n",
			wantCode: "INSUFFICIENT_DATA",
			wantSub:  "Se requieren al menos 2 observaciones",
		},
		{
			name:     "non_numeric_in_horas_reports_row_and_col",
			csv:      "horas,nota\n1,3\nabc,5\n",
			wantCode: "NON_NUMERIC",
			wantSub:  `fila 3, columna "horas"`,
		},
		{
			name:     "non_numeric_in_nota_reports_row_and_col",
			csv:      "horas,nota\n1,3\n2,xyz\n",
			wantCode: "NON_NUMERIC",
			wantSub:  `fila 3, columna "nota"`,
		},
		{
			name:     "zero_variance_in_X",
			csv:      "horas,nota\n2,3\n2,5\n2,7\n",
			wantCode: "ZERO_VARIANCE_X",
			wantSub:  "Σ(X−X̄)2 = 0, no se puede calcular la pendiente",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseCSV(strings.NewReader(tc.csv))
			if err == nil {
				t.Fatalf("expected error with code %s, got nil", tc.wantCode)
			}
			if !IsValidationCode(err, tc.wantCode) {
				t.Fatalf("expected code %s, got err=%v", tc.wantCode, err)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %q", tc.wantSub, err.Error())
			}
		})
	}
}

func TestNewDataset_MinValidBoundary(t *testing.T) {
	ds, err := NewDataset("horas", "nota", []float64{1, 2}, []float64{3, 5})
	if err != nil {
		t.Fatalf("n=2 should be valid, got error: %v", err)
	}
	if len(ds.Observations) != 2 {
		t.Fatalf("expected 2 observations, got %d", len(ds.Observations))
	}
}

func TestNewDataset_RejectsNaNAndInf(t *testing.T) {
	if _, err := NewDataset("horas", "nota", []float64{1, math.NaN()}, []float64{3, 5}); !IsValidationCode(err, "NON_NUMERIC") {
		t.Fatalf("expected NON_NUMERIC for NaN, got %v", err)
	}
	if _, err := NewDataset("horas", "nota", []float64{1, 2}, []float64{3, math.Inf(1)}); !IsValidationCode(err, "NON_NUMERIC") {
		t.Fatalf("expected NON_NUMERIC for Inf, got %v", err)
	}
}
