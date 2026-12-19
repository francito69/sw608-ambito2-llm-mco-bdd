package ols

import (
	"math"
	"strings"
	"testing"
)

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestFit_OfficialCodeLAB10dDataset(t *testing.T) {
	ds, err := NewDataset("horas", "nota", []float64{1, 2, 3, 4}, []float64{3, 5, 6, 10})
	if err != nil {
		t.Fatalf("unexpected dataset error: %v", err)
	}

	res, err := Fit(ds)
	if err != nil {
		t.Fatalf("unexpected Fit error: %v", err)
	}

	// HU-02: means & deviations
	if !almostEqual(res.MeanX, 2.5, 1e-9) || !almostEqual(res.MeanY, 6.0, 1e-9) {
		t.Fatalf("expected means (2.5, 6.0), got (%.9f, %.9f)", res.MeanX, res.MeanY)
	}
	if !almostEqual(res.SumDXDY, 11.0, 1e-9) || !almostEqual(res.SumDX2, 5.0, 1e-9) {
		t.Fatalf("expected sums (11, 5), got (%.9f, %.9f)", res.SumDXDY, res.SumDX2)
	}

	// HU-03: beta1, beta0 with < 1e-9 precision
	if !almostEqual(res.Beta1, 2.2, 1e-9) || !almostEqual(res.Beta0, 0.5, 1e-9) {
		t.Fatalf("expected beta1=2.2, beta0=0.5, got %.12f, %.12f", res.Beta1, res.Beta0)
	}

	// HU-04: predictions, errors, MSE
	wantYHat := []float64{2.7, 4.9, 7.1, 9.3}
	wantErr := []float64{0.3, 0.1, -1.1, 0.7}
	wantSq := []float64{0.09, 0.01, 1.21, 0.49}
	for i := range wantYHat {
		p := res.Predictions[i]
		if !almostEqual(p.YHat, wantYHat[i], 1e-9) {
			t.Errorf("row %d: expected yhat=%.4f, got %.9f", i, wantYHat[i], p.YHat)
		}
		if !almostEqual(p.Error, wantErr[i], 1e-9) {
			t.Errorf("row %d: expected err=%.4f, got %.9f", i, wantErr[i], p.Error)
		}
		if !almostEqual(p.SquaredError, wantSq[i], 1e-9) {
			t.Errorf("row %d: expected sqErr=%.4f, got %.9f", i, wantSq[i], p.SquaredError)
		}
	}
	if !almostEqual(res.SumError, 0.0, 1e-9) {
		t.Errorf("expected SumError=0, got %.12f", res.SumError)
	}
	if !almostEqual(res.MSE, 0.45, 1e-9) {
		t.Errorf("expected MSE=0.45, got %.12f", res.MSE)
	}

	// HU-05: SCE, SCT, R2
	if !almostEqual(res.SCE, 1.80, 1e-9) || !almostEqual(res.SCT, 26.0, 1e-9) {
		t.Errorf("expected SCE=1.80, SCT=26, got %.9f, %.9f", res.SCE, res.SCT)
	}
	if !res.R2Defined || res.R2 == nil || !almostEqual(*res.R2, 0.9308, 0.0001) {
		t.Errorf("expected R2≈0.9308, got %v", res.R2)
	}
	if !strings.Contains(res.R2Interpretation, "93.1 %") || !strings.Contains(res.R2Interpretation, "6.9 %") {
		t.Errorf("unexpected R2 interpretation: %s", res.R2Interpretation)
	}

	// HU-04 inference X = 5 -> 11.5 + probabilistic intervals
	pred5 := res.Predict(5.0, 11.0)
	if !almostEqual(pred5.YHat, 11.5, 1e-9) {
		t.Errorf("expected Predict(5)=11.5, got %.9f", pred5.YHat)
	}
	if pred5.PI95Low >= pred5.YHat || pred5.PI95High <= pred5.YHat {
		t.Errorf("expected 95%% prediction interval around 11.5, got [%.4f, %.4f]", pred5.PI95Low, pred5.PI95High)
	}
	if pred5.ProbAbove <= 0.5 || pred5.ProbAbove >= 1.0 {
		t.Errorf("expected P(Y >= 11 | X=5) in (0.5, 1.0), got %.4f", pred5.ProbAbove)
	}
}

func TestFit_PerfectCollinearity(t *testing.T) {
	ds, _ := NewDataset("x", "y", []float64{1, 2, 3, 4}, []float64{2, 4, 6, 8})
	res, err := Fit(ds)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.R2Defined || !almostEqual(*res.R2, 1.0, 1e-9) || !almostEqual(res.SCE, 0.0, 1e-9) {
		t.Fatalf("expected R2=1.0 and SCE=0, got R2=%v SCE=%.9f", res.R2, res.SCE)
	}
}

func TestFit_ConstantYUndefinedR2(t *testing.T) {
	ds, _ := NewDataset("horas", "nota", []float64{1, 2, 3, 4}, []float64{5, 5, 5, 5})
	res, err := Fit(ds)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.R2Defined || res.R2 != nil {
		t.Fatalf("expected R2 undefined when SCT=0, got %v", res.R2)
	}
	if res.R2Message != "R2 no definido (SCT = 0)" {
		t.Fatalf("unexpected R2Message: %q", res.R2Message)
	}
}

func TestGradientDescent_ConvergesAndDiverges(t *testing.T) {
	ds, _ := NewDataset("horas", "nota", []float64{1, 2, 3, 4}, []float64{3, 5, 6, 10})

	okGD := RunGradientDescent(ds, 0.02, 3000)
	if okGD.Diverged {
		t.Fatalf("expected GD convergence with lr=0.02, got diverged")
	}
	if !almostEqual(okGD.FinalW, 2.2, 1e-2) || !almostEqual(okGD.FinalB, 0.5, 1e-2) {
		t.Fatalf("expected GD near (2.2, 0.5), got (%.4f, %.4f)", okGD.FinalW, okGD.FinalB)
	}

	badGD := RunGradientDescent(ds, 0.5, 200)
	if !badGD.Diverged {
		t.Fatalf("expected GD divergence with lr=0.5, got finalMSE=%.4f", badGD.FinalMSE)
	}
}
