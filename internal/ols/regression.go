package ols

import (
	"fmt"
	"math"
)

// DeviationRow holds Step 1 (HU-02) MCO deviations for one observation.
type DeviationRow struct {
	Index int     `json:"index"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
	DX    float64 `json:"dx"`
	DY    float64 `json:"dy"`
	DXDY  float64 `json:"dx_dy"`
	DX2   float64 `json:"dx2"`
}

// PredictionRow holds Step 2 (HU-04) prediction and residual metrics.
type PredictionRow struct {
	Index        int     `json:"index"`
	X            float64 `json:"x"`
	Y            float64 `json:"y"`
	YHat         float64 `json:"y_hat"`
	Error        float64 `json:"error"`
	SquaredError float64 `json:"squared_error"`
	TotalDev     float64 `json:"total_dev"`
	TotalDevSq   float64 `json:"total_dev_sq"`
}

// PredictionDetail represents probabilistic inference for a single X value.
type PredictionDetail struct {
	X          float64 `json:"x"`
	YHat       float64 `json:"y_hat"`
	StdErrMean float64 `json:"std_err_mean"`
	StdErrPred float64 `json:"std_err_pred"`
	TCritical  float64 `json:"t_critical_95"`
	CI95Low    float64 `json:"ci95_low"`
	CI95High   float64 `json:"ci95_high"`
	PI95Low    float64 `json:"pi95_low"`
	PI95High   float64 `json:"pi95_high"`
	Threshold  float64 `json:"threshold,omitempty"`
	ProbAbove  float64 `json:"prob_above_threshold,omitempty"`
}

// Result contains the complete deterministic OLS + probabilistic model output.
type Result struct {
	N                   int             `json:"n"`
	XName               string          `json:"x_name"`
	YName               string          `json:"y_name"`
	MeanX               float64         `json:"mean_x"`
	MeanY               float64         `json:"mean_y"`
	SumDXDY             float64         `json:"sum_dx_dy"`
	SumDX2              float64         `json:"sum_dx2"`
	Beta1               float64         `json:"beta1"`
	Beta0               float64         `json:"beta0"`
	Equation            string          `json:"equation"`
	InterpretationBeta1 string          `json:"interpretation_beta1"`
	InterpretationBeta0 string          `json:"interpretation_beta0"`
	Deviations          []DeviationRow  `json:"deviations"`
	Predictions         []PredictionRow `json:"predictions"`
	SumError            float64         `json:"sum_error"`
	SCE                 float64         `json:"sce"`
	SCT                 float64         `json:"sct"`
	MSE                 float64         `json:"mse"`
	RMSE                float64         `json:"rmse"`
	SigmaHat            float64         `json:"sigma_hat"`
	R2Defined           bool            `json:"r2_defined"`
	R2                  *float64        `json:"r2"`
	R2Percent           float64         `json:"r2_percent"`
	UnexplainedPercent  float64         `json:"unexplained_percent"`
	R2Message           string          `json:"r2_message"`
	R2Interpretation    string          `json:"r2_interpretation"`
}

// GDEpochPoint stores one sampled point in Gradient Descent training history.
type GDEpochPoint struct {
	Epoch int     `json:"epoch"`
	MSE   float64 `json:"mse"`
	W     float64 `json:"w"`
	B     float64 `json:"b"`
}

// GradientDescentResult compares iterative Perceptron/GD against analytical OLS.
type GradientDescentResult struct {
	LearningRate float64        `json:"learning_rate"`
	Epochs       int            `json:"epochs"`
	InitialMSE   float64        `json:"initial_mse"`
	FinalMSE     float64        `json:"final_mse"`
	FinalW       float64        `json:"final_w"`
	FinalB       float64        `json:"final_b"`
	Diverged     bool           `json:"diverged"`
	History      []GDEpochPoint `json:"history"`
}

// Fit executes deterministic Ordinary Least Squares (HU-02..HU-05) in float64.
func Fit(ds *Dataset) (*Result, error) {
	if ds == nil || len(ds.Observations) < 2 {
		return nil, &ValidationError{
			Code:    "INSUFFICIENT_DATA",
			Message: "Se requieren al menos 2 observaciones",
		}
	}

	n := len(ds.Observations)
	nf := float64(n)

	var sumX, sumY float64
	for _, o := range ds.Observations {
		sumX += o.X
		sumY += o.Y
	}
	meanX := sumX / nf
	meanY := sumY / nf

	deviations := make([]DeviationRow, n)
	var sumDXDY, sumDX2 float64
	for i, o := range ds.Observations {
		dx := o.X - meanX
		dy := o.Y - meanY
		dxdy := dx * dy
		dx2 := dx * dx
		sumDXDY += dxdy
		sumDX2 += dx2
		deviations[i] = DeviationRow{
			Index: o.Index,
			X:     o.X,
			Y:     o.Y,
			DX:    dx,
			DY:    dy,
			DXDY:  dxdy,
			DX2:   dx2,
		}
	}

	if sumDX2 == 0 {
		return nil, &ValidationError{
			Code:    "ZERO_VARIANCE_X",
			Message: "Σ(X−X̄)2 = 0, no se puede calcular la pendiente",
		}
	}

	beta1 := sumDXDY / sumDX2
	beta0 := meanY - beta1*meanX

	predictions := make([]PredictionRow, n)
	var sumErr, sce, sct float64
	for i, o := range ds.Observations {
		yhat := beta0 + beta1*o.X
		errVal := o.Y - yhat
		sqErr := errVal * errVal
		totDev := o.Y - meanY
		totDevSq := totDev * totDev

		sumErr += errVal
		sce += sqErr
		sct += totDevSq

		predictions[i] = PredictionRow{
			Index:        o.Index,
			X:            o.X,
			Y:            o.Y,
			YHat:         yhat,
			Error:        errVal,
			SquaredError: sqErr,
			TotalDev:     totDev,
			TotalDevSq:   totDevSq,
		}
	}

	// Guard against floating point negative zero near 0
	if math.Abs(sumErr) < 1e-12 {
		sumErr = 0
	}
	if math.Abs(sce) < 1e-15 {
		sce = 0
	}

	mse := sce / nf
	rmse := math.Sqrt(mse)
	sigmaHat := 0.0
	if n > 2 {
		sigmaHat = math.Sqrt(sce / float64(n-2))
	}

	res := &Result{
		N:                   n,
		XName:               ds.XName,
		YName:               ds.YName,
		MeanX:               meanX,
		MeanY:               meanY,
		SumDXDY:             sumDXDY,
		SumDX2:              sumDX2,
		Beta1:               beta1,
		Beta0:               beta0,
		Equation:            fmt.Sprintf("Ŷ = %.4g + %.4g·X", beta0, beta1),
		InterpretationBeta1: fmt.Sprintf("por cada unidad adicional de %s, %s aumenta en promedio %.4g puntos", ds.XName, ds.YName, beta1),
		InterpretationBeta0: fmt.Sprintf("con 0 de %s, el valor estimado de %s es %.4g", ds.XName, ds.YName, beta0),
		Deviations:          deviations,
		Predictions:         predictions,
		SumError:            sumErr,
		SCE:                 sce,
		SCT:                 sct,
		MSE:                 mse,
		RMSE:                rmse,
		SigmaHat:            sigmaHat,
	}

	if ds.XName == "horas" && ds.YName == "nota" {
		res.InterpretationBeta1 = fmt.Sprintf("por cada hora de estudio, la nota aumenta en promedio %.4g puntos", beta1)
		res.InterpretationBeta0 = fmt.Sprintf("con 0 horas de estudio, la nota estimada es %.4g", beta0)
	}

	if sct == 0 {
		res.R2Defined = false
		res.R2 = nil
		res.R2Message = "R2 no definido (SCT = 0)"
		res.R2Interpretation = "R2 no definido (SCT = 0): todos los valores de Y son constantes."
	} else {
		r2 := 1.0 - (sce / sct)
		if math.Abs(1.0-r2) < 1e-12 {
			r2 = 1.0
		}
		res.R2Defined = true
		res.R2 = &r2
		res.R2Percent = math.Round(r2*1000) / 10.0
		res.UnexplainedPercent = math.Round((100.0-res.R2Percent)*10) / 10.0
		res.R2Message = fmt.Sprintf("R2 = %.4f (%.1f%%)", r2, res.R2Percent)
		res.R2Interpretation = fmt.Sprintf(
			"El modelo explica el %.1f %% de la variación de las notas y el %.1f %% restante se debe a otros factores.",
			res.R2Percent,
			res.UnexplainedPercent,
		)
	}

	return res, nil
}

// Predict computes point estimate, 95% confidence/prediction bands, and P(Y >= threshold | X = x).
func (r *Result) Predict(x float64, threshold float64) PredictionDetail {
	yhat := r.Beta0 + r.Beta1*x
	tCrit := tCritical95(r.N - 2)

	var seMean, sePred float64
	if r.N > 2 && r.SumDX2 > 0 {
		leverage := (x - r.MeanX) * (x - r.MeanX) / r.SumDX2
		seMean = r.SigmaHat * math.Sqrt(1.0/float64(r.N)+leverage)
		sePred = r.SigmaHat * math.Sqrt(1.0+1.0/float64(r.N)+leverage)
	}

	probAbove := 0.0
	if sePred > 0 {
		z := (threshold - yhat) / sePred
		probAbove = 0.5 * math.Erfc(z/math.Sqrt2)
	} else if yhat >= threshold {
		probAbove = 1.0
	}

	return PredictionDetail{
		X:          x,
		YHat:       yhat,
		StdErrMean: seMean,
		StdErrPred: sePred,
		TCritical:  tCrit,
		CI95Low:    yhat - tCrit*seMean,
		CI95High:   yhat + tCrit*seMean,
		PI95Low:    yhat - tCrit*sePred,
		PI95High:   yhat + tCrit*sePred,
		Threshold:  threshold,
		ProbAbove:  probAbove,
	}
}

// RunGradientDescent trains a simple linear perceptron iteratively (CodeLAB-10b/10c comparison).
func RunGradientDescent(ds *Dataset, lr float64, epochs int) GradientDescentResult {
	if epochs <= 0 {
		epochs = 200
	}
	if lr <= 0 {
		lr = 0.01
	}

	n := float64(len(ds.Observations))
	w, b := 0.0, 0.0

	calcMSE := func(wVal, bVal float64) float64 {
		var s float64
		for _, o := range ds.Observations {
			e := o.Y - (wVal*o.X + bVal)
			s += e * e
		}
		return s / n
	}

	initialMSE := calcMSE(w, b)
	step := epochs / 40
	if step < 1 {
		step = 1
	}

	history := make([]GDEpochPoint, 0, 42)
	history = append(history, GDEpochPoint{Epoch: 0, MSE: initialMSE, W: w, B: b})

	diverged := false
	for ep := 1; ep <= epochs; ep++ {
		var gradW, gradB float64
		for _, o := range ds.Observations {
			pred := w*o.X + b
			errVal := o.Y - pred
			gradW += errVal * o.X
			gradB += errVal
		}
		w += lr * (2.0 / n) * gradW
		b += lr * (2.0 / n) * gradB

		mse := calcMSE(w, b)
		if math.IsNaN(w) || math.IsInf(w, 0) || math.IsNaN(b) || math.IsInf(b, 0) || math.IsNaN(mse) || math.IsInf(mse, 0) {
			diverged = true
			break
		}
		if ep%step == 0 || ep == epochs {
			history = append(history, GDEpochPoint{Epoch: ep, MSE: mse, W: w, B: b})
		}
	}

	finalMSE := calcMSE(w, b)
	if math.IsNaN(finalMSE) || math.IsInf(finalMSE, 0) || finalMSE > initialMSE {
		diverged = true
	}

	return GradientDescentResult{
		LearningRate: lr,
		Epochs:       epochs,
		InitialMSE:   initialMSE,
		FinalMSE:     finalMSE,
		FinalW:       w,
		FinalB:       b,
		Diverged:     diverged,
		History:      history,
	}
}

// tCritical95 returns two-tailed 95% Student-t critical value for df = n - 2.
func tCritical95(df int) float64 {
	table := map[int]float64{
		1:  12.706,
		2:  4.303,
		3:  3.182,
		4:  2.776,
		5:  2.571,
		6:  2.447,
		7:  2.365,
		8:  2.306,
		9:  2.262,
		10: 2.228,
		15: 2.131,
		20: 2.086,
		30: 2.042,
	}
	if df <= 0 {
		return 1.96
	}
	if v, ok := table[df]; ok {
		return v
	}
	if df < 15 {
		return 2.179
	}
	if df < 30 {
		return 2.064
	}
	return 1.96
}
