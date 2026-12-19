package main

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/cucumber/godog"
	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/llm"
	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/ols"
)

type bddContext struct {
	csvPath   string
	rawCSV    string
	xs        []float64
	ys        []float64
	ds        *ols.Dataset
	res       *ols.Result
	err       error
	llmResp   *llm.ExplainResponse
	fidelity  llm.FidelityReport
	gdResult  ols.GradientDescentResult
	gdDiverge ols.GradientDescentResult
}

func (c *bddContext) reset() {
	*c = bddContext{}
}

func (c *bddContext) dadoElArchivoCSV(path string) error {
	c.reset()
	c.csvPath = path
	return nil
}

func (c *bddContext) dadoUnCSVConUnaSolaObservacion() error {
	c.reset()
	c.rawCSV = "horas,nota\n1,3\n"
	return nil
}

func (c *bddContext) dadoUnCSVConValorNoNumerico(val, col string) error {
	c.reset()
	if col == "horas" {
		c.rawCSV = fmt.Sprintf("horas,nota\n1,3\n%s,5\n", val)
	} else {
		c.rawCSV = fmt.Sprintf("horas,nota\n1,3\n2,%s\n", val)
	}
	return nil
}

func (c *bddContext) dadoXConstante() error {
	c.reset()
	c.rawCSV = "horas,nota\n2,3\n2,5\n2,8\n"
	return nil
}

func (c *bddContext) dadoPuntosColineales() error {
	c.reset()
	c.xs = []float64{1, 2, 3, 4}
	c.ys = []float64{2, 4, 6, 8}
	return nil
}

func (c *bddContext) dadoYConstante(val float64) error {
	c.reset()
	c.xs = []float64{1, 2, 3, 4}
	c.ys = []float64{val, val, val, val}
	return nil
}

func (c *bddContext) cuandoCargoElDataset() error {
	if c.csvPath != "" {
		c.ds, c.err = ols.LoadCSV(c.csvPath)
	} else if c.rawCSV != "" {
		c.ds, c.err = ols.ParseCSV(strings.NewReader(c.rawCSV))
	} else {
		c.ds, c.err = ols.NewDataset("horas", "nota", c.xs, c.ys)
	}
	return nil
}

func (c *bddContext) cuandoEjecutoAjusteMCO() error {
	if err := c.cuandoCargoElDataset(); err != nil {
		return err
	}
	if c.err != nil {
		return c.err
	}
	c.res, c.err = ols.Fit(c.ds)
	return nil
}

func (c *bddContext) entoncesCargaObservaciones(want int) error {
	if c.err != nil {
		return fmt.Errorf("error inesperado: %v", c.err)
	}
	if len(c.ds.Observations) != want {
		return fmt.Errorf("esperaba %d observaciones, obtuve %d", want, len(c.ds.Observations))
	}
	return nil
}

func (c *bddContext) entoncesReportaError(substr string) error {
	if c.err == nil {
		return fmt.Errorf("esperaba error conteniendo %q, pero no hubo error", substr)
	}
	if !strings.Contains(c.err.Error(), substr) {
		return fmt.Errorf("error %q no contiene %q", c.err.Error(), substr)
	}
	return nil
}

func (c *bddContext) entoncesMediasSon(mx, my float64) error {
	if math.Abs(c.res.MeanX-mx) > 1e-9 || math.Abs(c.res.MeanY-my) > 1e-9 {
		return fmt.Errorf("medias esperadas (%.4f, %.4f), obtenidas (%.6f, %.6f)", mx, my, c.res.MeanX, c.res.MeanY)
	}
	return nil
}

func (c *bddContext) entoncesSumatoriasSon(sxy, sxx float64) error {
	if math.Abs(c.res.SumDXDY-sxy) > 1e-9 || math.Abs(c.res.SumDX2-sxx) > 1e-9 {
		return fmt.Errorf("sumatorias esperadas (%.4f, %.4f), obtenidas (%.6f, %.6f)", sxy, sxx, c.res.SumDXDY, c.res.SumDX2)
	}
	return nil
}

func (c *bddContext) entoncesParametrosSon(b1, b0 float64) error {
	if math.Abs(c.res.Beta1-b1) > 1e-9 || math.Abs(c.res.Beta0-b0) > 1e-9 {
		return fmt.Errorf("parámetros esperados (%.4f, %.4f), obtenidos (%.12f, %.12f)", b1, b0, c.res.Beta1, c.res.Beta0)
	}
	return nil
}

func (c *bddContext) entoncesMetricasErrorSon(sce, sct, mse float64) error {
	if math.Abs(c.res.SCE-sce) > 1e-9 || math.Abs(c.res.SCT-sct) > 1e-9 || math.Abs(c.res.MSE-mse) > 1e-9 {
		return fmt.Errorf("esperado SCE=%.2f SCT=%.2f MSE=%.2f; obtenido %.4f %.4f %.4f", sce, sct, mse, c.res.SCE, c.res.SCT, c.res.MSE)
	}
	return nil
}

func (c *bddContext) entoncesR2Es(want, tol float64) error {
	if !c.res.R2Defined || c.res.R2 == nil {
		return fmt.Errorf("esperaba R2 definido, pero fue nil")
	}
	if math.Abs(*c.res.R2-want) > tol {
		return fmt.Errorf("esperaba R2=%.4f (±%.4f), obtenido %.6f", want, tol, *c.res.R2)
	}
	return nil
}

func (c *bddContext) entoncesPrediccionParaXEs(x, want float64) error {
	p := c.res.Predict(x, 11.0)
	if math.Abs(p.YHat-want) > 1e-9 {
		return fmt.Errorf("esperaba Predict(%.2f)=%.4f, obtenido %.9f", x, want, p.YHat)
	}
	return nil
}

func (c *bddContext) entoncesSCEEs(want float64) error {
	if math.Abs(c.res.SCE-want) > 1e-9 {
		return fmt.Errorf("esperaba SCE=%.4f, obtenido %.9f", want, c.res.SCE)
	}
	return nil
}

func (c *bddContext) entoncesSistemaInformaR2(msg string) error {
	if c.res.R2Message != msg {
		return fmt.Errorf("esperaba %q, obtenido %q", msg, c.res.R2Message)
	}
	return nil
}

func (c *bddContext) cuandoSolicitoExplicacionLLM(x, th float64) error {
	if err := c.cuandoCargoElDataset(); err != nil {
		return err
	}
	xs := make([]float64, len(c.ds.Observations))
	ys := make([]float64, len(c.ds.Observations))
	for i, o := range c.ds.Observations {
		xs[i], ys[i] = o.X, o.Y
	}
	orch := llm.NewOrchestrator()
	c.llmResp, c.err = orch.Explain(context.Background(), llm.ExplainRequest{
		XName:     c.ds.XName,
		YName:     c.ds.YName,
		X:         xs,
		Y:         ys,
		PredictX:  &x,
		Threshold: &th,
		Question:  "Explica paso a paso el modelo MCO y predice",
	})
	if c.err != nil {
		return c.err
	}
	c.fidelity = c.llmResp.Fidelity
	return nil
}

func (c *bddContext) entoncesInvocaHerramientas(n int) error {
	if len(c.llmResp.ToolCalls) != n {
		return fmt.Errorf("esperaba %d tool calls, obtuvo %d", n, len(c.llmResp.ToolCalls))
	}
	return nil
}

func (c *bddContext) entoncesFidelidadEs(want string) error {
	expected := want == "verdadera"
	if c.fidelity.Verified != expected {
		return fmt.Errorf("esperaba fidelidad=%v, obtuvo %v (faltantes: %v)", expected, c.fidelity.Verified, c.fidelity.MissingMetrics)
	}
	return nil
}

func (c *bddContext) entoncesExplicacionIncluye(substr string) error {
	if !strings.Contains(c.llmResp.Explanation, substr) {
		return fmt.Errorf("la explicación no contiene %q", substr)
	}
	return nil
}

func (c *bddContext) entoncesProbabilidadMayorA50() error {
	if c.llmResp.Prediction == nil || c.llmResp.Prediction.ProbAbove <= 0.5 {
		return fmt.Errorf("esperaba P(aprobar) > 0.5, obtuvo %+v", c.llmResp.Prediction)
	}
	return nil
}

func (c *bddContext) cuandoAuditoAlucinacion(b1, b0 float64) error {
	if err := c.cuandoEjecutoAjusteMCO(); err != nil {
		return err
	}
	fake := fmt.Sprintf("La pendiente es %.1f y el intercepto es %.1f con R2=0.10", b1, b0)
	c.fidelity = llm.VerifyFidelity(fake, c.res, nil)
	return nil
}

func (c *bddContext) cuandoEntrenoPerceptron(lr float64, epochs int) error {
	if err := c.cuandoCargoElDataset(); err != nil {
		return err
	}
	c.gdResult = ols.RunGradientDescent(c.ds, lr, epochs)
	return nil
}

func (c *bddContext) entoncesGDConverge(b1, b0 float64) error {
	if c.gdResult.Diverged {
		return fmt.Errorf("esperaba convergencia, pero divergió")
	}
	if math.Abs(c.gdResult.FinalW-b1) > 0.05 || math.Abs(c.gdResult.FinalB-b0) > 0.05 {
		return fmt.Errorf("GD fuera de rango: w=%.4f b=%.4f", c.gdResult.FinalW, c.gdResult.FinalB)
	}
	return nil
}

func (c *bddContext) entoncesGDDiverge(lr float64) error {
	c.gdDiverge = ols.RunGradientDescent(c.ds, lr, 200)
	if !c.gdDiverge.Diverged {
		return fmt.Errorf("esperaba divergencia con lr=%.2f", lr)
	}
	return nil
}

func TestFeaturesBDD(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	ctx := &bddContext{}

	suite := godog.TestSuite{
		ScenarioInitializer: func(sc *godog.ScenarioContext) {
			sc.Step(`^el archivo CSV "([^"]*)"$`, ctx.dadoElArchivoCSV)
			sc.Step(`^un CSV con una sola observación$`, ctx.dadoUnCSVConUnaSolaObservacion)
			sc.Step(`^un CSV con el valor "([^"]*)" en la columna "([^"]*)"$`, ctx.dadoUnCSVConValorNoNumerico)
			sc.Step(`^un conjunto de datos donde todos los valores de X son iguales$`, ctx.dadoXConstante)
			sc.Step(`^puntos perfectamente colineales Y = 2\*X$`, ctx.dadoPuntosColineales)
			sc.Step(`^que todos los valores de Y son iguales a (\d+(?:\.\d+)?)$`, ctx.dadoYConstante)
			sc.Step(`^cargo el dataset para regresión lineal$`, ctx.cuandoCargoElDataset)
			sc.Step(`^ejecuto el ajuste determinístico por MCO$`, ctx.cuandoEjecutoAjusteMCO)
			sc.Step(`^el sistema carga (\d+) observaciones válidas$`, ctx.entoncesCargaObservaciones)
			sc.Step(`^el sistema reporta el error "([^"]*)"$`, ctx.entoncesReportaError)
			sc.Step(`^X̄ es (\d+(?:\.\d+)?) y Ȳ es (\d+(?:\.\d+)?)$`, ctx.entoncesMediasSon)
			sc.Step(`^Σ\(X−X̄\)\(Y−Ȳ\) es (\d+(?:\.\d+)?) y Σ\(X−X̄\)2 es (\d+(?:\.\d+)?)$`, ctx.entoncesSumatoriasSon)
			sc.Step(`^β1 es (\d+(?:\.\d+)?) y β0 es (\d+(?:\.\d+)?) con precisión menor a 1e-9$`, ctx.entoncesParametrosSon)
			sc.Step(`^SCE es (\d+(?:\.\d+)?), SCT es (\d+(?:\.\d+)?) y MSE es (\d+(?:\.\d+)?)$`, ctx.entoncesMetricasErrorSon)
			sc.Step(`^R2 es (\d+(?:\.\d+)?) con tolerancia de (\d+(?:\.\d+)?)$`, ctx.entoncesR2Es)
			sc.Step(`^la predicción para X = (\d+(?:\.\d+)?) es (\d+(?:\.\d+)?)$`, ctx.entoncesPrediccionParaXEs)
			sc.Step(`^SCE es (\d+(?:\.\d+)?)$`, ctx.entoncesSCEEs)
			sc.Step(`^el sistema informa "([^"]*)"$`, ctx.entoncesSistemaInformaR2)
			sc.Step(`^solicito al asistente LLM explicar paso a paso y predecir para X = (\d+(?:\.\d+)?) con umbral (\d+(?:\.\d+)?)$`, ctx.cuandoSolicitoExplicacionLLM)
			sc.Step(`^el asistente invoca (\d+) herramientas determinísticas$`, ctx.entoncesInvocaHerramientas)
			sc.Step(`^la auditoría de fidelidad numérica es (verdadera|falsa)$`, ctx.entoncesFidelidadEs)
			sc.Step(`^la explicación incluye la ecuación "([^"]*)"$`, ctx.entoncesExplicacionIncluye)
			sc.Step(`^la predicción probabilística tiene probabilidad de aprobar mayor al 50%$`, ctx.entoncesProbabilidadMayorA50)
			sc.Step(`^audito una explicación LLM alucinada con pendiente (\d+(?:\.\d+)?) e intercepto (\d+(?:\.\d+)?)$`, ctx.cuandoAuditoAlucinacion)
			sc.Step(`^entreno el perceptrón con learning_rate (\d+(?:\.\d+)?) y (\d+) épocas$`, ctx.cuandoEntrenoPerceptron)
			sc.Step(`^el entrenamiento converge cerca de β1 = (\d+(?:\.\d+)?) y β0 = (\d+(?:\.\d+)?)$`, ctx.entoncesGDConverge)
			sc.Step(`^con learning_rate (\d+(?:\.\d+)?) el entrenamiento diverge$`, ctx.entoncesGDDiverge)
		},
		Options: &godog.Options{
			Format:   "pretty",
			Paths:    []string{"features"},
			TestingT: t,
		},
	}

	if suite.Run() != 0 {
		t.Fatal("fallaron escenarios BDD Gherkin")
	}
}
