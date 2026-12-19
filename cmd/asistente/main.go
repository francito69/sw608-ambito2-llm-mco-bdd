package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"strconv"

	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/api"
	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/llm"
	"github.com/francito69/sw608-ambito2-llm-mco-bdd/internal/ols"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "serve" {
		runServe(os.Args[2:])
		return
	}
	args := os.Args[1:]
	if len(args) > 0 && (args[0] == "explain" || args[0] == "predict") {
		args = args[1:]
	}
	runCLI(args)
}

func runServe(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	port := fs.Int("port", 8080, "Puerto HTTP para la API local")
	_ = fs.Parse(args)

	orch := llm.NewOrchestrator()
	apiHandler := api.NewHandler(orch)

	mux := http.NewServeMux()
	mux.Handle("/api/", apiHandler)
	if info, err := os.Stat("web"); err == nil && info.IsDir() {
		mux.Handle("/", http.FileServer(http.Dir("web")))
	}

	addr := fmt.Sprintf(":%d", *port)
	fmt.Printf("SW608U Ámbito 2 API + Asistente LLM escuchando en http://localhost%s\n", addr)
	if err := http.ListenAndServe(addr, mux); err != nil {
		fmt.Fprintf(os.Stderr, "error al iniciar servidor: %v\n", err)
		os.Exit(1)
	}
}

func runCLI(args []string) {
	fs := flag.NewFlagSet("asistente", flag.ExitOnError)
	inputPath := fs.String("input", "data/estudiantes.csv", "Ruta al archivo CSV de entrada")
	predictStr := fs.String("predict", "", "Valor X para inferencia probabilística (ej. 5)")
	threshold := fs.Float64("threshold", 11.0, "Umbral para calcular P(Y >= umbral | X)")
	question := fs.String("question", "Explica paso a paso el modelo MCO, MSE, R2 e inferencia", "Consulta al asistente LLM")
	asJSON := fs.Bool("json", false, "Emitir salida completa en formato JSON")
	_ = fs.Parse(args)

	ds, err := ols.LoadCSV(*inputPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	xs := make([]float64, len(ds.Observations))
	ys := make([]float64, len(ds.Observations))
	for i, o := range ds.Observations {
		xs[i] = o.X
		ys[i] = o.Y
	}

	var predX *float64
	if *predictStr != "" {
		v, err := strconv.ParseFloat(*predictStr, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: --predict inválido (%q): %v\n", *predictStr, err)
			os.Exit(1)
		}
		predX = &v
	}

	th := *threshold
	orch := llm.NewOrchestrator()
	resp, err := orch.Explain(context.Background(), llm.ExplainRequest{
		XName:     ds.XName,
		YName:     ds.YName,
		X:         xs,
		Y:         ys,
		PredictX:  predX,
		Threshold: &th,
		Question:  *question,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(resp)
		return
	}

	fmt.Printf("=== SW608U Ámbito 2 (%s | %s) ===\n", resp.Mode, resp.Model)
	fmt.Printf("Fidelidad Numérica Verificada: %v (Tool calls: %d)\n\n", resp.Fidelity.Verified, len(resp.ToolCalls))
	fmt.Println(resp.Explanation)
}
