package ols

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// Observation represents a single (X, Y) data point.
type Observation struct {
	Index int     `json:"index"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
}

// Dataset holds validated observations and column labels.
type Dataset struct {
	XName        string        `json:"x_name"`
	YName        string        `json:"y_name"`
	Observations []Observation `json:"observations"`
}

// ValidationError provides structured details for HU-01 validation failures.
type ValidationError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Row     int    `json:"row,omitempty"`
	Column  string `json:"column,omitempty"`
}

func (e *ValidationError) Error() string {
	return e.Message
}

// LoadCSV reads and validates a 2-column CSV file (header + numeric rows).
func LoadCSV(path string) (*Dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("no se pudo abrir el archivo %q: %w", path, err)
	}
	defer f.Close()
	return ParseCSV(f)
}

// ParseCSV parses and validates CSV data from any io.Reader.
func ParseCSV(r io.Reader) (*Dataset, error) {
	reader := csv.NewReader(r)
	reader.TrimLeadingSpace = true

	records, err := reader.ReadAll()
	if err != nil {
		return nil, &ValidationError{
			Code:    "INVALID_CSV",
			Message: fmt.Sprintf("error de formato CSV: %v", err),
		}
	}
	if len(records) == 0 {
		return nil, &ValidationError{
			Code:    "INSUFFICIENT_DATA",
			Message: "Se requieren al menos 2 observaciones",
		}
	}

	header := records[0]
	if len(header) < 2 {
		return nil, &ValidationError{
			Code:    "INVALID_HEADER",
			Message: "el CSV debe contener exactamente 2 columnas (X, Y)",
		}
	}

	xName := strings.TrimSpace(header[0])
	yName := strings.TrimSpace(header[1])
	if xName == "" {
		xName = "X"
	}
	if yName == "" {
		yName = "Y"
	}

	var xs, ys []float64
	for i := 1; i < len(records); i++ {
		row := records[i]
		csvRowNum := i + 1 // 1-based line number including header
		if len(row) == 0 || (len(row) == 1 && strings.TrimSpace(row[0]) == "") {
			continue
		}
		if len(row) < 2 {
			return nil, &ValidationError{
				Code:    "MISSING_COLUMN",
				Message: fmt.Sprintf("fila %d incompleta: se requieren columnas %q y %q", csvRowNum, xName, yName),
				Row:     csvRowNum,
				Column:  yName,
			}
		}

		rawX := strings.TrimSpace(row[0])
		xVal, err := strconv.ParseFloat(rawX, 64)
		if err != nil || math.IsNaN(xVal) || math.IsInf(xVal, 0) {
			return nil, &ValidationError{
				Code:    "NON_NUMERIC",
				Message: fmt.Sprintf("valor no numérico %q en fila %d, columna %q", rawX, csvRowNum, xName),
				Row:     csvRowNum,
				Column:  xName,
			}
		}

		rawY := strings.TrimSpace(row[1])
		yVal, err := strconv.ParseFloat(rawY, 64)
		if err != nil || math.IsNaN(yVal) || math.IsInf(yVal, 0) {
			return nil, &ValidationError{
				Code:    "NON_NUMERIC",
				Message: fmt.Sprintf("valor no numérico %q en fila %d, columna %q", rawY, csvRowNum, yName),
				Row:     csvRowNum,
				Column:  yName,
			}
		}

		xs = append(xs, xVal)
		ys = append(ys, yVal)
	}

	return NewDataset(xName, yName, xs, ys)
}

// NewDataset constructs a validated Dataset enforcing HU-01 invariants.
func NewDataset(xName, yName string, xs, ys []float64) (*Dataset, error) {
	if len(xs) != len(ys) {
		return nil, &ValidationError{
			Code:    "LENGTH_MISMATCH",
			Message: fmt.Sprintf("cantidad desigual de valores: X tiene %d y Y tiene %d", len(xs), len(ys)),
		}
	}
	if len(xs) < 2 {
		return nil, &ValidationError{
			Code:    "INSUFFICIENT_DATA",
			Message: "Se requieren al menos 2 observaciones",
		}
	}
	if xName == "" {
		xName = "horas"
	}
	if yName == "" {
		yName = "nota"
	}

	obs := make([]Observation, len(xs))
	var sumX float64
	for i := range xs {
		if math.IsNaN(xs[i]) || math.IsInf(xs[i], 0) {
			return nil, &ValidationError{
				Code:    "NON_NUMERIC",
				Message: fmt.Sprintf("valor no numérico en fila %d, columna %q", i+1, xName),
				Row:     i + 1,
				Column:  xName,
			}
		}
		if math.IsNaN(ys[i]) || math.IsInf(ys[i], 0) {
			return nil, &ValidationError{
				Code:    "NON_NUMERIC",
				Message: fmt.Sprintf("valor no numérico en fila %d, columna %q", i+1, yName),
				Row:     i + 1,
				Column:  yName,
			}
		}
		obs[i] = Observation{Index: i + 1, X: xs[i], Y: ys[i]}
		sumX += xs[i]
	}

	meanX := sumX / float64(len(xs))
	var sumSqX float64
	for _, o := range obs {
		d := o.X - meanX
		sumSqX += d * d
	}
	if sumSqX == 0 {
		return nil, &ValidationError{
			Code:    "ZERO_VARIANCE_X",
			Message: "Σ(X−X̄)2 = 0, no se puede calcular la pendiente",
		}
	}

	return &Dataset{
		XName:        xName,
		YName:        yName,
		Observations: obs,
	}, nil
}

// IsValidationCode checks if err is a *ValidationError with the given code.
func IsValidationCode(err error, code string) bool {
	var ve *ValidationError
	if errors.As(err, &ve) {
		return ve.Code == code
	}
	return false
}
