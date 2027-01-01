package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode"

	"gopkg.in/yaml.v3"
)

// --- Config structures ---

type DatasetConfig struct {
	FilenamePattern string   `yaml:"filename_pattern"`
	ProblemColumns  []string `yaml:"problem_columns"`
	AnswerColumns   []string `yaml:"answer_columns"`
	OptionColumns   []string `yaml:"option_columns"`
	Prompt          string   `yaml:"prompt"`
	ExtractRegex    string   `yaml:"extract_regex"`
	CompareMode     string   `yaml:"compare_mode"` // exact / normalized / case_insensitive
}

type Config struct {
	Datasets map[string]*DatasetConfig `yaml:"datasets"`
}

// --- Runtime config cache ---

var globalConfig *Config
var compiledRegex map[string]*regexp.Regexp

func loadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read config file: %v", err)
	}
	var cfg Config
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse config file: %v", err)
	}
	return &cfg, nil
}

func compileRegexes(cfg *Config) map[string]*regexp.Regexp {
	m := make(map[string]*regexp.Regexp)
	for name, dc := range cfg.Datasets {
		if dc.ExtractRegex != "" {
			re, err := regexp.Compile(dc.ExtractRegex)
			if err != nil {
				fmt.Fprintf(os.Stderr, "warning: regex compile failed for type %s: %v\n", name, err)
				continue
			}
			m[name] = re
		}
	}
	return m
}

// --- Data structures ---

type Question struct {
	RowNumber int      // 1-indexed CSV row number of this question (header = row 1); stable across runs even if the CSV contains blank rows
	Raw       []string // raw CSV row (unused, keep for future)
	Problem   string   // problem text
	Options   []string // multiple-choice options (choice type only)
	Answers   []string // correct answers (all matched answer_columns values, any match counts as correct)
	Dataset   string   // source dataset name
	RawNoAns  string   // raw CSV row with answer columns removed (sent to LLM)
	HeaderCSV string   // CSV header with answer columns removed (helps LLM understand columns)
}

type ResultRecord struct {
	Dataset          string   `json:"dataset"`
	QuestionID       int      `json:"question_id"`
	Problem          string   `json:"problem"`
	CorrectAns       string   `json:"correct_answer"`
	Model            string   `json:"model"`
	Temperature      *float64 `json:"temperature,omitempty"`
	TopP             *float64 `json:"top_p,omitempty"`
	TopK             *int     `json:"top_k,omitempty"`
	MinP             *float64 `json:"min_p,omitempty"`
	ReasoningEffort  string   `json:"reasoning_effort,omitempty"`
	ExtraBody        string   `json:"extra_body,omitempty"`
	MaxTokens        int      `json:"max_tokens,omitempty"`
	BaseURL          string   `json:"base_url"`
	ModelAns         string   `json:"model_answer"`
	Extracted        string   `json:"extracted_answer"`
	Correct          *bool    `json:"correct,omitempty"` // nil means not judged, needs manual check
	RetryCount       int      `json:"retry_count"`
	Error            string   `json:"error,omitempty"`
	PromptTokens     int      `json:"prompt_tokens,omitempty"`
	CompletionTokens int      `json:"completion_tokens,omitempty"`
	FinishReason     string   `json:"finish_reason,omitempty"`
	TTFTMs           float64  `json:"ttft_ms,omitempty"`
	LatencyMs        float64  `json:"latency_ms,omitempty"`
	PrefillTPS       float64  `json:"prefill_tps,omitempty"`
	DecodeTPS        float64  `json:"decode_tps,omitempty"`
	Timestamp        string   `json:"timestamp"`
}

type SamplingParams struct {
	Temperature     *float64
	TopP            *float64
	TopK            *int
	MinP            *float64
	ReasoningEffort string
	ExtraBody       map[string]any
	ExtraBodyRaw    string
}

type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type APIMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type APICallResult struct {
	Content          string
	PromptTokens     int
	CompletionTokens int
	FinishReason     string
	TTFTMs           float64
	LatencyMs        float64
	PrefillTPS       float64
	DecodeTPS        float64
}

func main() {
	// CLI parameters
	dataset := flag.String("dataset", "", "CSV file path (e.g. AIME_2026.csv)")
	offset := flag.String("offset", "1", "Start CSV row or question IDs (1-indexed, header = row 1), supports: single(1), comma-separated(50,51,53), range(127-133); mixed(50,51,127-133,33)")
	count := flag.Int("count", 0, "Process only N questions (0=all)")
	random := flag.Int("random", 0, "Randomly pick N questions (0=sequential all)")
	appendFile := flag.String("append", "", "Append mode: read success records from the given results file, skip successful ones")
	rejudge := flag.String("rejudge", "", "Re-judge a results file in place (path to results file, no API call)")
	apiKey := flag.String("api-key", os.Getenv("OPENAI_API_KEY"), "OpenAI API Key (default: $OPENAI_API_KEY if set)")
	apiKeyFile := flag.String("api-key-file", "", "Read API key from a file (overrides -api-key and $OPENAI_API_KEY)")
	baseURL := flag.String("base-url", envOr("OPENAI_BASE_URL", "https://api.openai.com/v1"), "API base URL (default: $OPENAI_BASE_URL, else https://api.openai.com/v1)")
	model := flag.String("model", "gpt-4o", "Model name")
	tempStr := flag.String("temp", "", "Temperature (empty = use model default)")
	topPStr := flag.String("top-p", "", "top_p sampling parameter (empty = server default)")
	topKStr := flag.String("top-k", "", "top_k sampling parameter (empty = server default)")
	minPStr := flag.String("min-p", "", "min_p sampling parameter (empty = server default)")
	reasoningEffort := flag.String("reasoning-effort", "", "Reasoning effort level, e.g. low/medium/high/none (empty = omit)")
	extraBodyStr := flag.String("extra-body", "", "Extra JSON object merged into request body, e.g. '{\"chat_template_kwargs\":{\"enable_thinking\":false}}'")
	maxTokens := flag.Int("max-tokens", 0, "Max tokens in response (0=server default)")
	dsType := flag.String("t", "", "Test type: aime/math mmlu/choice fillin(FillInEval), leave empty for auto-detect")
	debugLevel := flag.Int("d", 0, "Debug level: 0=off, 1=print API request/response JSON")
	timeout := flag.Int("timeout", 0, "API timeout in seconds (0=no limit, default 0)")
	concurrency := flag.Int("c", 1, "Concurrency (number of parallel workers, default 1)")
	flushInterval := flag.Int("flush-interval", 60, "Flush buffered results to disk every N seconds (0=flush immediately after each question, default 60)")
	stream := flag.Bool("stream", false, "Use SSE streaming to measure TTFT, prefill tok/s, and decode tok/s")
	insecure := flag.Bool("insecure", false, "Skip TLS certificate verification (for self-signed HTTPS endpoints)")
	outFlag := flag.String("o", "", "Output results file path (directory and/or name). If a directory is given (ends with / or exists as a dir), the default filename is used inside it; if a full path is given, it is used as-is. Default: <dataset>_<model>_<timestamp>.txt in current directory")
	configFile := flag.String("config", "config.yaml", "Config file path (alias: -f)")
	shortConfig := flag.String("f", "", "Config file path (short for -config, overrides -config if both set)")
	flag.Parse()

	// -f overrides -config
	if *shortConfig != "" {
		*configFile = *shortConfig
	}

	// API key resolution: -api-key-file > -api-key (which already defaults to $OPENAI_API_KEY)
	if *apiKeyFile != "" {
		keyData, err := os.ReadFile(*apiKeyFile)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: failed to read api key file %s: %v\n", *apiKeyFile, err)
			os.Exit(1)
		}
		*apiKey = strings.TrimSpace(string(keyData))
	}

	// Load config (needed for both rejudge and normal modes)
	cfg, err := loadConfig(*configFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	globalConfig = cfg
	compiledRegex = compileRegexes(cfg)

	// rejudge mode: locally re-extract and re-judge records from a results file (no API call)
	if *rejudge != "" {
		runRejudge(*rejudge)
		return
	}

	// resultsFile: local variable, set by -append or auto-generated
	resultsFile := ""

	// Parse sampling parameters & extra-body
	var tempPtr, topPPtr, minPPtr *float64
	var topKPtr *int
	if *tempStr != "" {
		t, err := strconv.ParseFloat(*tempStr, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: invalid -temp value: %s\n", *tempStr)
			os.Exit(1)
		}
		tempPtr = &t
	}
	if *topPStr != "" {
		v, err := strconv.ParseFloat(*topPStr, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: invalid -top-p value: %s\n", *topPStr)
			os.Exit(1)
		}
		topPPtr = &v
	}
	if *topKStr != "" {
		v, err := strconv.Atoi(*topKStr)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: invalid -top-k value: %s\n", *topKStr)
			os.Exit(1)
		}
		topKPtr = &v
	}
	if *minPStr != "" {
		v, err := strconv.ParseFloat(*minPStr, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: invalid -min-p value: %s\n", *minPStr)
			os.Exit(1)
		}
		minPPtr = &v
	}
	var extraBodyMap map[string]any
	if strings.TrimSpace(*extraBodyStr) != "" {
		if err := json.Unmarshal([]byte(*extraBodyStr), &extraBodyMap); err != nil {
			fmt.Fprintf(os.Stderr, "error: invalid -extra-body JSON object: %v\n", err)
			os.Exit(1)
		}
	}
	sampling := SamplingParams{
		Temperature:     tempPtr,
		TopP:            topPPtr,
		TopK:            topKPtr,
		MinP:            minPPtr,
		ReasoningEffort: strings.TrimSpace(*reasoningEffort),
		ExtraBody:       extraBodyMap,
		ExtraBodyRaw:    strings.TrimSpace(*extraBodyStr),
	}

	if *apiKey == "" {
		fmt.Println("Usage: csv_bench -dataset <csv> -api-key <key> [options]")
		fmt.Println("")
		fmt.Println("Dataset:")
		fmt.Println("  -dataset    CSV file path")
		fmt.Println("  -offset     Start CSV row or question IDs (1-indexed, header = row 1), supports:")
		fmt.Println("              single: 1          → start from CSV row 1 (first data row)")
		fmt.Println("              list:   50,51,53   → only these three CSV rows")
		fmt.Println("              range:  127-133    → CSV rows 127 to 133")
		fmt.Println("              mixed:  50,127-133,33 → combine above")
		fmt.Println("  -count N    Process only N questions (0=all)")
		fmt.Println("  -random N   Randomly pick N questions")
		fmt.Println("  -append <file>  Read success records from <file>, skip successful ones")
		fmt.Println("                  validates dataset and model match")
		fmt.Println("              fill mode (-count/-random): actual count = N - already succeeded")
		fmt.Println("              explicit mode (-offset list/range): complete all offset-specified questions")
		fmt.Println("")
		fmt.Println("Re-judge (no API call, no -api-key needed):")
		fmt.Println("  -rejudge <file>  Re-extract and re-judge answers in a results file in place")
		fmt.Println("")
		fmt.Println("API:")
		fmt.Println("  -api-key    API key")
		fmt.Println("  -base-url   API URL (default https://api.openai.com/v1)")
		fmt.Println("  -model      Model name (default gpt-4o)")
		fmt.Println("  -temp       Temperature (empty = use model default)")
		fmt.Println("  -top-p      top_p sampling parameter (empty = server default)")
		fmt.Println("  -top-k      top_k sampling parameter (empty = server default)")
		fmt.Println("  -min-p      min_p sampling parameter (empty = server default)")
		fmt.Println("  -reasoning-effort  Reasoning effort level, e.g. low/medium/high/none")
		fmt.Println("  -extra-body Extra JSON object merged into request body (e.g. chat_template_kwargs, min_k)")
		fmt.Println("  -max-tokens Max output tokens (0=server default, default 0)")
		fmt.Println("  -t          Test type: aime/math mmlu/choice fillin(FillInEval), leave empty for auto-detect")
		fmt.Println("  -d N        Debug level: 0=off, 1=print API request/response JSON")
		fmt.Println("  -timeout    API timeout in seconds (0=no limit, default 0)")
		fmt.Println("  -c N        Concurrency (parallel workers, default 1)")
		fmt.Println("  -flush-interval N  Batch flush results every N seconds (0=immediate, default 60)")
		fmt.Println("  -stream     Use SSE streaming to measure TTFT, prefill tok/s, and decode tok/s")
		fmt.Println("  -insecure   Skip TLS certificate verification (for self-signed HTTPS)")
		fmt.Println("")
		fmt.Println("Output:")
		fmt.Println("  Results file: <dataset>_<model>_<timestamp>.txt by default")
		fmt.Println("  -o <path>    Custom output path: a directory (e.g. ./out/ or /tmp/res) keeps the")
		fmt.Println("                default filename inside it; a full file path is used as-is")
		fmt.Println("  -append <file> uses the given file as results (read + write)")
		fmt.Println("  -config, -f Config file path (default config.yaml)")
		os.Exit(1)
	}

	if *dataset == "" {
		fmt.Fprintf(os.Stderr, "error: please specify -dataset or -rejudge\n")
		os.Exit(1)
	}

	// Determine append mode from -append flag
	isAppend := *appendFile != ""
	if isAppend {
		resultsFile = *appendFile
	}

	// Set default results file: <dataset_basename>_<model>_<timestamp>.txt
	if resultsFile == "" {
		dsName := sanitizeFilename(*dataset)
		modelName := sanitizeModelName(*model)
		defaultName := dsName + "_" + modelName + "_" + strconv.FormatInt(time.Now().Unix(), 10) + ".txt"
		if *outFlag != "" {
			// -o: if it looks like a directory (ends with / or exists as a dir),
			// put the default filename inside it; otherwise treat it as a full file path.
			isDir := strings.HasSuffix(*outFlag, "/")
			if !isDir {
				if fi, err := os.Stat(*outFlag); err == nil && fi.IsDir() {
					isDir = true
				}
			}
			if isDir {
				resultsFile = *outFlag + defaultName
			} else {
				resultsFile = *outFlag
			}
			// Make sure the parent directory exists (for dir-style -o like ./out/)
			dir := filepath.Dir(resultsFile)
			if dir != "" && dir != "." {
				if err := os.MkdirAll(dir, 0755); err != nil {
					fmt.Fprintf(os.Stderr, "error: failed to create output directory %s: %v\n", dir, err)
					os.Exit(1)
				}
			}
		} else {
			resultsFile = defaultName
		}
	}
	fmt.Printf("Results file: %s\n", resultsFile)

	// -append mode: read existing success records; non-append mode clears the results file
	var successRecords map[int]*ResultRecord // question_id -> record
	if isAppend {
		allRecs := loadAllRecords(resultsFile)
		if len(allRecs) == 0 {
			fmt.Fprintf(os.Stderr, "error: no records found in %s\n", resultsFile)
			os.Exit(1)
		}
		// Validate dataset/model/base_url consistency across ALL records (not just the
		// first one), so records from a different model/dataset mixed into the file are caught.
		for i := range allRecs {
			if allRecs[i].Dataset != *dataset {
				fmt.Fprintf(os.Stderr, "error: -append dataset mismatch: record #%d (question_id %d) in results file has dataset %q but -dataset is %q\n", i+1, allRecs[i].QuestionID, allRecs[i].Dataset, *dataset)
				os.Exit(1)
			}
			if allRecs[i].Model != *model {
				fmt.Fprintf(os.Stderr, "error: -append model mismatch: record #%d (question_id %d) in results file has model %q but -model is %q\n", i+1, allRecs[i].QuestionID, allRecs[i].Model, *model)
				os.Exit(1)
			}
			if allRecs[i].BaseURL != *baseURL {
				fmt.Fprintf(os.Stderr, "error: -append base_url mismatch: record #%d (question_id %d) in results file has base_url %q but -base-url is %q\n", i+1, allRecs[i].QuestionID, allRecs[i].BaseURL, *baseURL)
				os.Exit(1)
			}
		}
		// temperature / max_tokens are recorded per record; differences only affect
		// newly run questions, so they are warnings (not errors) on resume.
		if allRecs[0].Temperature != nil && tempPtr != nil && *allRecs[0].Temperature != *tempPtr {
			fmt.Fprintf(os.Stderr, "Warning: -temp mismatch: results file was produced with temperature %v but -temp is %v (only affects newly run questions)\n", *allRecs[0].Temperature, *tempPtr)
		} else if allRecs[0].Temperature == nil && tempPtr != nil {
			fmt.Fprintf(os.Stderr, "Warning: results file was produced without explicit temperature but -temp is %v (only affects newly run questions)\n", *tempPtr)
		} else if allRecs[0].Temperature != nil && tempPtr == nil {
			fmt.Fprintf(os.Stderr, "Warning: results file was produced with temperature %v but no -temp given this run (only affects newly run questions)\n", *allRecs[0].Temperature)
		}
		if allRecs[0].MaxTokens != *maxTokens {
			fmt.Fprintf(os.Stderr, "Warning: -max-tokens mismatch: results file was produced with max_tokens %d but -max-tokens is %d (only affects newly run questions)\n", allRecs[0].MaxTokens, *maxTokens)
		}

		successRecords = make(map[int]*ResultRecord)
		for i := range allRecs {
			if allRecs[i].ModelAns != "" {
				successRecords[allRecs[i].QuestionID] = &allRecs[i]
			}
		}
		fmt.Printf("Read %d success records from %s (dataset=%s, model=%s)\n", len(successRecords), resultsFile, allRecs[0].Dataset, allRecs[0].Model)
	} else {
		successRecords = make(map[int]*ResultRecord)
		os.Remove(resultsFile)
	}

	// Detect dataset type
	var dsTypeStr string
	if *dsType != "" {
		dsTypeStr = normalizeType(*dsType)
	} else {
		dsTypeStr = detectDatasetType(*dataset)
	}
	// Note: no -t consistency check on resume. The results file records the dataset
	// CSV name (validated above), which already pins down the question bank; re-running
	// with a different -t is allowed and simply re-extracts/re-judges with that type.
	// Validate type exists in config
	if _, ok := cfg.Datasets[dsTypeStr]; !ok {
		if dsTypeStr == "" {
			fmt.Fprintf(os.Stderr, "error: could not auto-detect test type for filename %q — no matching filename_pattern in %s\n", *dataset, *configFile)
		} else {
			fmt.Fprintf(os.Stderr, "error: unknown test type '%s', please configure in %s or specify with -t\n", dsTypeStr, *configFile)
		}
		// List available types
		fmt.Fprintf(os.Stderr, "Available types: ")
		first := true
		for name := range cfg.Datasets {
			if !first {
				fmt.Fprintf(os.Stderr, ", ")
			}
			fmt.Fprintf(os.Stderr, "%s", name)
			first = false
		}
		fmt.Fprintln(os.Stderr)
		os.Exit(1)
	}
	fmt.Printf("Dataset type: %s\n", dsTypeStr)

	// Load questions (needs dsTypeStr for correct column detection)
	questions, err := loadQuestions(*dataset, dsTypeStr)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to load CSV: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Loaded %d questions\n", len(questions))

	// Build the question_id -> question slice index map. question_id is the real
	// CSV row number (header = row 1), so blank rows in the CSV do not shift IDs.
	qIdxByID := make(map[int]int, len(questions))
	for i, q := range questions {
		qIdxByID[q.RowNumber] = i
	}

	// Determine question indices to process
	// Parse offset
	offsetIndices := parseOffset(*offset)
	indices, unknownQIDs := selectQuestions(questions, qIdxByID, offsetIndices, *count, *random, successRecords, *offset)
	if isAppend && len(unknownQIDs) > 0 {
		fmt.Fprintf(os.Stderr, "Warning: %d record(s) in the results file have no matching question in the CSV (e.g. qid %v); they are kept in the file but not counted as completed\n", len(unknownQIDs), unknownQIDs[:min(len(unknownQIDs), 5)])
	}
	if len(indices) == 0 {
		fmt.Println("No questions to process")
		return
	}
	// Print skipped question IDs in append mode
	if isAppend && len(successRecords) > 0 {
		skippedQIDs := make([]int, 0)
		for qid := range successRecords {
			if _, ok := qIdxByID[qid]; ok {
				skippedQIDs = append(skippedQIDs, qid)
			}
		}
		sort.Slice(skippedQIDs, func(i, j int) bool { return skippedQIDs[i] < skippedQIDs[j] })
		// Truncate long lists so a huge results file does not flood the terminal
		if len(skippedQIDs) > 200 {
			fmt.Printf("Skipping %d already-done questions (CSV rows: %v ... and %d more)\n", len(skippedQIDs), skippedQIDs[:200], len(skippedQIDs)-200)
		} else {
			fmt.Printf("Skipping %d already-done questions (CSV rows: %v)\n", len(skippedQIDs), skippedQIDs)
		}
	}
	if *concurrency < 1 {
		*concurrency = 1
	}
	if *concurrency > len(indices) {
		*concurrency = len(indices)
	}
	fmt.Printf("Will process %d questions (concurrency=%d, stream=%v, flush-interval=%ds)\n", len(indices), *concurrency, *stream, *flushInterval)

	// Process questions using a worker pool + single collector goroutine
	client := makeHTTPClient(*timeout, *concurrency, *insecure)
	dc := cfg.Datasets[dsTypeStr]
	re := compiledRegex[dsTypeStr]

	ctx, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	runStart := time.Now()
	jobsCh := make(chan int, len(indices))
	for _, idx := range indices {
		jobsCh <- idx
	}
	close(jobsCh)

	resultsCh := make(chan ResultRecord, *concurrency*2)

	var wg sync.WaitGroup
	for w := 0; w < *concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobsCh {
				if ctx.Err() != nil {
					return
				}
				q := questions[idx]
				questionID := q.RowNumber // real CSV row number (header = row 1)
				correctAnsStr := strings.Join(q.Answers, "; ")

				record := ResultRecord{
					Dataset:         *dataset,
					QuestionID:      questionID,
					Problem:         q.Problem,
					CorrectAns:      correctAnsStr,
					Model:           *model,
					Temperature:     sampling.Temperature,
					TopP:            sampling.TopP,
					TopK:            sampling.TopK,
					MinP:            sampling.MinP,
					ReasoningEffort: sampling.ReasoningEffort,
					ExtraBody:       sampling.ExtraBodyRaw,
					MaxTokens:       *maxTokens,
					BaseURL:         *baseURL,
				}

				// API call (with retry)
				var callRes APICallResult
				lastErr := ""
				for retry := 0; retry < 3; retry++ {
					if ctx.Err() != nil {
						return
					}
					if retry > 0 {
						waitDur := time.Duration(retry+1) * 2 * time.Second
						select {
						case <-time.After(waitDur):
						case <-ctx.Done():
							return
						}
					}
					prompt := buildPrompt(dc, dsTypeStr, q)
					res, err := callAPI(ctx, client, *baseURL, *apiKey, *model, prompt, sampling, *maxTokens, *stream, *debugLevel)
					if err != nil {
						if ctx.Err() != nil {
							return
						}
						lastErr = err.Error()
						continue
					}
					if strings.TrimSpace(res.Content) == "" {
						lastErr = "API returned empty content"
						continue
					}
					callRes = res
					record.RetryCount = retry
					break
				}

				record.Timestamp = time.Now().Format(time.RFC3339Nano)
				record.ModelAns = callRes.Content
				record.PromptTokens = callRes.PromptTokens
				record.CompletionTokens = callRes.CompletionTokens
				record.FinishReason = callRes.FinishReason
				record.TTFTMs = callRes.TTFTMs
				record.LatencyMs = callRes.LatencyMs
				record.PrefillTPS = callRes.PrefillTPS
				record.DecodeTPS = callRes.DecodeTPS

				if callRes.Content == "" {
					record.RetryCount = 3
					record.Error = lastErr
				} else {
					extracted := extractAnswer(callRes.Content, re)
					record.Extracted = extracted
					if extracted != "" {
						correct := false
						for _, ans := range q.Answers {
							if compareAnswer(extracted, ans, dc.CompareMode) {
								correct = true
								break
							}
						}
						record.Correct = &correct
					}
				}

				resultsCh <- record
			}
		}()
	}

	go func() {
		wg.Wait()
		close(resultsCh)
	}()

	// Collector: updates in-memory map, prints clean non-interleaved logs, and flushes on schedule
	var pending []ResultRecord
	var runRecords []ResultRecord
	completed := 0

	flushPending := func(reason string) {
		if len(pending) == 0 {
			return
		}
		appendResultsBatch(resultsFile, pending)
		if *flushInterval > 0 {
			fmt.Printf("\n[Flush] Wrote %d buffered result(s) to %s (%s)\n", len(pending), resultsFile, reason)
		}
		pending = pending[:0]
	}

	var ticker *time.Ticker
	var tickCh <-chan time.Time
	if *flushInterval > 0 {
		ticker = time.NewTicker(time.Duration(*flushInterval) * time.Second)
		defer ticker.Stop()
		tickCh = ticker.C
	}

	interrupted := false
collectLoop:
	for {
		select {
		case record, ok := <-resultsCh:
			if !ok {
				break collectLoop
			}
			completed++
			printRecordProgress(completed, len(indices), record)

			recCopy := record
			successRecords[record.QuestionID] = &recCopy
			runRecords = append(runRecords, record)
			pending = append(pending, record)

			if *flushInterval <= 0 {
				flushPending("immediate")
			}
		case <-tickCh:
			flushPending("periodic")
		case <-ctx.Done():
			if !interrupted {
				interrupted = true
				fmt.Fprintf(os.Stderr, "\n[Signal] Interrupted — flushing buffered results and waiting for active workers to stop...\n")
				flushPending("interrupt")
			}
			// Drain any remaining results already produced while workers exit
			for record := range resultsCh {
				completed++
				printRecordProgress(completed, len(indices), record)
				recCopy := record
				successRecords[record.QuestionID] = &recCopy
				runRecords = append(runRecords, record)
				pending = append(pending, record)
			}
			break collectLoop
		}
	}

	flushPending("final")
	wallTime := time.Since(runStart)

	// Write final complete file (overwrite with sorted results)
	writeAllResults(resultsFile, successRecords)

	// Final summary (accuracy + timing/throughput stats)
	printSummary(resultsFile)
	if isAppend {
		allRecords := make([]ResultRecord, 0, len(successRecords))
		hasStream := *stream
		for _, r := range successRecords {
			allRecords = append(allRecords, *r)
			if r.TTFTMs > 0 {
				hasStream = true
			}
		}
		printPerfSummary(allRecords, estimateActiveWallTime(allRecords), 0, hasStream)
	} else {
		printPerfSummary(runRecords, wallTime, *concurrency, *stream)
	}
}

func printRecordProgress(completed, total int, record ResultRecord) {
	fmt.Printf("\n========== Completed %d/%d (CSV row %d) ==========\n", completed, total, record.QuestionID)
	fmt.Printf("Problem: %.200s...\n", record.Problem)
	if record.ModelAns == "" {
		fmt.Printf("  [ERROR] API call failed after 3 retries: %s\n", record.Error)
		return
	}
	// Timing & throughput line
	latSec := record.LatencyMs / 1000.0
	if record.TTFTMs > 0 {
		ttftSec := record.TTFTMs / 1000.0
		fmt.Printf("  Timing: total=%.2fs | TTFT=%.2fs | prefill=%.1f tok/s (%d tok) | decode=%.1f tok/s (%d tok)\n",
			latSec, ttftSec, record.PrefillTPS, record.PromptTokens, record.DecodeTPS, record.CompletionTokens)
	} else {
		fmt.Printf("  Timing: total=%.2fs | prompt=%d tok | output=%d tok | avg_out=%.1f tok/s\n",
			latSec, record.PromptTokens, record.CompletionTokens, record.DecodeTPS)
	}
	if exhausted, reason := isContextExhausted(record); exhausted {
		fmt.Printf("  [WARNING] Context exhausted (%s, total=%d tok = %d prompt + %d output) — possible infinite loop\n",
			reason, record.PromptTokens+record.CompletionTokens, record.PromptTokens, record.CompletionTokens)
	}
	fmt.Printf("  Model answer: %.300s...\n", record.ModelAns)
	fmt.Printf("  Extracted: %q  Expected: %q\n", record.Extracted, record.CorrectAns)
	if record.Correct != nil {
		if *record.Correct {
			fmt.Printf("  [CORRECT]\n")
		} else {
			fmt.Printf("  [WRONG]\n")
		}
	} else {
		fmt.Printf("  [UNCHECKED - cannot extract answer, needs manual check]\n")
		fmt.Printf("  Note: counted as done; use -rejudge if you improve the extraction regex\n")
	}
}

// --- HTTP Client factory ---

func makeHTTPClient(timeoutSec int, concurrency int, insecure bool) *http.Client {
	maxConns := concurrency * 2
	if maxConns < 16 {
		maxConns = 16
	}
	tr := &http.Transport{
		MaxIdleConns:        maxConns,
		MaxIdleConnsPerHost: maxConns,
		IdleConnTimeout:     90 * time.Second,
	}
	if insecure {
		tr.TLSClientConfig = &tls.Config{InsecureSkipVerify: true}
	}
	client := &http.Client{Transport: tr}
	if timeoutSec > 0 {
		client.Timeout = time.Duration(timeoutSec) * time.Second
	}
	return client
}

// --- Rejudge: locally re-extract and re-judge records from a results file (no API call) ---

func runRejudge(resultsFile string) {
	records := loadAllRecords(resultsFile)
	if len(records) == 0 {
		fmt.Fprintf(os.Stderr, "error: no records found in %s\n", resultsFile)
		os.Exit(1)
	}

	// Infer dataset type from the dataset field of the first record
	dsType := detectDatasetType(records[0].Dataset)
	dc := globalConfig.Datasets[dsType]
	if dc == nil {
		fmt.Fprintf(os.Stderr, "error: unknown dataset type '%s' (dataset %q), cannot re-judge\n", dsType, records[0].Dataset)
		os.Exit(1)
	}
	re := compiledRegex[dsType]
	fmt.Printf("Results file: %s (dataset type: %s)\n", resultsFile, dsType)

	// Re-judge each record; dedup by question_id (last record wins), rewrite sorted
	byID := make(map[int]*ResultRecord)
	judged, unextractable, noAnswer := 0, 0, 0
	for i := range records {
		r := records[i]
		if r.ModelAns == "" {
			noAnswer++
		} else if re != nil {
			extracted := extractAnswer(r.ModelAns, re)
			r.Extracted = extracted
			if extracted != "" {
				// CorrectAns may have multiple answers joined by "; ", any match counts as correct
				correct := false
				for _, ans := range strings.Split(r.CorrectAns, "; ") {
					if compareAnswer(extracted, strings.TrimSpace(ans), dc.CompareMode) {
						correct = true
						break
					}
				}
				r.Correct = &correct
				judged++
			} else {
				r.Correct = nil // cannot extract, needs manual check
				unextractable++
			}
		}
		byID[r.QuestionID] = &r
	}

	writeAllResults(resultsFile, byID)
	fmt.Printf("Re-judged %d records: %d judged, %d unextractable (manual check), %d without model answer\n",
		len(records), judged, unextractable, noAnswer)
	printSummary(resultsFile)

	deduped := make([]ResultRecord, 0, len(byID))
	hasStream := false
	for _, r := range byID {
		deduped = append(deduped, *r)
		if r.TTFTMs > 0 {
			hasStream = true
		}
	}
	wallTime := estimateActiveWallTime(deduped)
	printPerfSummary(deduped, wallTime, 0, hasStream)
}

type peakMetrics struct {
	prefillPeakTPS   float64
	prefillPeakConc  int
	decodePeakTPS    float64
	decodePeakConc   int
	totalPeakTPS     float64
	totalPeakConc    int
	totalPeakPrefill float64
	totalPeakDecode  float64
	activePrefillTok      int
	activePrefillSec      float64
	activeDecodeTok       int
	activeDecodeSec       float64
	activeDecodeStreamSec float64
}

type timedSpan struct {
	qid       int
	start     float64
	ttftEnd   float64
	end       float64
	promptTok int
	compTok   int
	prefillR  float64 // promptTok / ttftSec (0 if no TTFT)
	decodeR   float64 // completionTok / decodeSec (0 if no decode)
}

type timeInterval struct {
	a, b float64
}

func maxIntervalOverlap(ivs []timeInterval) int {
	if len(ivs) == 0 {
		return 0
	}
	type ev struct {
		t float64
		d int
	}
	events := make([]ev, 0, len(ivs)*2)
	for _, iv := range ivs {
		if iv.b <= iv.a {
			continue
		}
		events = append(events, ev{iv.a, 1}, ev{iv.b, -1})
	}
	sort.Slice(events, func(i, j int) bool {
		if events[i].t != events[j].t {
			return events[i].t < events[j].t
		}
		// Process ends (-1) before starts (+1) at identical timestamps
		return events[i].d < events[j].d
	})
	cur, mx := 0, 0
	for _, e := range events {
		cur += e.d
		if cur > mx {
			mx = cur
		}
	}
	return mx
}

// computePeakMetrics reconstructs request timelines to find:
//  1. Prefill Peak: max completed prompt tokens/sec over any single-stream or multi-stream
//     contained prefill window (no queue-wait double counting).
//  2. Decode Peak: max aggregate decode tokens/sec over concurrent active decode streams.
//  3. Prefill+Decode Peak: max combined tokens/sec across all prefill and decode windows.
//  4. Active Prefill wall time (union of [start, ttftEnd] intervals, excluding decode-only tail).
func computePeakMetrics(records []ResultRecord) peakMetrics {
	var pm peakMetrics
	var spans []timedSpan
	hasSubsec := false

	for _, r := range records {
		if r.ModelAns == "" || r.LatencyMs <= 0 {
			continue
		}
		ttftSec := 0.0
		if r.TTFTMs > 0 {
			ttftSec = r.TTFTMs / 1000.0
		}
		latSec := r.LatencyMs / 1000.0
		decSec := latSec
		if ttftSec > 0 && latSec > ttftSec {
			decSec = latSec - ttftSec
		}
		ptps := 0.0
		if ttftSec > 0 && r.PromptTokens > 0 {
			ptps = float64(r.PromptTokens) / ttftSec
		}
		dtps := 0.0
		if decSec > 0 && r.CompletionTokens > 0 {
			dtps = float64(r.CompletionTokens) / decSec
		}

		// Always consider single-stream (c=1) peaks directly from monotonic durations
		if ptps > pm.prefillPeakTPS {
			pm.prefillPeakTPS = ptps
			pm.prefillPeakConc = 1
		}
		if dtps > pm.decodePeakTPS {
			pm.decodePeakTPS = dtps
			pm.decodePeakConc = 1
		}
		if dtps > pm.totalPeakTPS {
			pm.totalPeakTPS = dtps
			pm.totalPeakConc = 1
			pm.totalPeakPrefill = 0
			pm.totalPeakDecode = dtps
		}

		if r.Timestamp == "" {
			continue
		}
		endT, err := time.Parse(time.RFC3339Nano, r.Timestamp)
		if err != nil {
			continue
		}
		if strings.Contains(r.Timestamp, ".") {
			hasSubsec = true
		}
		endSec := float64(endT.UnixNano()) / 1e9
		startSec := endSec - latSec
		ttftEnd := startSec + ttftSec
		spans = append(spans, timedSpan{
			qid:       r.QuestionID,
			start:     startSec,
			ttftEnd:   ttftEnd,
			end:       endSec,
			promptTok: r.PromptTokens,
			compTok:   r.CompletionTokens,
			prefillR:  ptps,
			decodeR:   dtps,
		})
	}
	if len(spans) == 0 {
		return pm
	}

	// Legacy RFC3339 timestamps truncate to integer seconds, which can create <1s fake
	// overlaps between sequential jobs on the same worker. Require >=1.0s for multi-stream
	// overlap windows on legacy files; sub-second timestamps allow 50ms windows.
	minMultiDur := 1.0
	if hasSubsec {
		minMultiDur = 0.05
	}

	// 1. Decode sweep: peak aggregate decode rate & decode windows
	type decEv struct {
		t    float64
		dc   int
		rate float64
	}
	var decEvents []decEv
	for _, s := range spans {
		if s.decodeR > 0 && s.end > s.ttftEnd {
			pm.activeDecodeTok += s.compTok
			pm.activeDecodeStreamSec += s.end - s.ttftEnd
			decEvents = append(decEvents,
				decEv{t: s.ttftEnd, dc: 1, rate: s.decodeR},
				decEv{t: s.end, dc: -1, rate: -s.decodeR},
			)
		}
	}
	sort.Slice(decEvents, func(i, j int) bool {
		if decEvents[i].t != decEvents[j].t {
			return decEvents[i].t < decEvents[j].t
		}
		return decEvents[i].dc < decEvents[j].dc
	})

	type decWin struct {
		w0, w1 float64
		rate   float64
		conc   int
	}
	var decWindows []decWin
	curC := 0
	curRate := 0.0
	for i := 0; i+1 < len(decEvents); i++ {
		curC += decEvents[i].dc
		curRate += decEvents[i].rate
		dt := decEvents[i+1].t - decEvents[i].t
		if curC >= 1 && dt > 0 {
			pm.activeDecodeSec += dt
		}
		if curC >= 1 && dt >= minMultiDur {
			decWindows = append(decWindows, decWin{
				w0: decEvents[i].t, w1: decEvents[i+1].t, rate: curRate, conc: curC,
			})
			if curRate > pm.decodePeakTPS {
				pm.decodePeakTPS = curRate
				pm.decodePeakConc = curC
			}
		}
	}

	// Helper: decode tokens & active decode intervals overlapping [w0, w1]
	decodeInWindow := func(w0, w1 float64, contained map[int]bool) (float64, []timeInterval) {
		var dtok float64
		var ivs []timeInterval
		for _, s := range spans {
			if s.decodeR <= 0 || s.end <= s.ttftEnd {
				continue
			}
			ov0 := w0
			if s.ttftEnd > ov0 {
				ov0 = s.ttftEnd
			}
			ov1 := w1
			if s.end < ov1 {
				ov1 = s.end
			}
			if ov1 <= ov0 {
				continue
			}
			if !hasSubsec && !contained[s.qid] {
				if (ov1-ov0) < 1.0 && !(s.ttftEnd <= w0 && s.end >= w0+1.0) {
					continue
				}
			}
			dtok += s.decodeR * (ov1 - ov0)
			ivs = append(ivs, timeInterval{a: ov0, b: ov1})
		}
		return dtok, ivs
	}

	// Collect prefill spans
	var preSpans []timedSpan
	for _, s := range spans {
		if s.prefillR > 0 && s.ttftEnd > s.start {
			preSpans = append(preSpans, s)
			pm.activePrefillTok += s.promptTok
		}
	}

	// Check decode windows for Prefill+Decode Peak
	for _, dw := range decWindows {
		dur := dw.w1 - dw.w0
		var ptok int
		var pIvs []timeInterval
		contained := make(map[int]bool)
		for _, s := range preSpans {
			if s.start >= dw.w0-1e-9 && s.ttftEnd <= dw.w1+1e-9 {
				ptok += s.promptTok
				pIvs = append(pIvs, timeInterval{a: s.start, b: s.ttftEnd})
				contained[s.qid] = true
			}
		}
		prate := float64(ptok) / dur
		trate := prate + dw.rate
		if trate > pm.totalPeakTPS {
			tc := dw.conc
			if len(pIvs) > 0 {
				_, dIvs := decodeInWindow(dw.w0, dw.w1, contained)
				tc = maxIntervalOverlap(append(pIvs, dIvs...))
			}
			pm.totalPeakTPS = trate
			pm.totalPeakConc = tc
			pm.totalPeakPrefill = prate
			pm.totalPeakDecode = dw.rate
		}
	}

	if len(preSpans) == 0 {
		return pm
	}

	// 2. Single-stream prefill windows for Prefill+Decode Peak
	for _, s := range preSpans {
		dur := s.ttftEnd - s.start
		contained := map[int]bool{s.qid: true}
		dtok, dIvs := decodeInWindow(s.start, s.ttftEnd, contained)
		drate := dtok / dur
		trate := s.prefillR + drate
		if trate > pm.totalPeakTPS {
			ivs := append([]timeInterval{{a: s.start, b: s.ttftEnd}}, dIvs...)
			pm.totalPeakTPS = trate
			pm.totalPeakConc = maxIntervalOverlap(ivs)
			pm.totalPeakPrefill = s.prefillR
			pm.totalPeakDecode = drate
		}
	}

	// 3. Group prefill spans into connected clusters -> active prefill duration & multi-stream peaks
	sort.Slice(preSpans, func(i, j int) bool {
		return preSpans[i].start < preSpans[j].start
	})
	type preCluster struct {
		start, end float64
		items      []timedSpan
	}
	var clusters []preCluster
	for _, s := range preSpans {
		if len(clusters) == 0 || s.start > clusters[len(clusters)-1].end {
			clusters = append(clusters, preCluster{
				start: s.start,
				end:   s.ttftEnd,
				items: []timedSpan{s},
			})
		} else {
			last := &clusters[len(clusters)-1]
			if s.ttftEnd > last.end {
				last.end = s.ttftEnd
			}
			last.items = append(last.items, s)
		}
	}

	for _, c := range clusters {
		pm.activePrefillSec += c.end - c.start
		if len(c.items) < 2 {
			continue
		}
		// Within each connected cluster, test contained windows [s_i, te_j]
		for i := range c.items {
			w0 := c.items[i].start
			// Gather items starting at or after w0, sorted by ttftEnd
			var cand []timedSpan
			for j := i; j < len(c.items); j++ {
				if c.items[j].start >= w0-1e-9 {
					cand = append(cand, c.items[j])
				}
			}
			if len(cand) < 2 {
				continue
			}
			sort.Slice(cand, func(a, b int) bool {
				return cand[a].ttftEnd < cand[b].ttftEnd
			})
			ptok := 0
			for k := range cand {
				ptok += cand[k].promptTok
				if k+1 < len(cand) && cand[k+1].ttftEnd == cand[k].ttftEnd {
					continue
				}
				if k+1 < 2 {
					continue
				}
				w1 := cand[k].ttftEnd
				dur := w1 - w0
				if dur < minMultiDur {
					continue
				}
				prate := float64(ptok) / dur
				pIvs := make([]timeInterval, k+1)
				contained := make(map[int]bool, k+1)
				for m := 0; m <= k; m++ {
					pIvs[m] = timeInterval{a: cand[m].start, b: cand[m].ttftEnd}
					contained[cand[m].qid] = true
				}
				if prate > pm.prefillPeakTPS {
					pm.prefillPeakTPS = prate
					pm.prefillPeakConc = maxIntervalOverlap(pIvs)
				}
				dtok, dIvs := decodeInWindow(w0, w1, contained)
				drate := dtok / dur
				trate := prate + drate
				if trate > pm.totalPeakTPS {
					pm.totalPeakTPS = trate
					pm.totalPeakConc = maxIntervalOverlap(append(pIvs, dIvs...))
					pm.totalPeakPrefill = prate
					pm.totalPeakDecode = drate
				}
			}
		}
	}

	return pm
}

// estimateActiveWallTime reconstructs active wall time from record timestamps and latencies
// by merging overlapping [end - latency, end] intervals (so idle gaps between -append runs are excluded).
func estimateActiveWallTime(records []ResultRecord) time.Duration {
	type interval struct {
		start time.Time
		end   time.Time
	}
	var ivs []interval
	for _, r := range records {
		if r.ModelAns == "" || r.LatencyMs <= 0 || r.Timestamp == "" {
			continue
		}
		end, err := time.Parse(time.RFC3339Nano, r.Timestamp)
		if err != nil {
			continue
		}
		start := end.Add(-time.Duration(r.LatencyMs * float64(time.Millisecond)))
		ivs = append(ivs, interval{start: start, end: end})
	}
	if len(ivs) == 0 {
		return 0
	}
	sort.Slice(ivs, func(i, j int) bool {
		return ivs[i].start.Before(ivs[j].start)
	})
	var total time.Duration
	curStart, curEnd := ivs[0].start, ivs[0].end
	for _, iv := range ivs[1:] {
		if !iv.start.After(curEnd) {
			if iv.end.After(curEnd) {
				curEnd = iv.end
			}
		} else {
			total += curEnd.Sub(curStart)
			curStart, curEnd = iv.start, iv.end
		}
	}
	total += curEnd.Sub(curStart)
	return total
}

// Load all records from results.txt
// loadAllRecords reads all complete records from a results file. Corrupted or
// truncated records (e.g. the process was killed mid-write) are discarded with a
// warning; their questions will be re-run on resume.
func loadAllRecords(path string) []ResultRecord {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()

	var records []ResultRecord
	scanner := newJSONScanner(f)
	num := 0
	for scanner.Next() {
		num++
		var record ResultRecord
		if err := json.Unmarshal(scanner.Record(), &record); err == nil {
			records = append(records, record)
		} else {
			fmt.Fprintf(os.Stderr, "Warning: record #%d in %s is corrupted or truncated and was discarded; its question will be re-run\n", num, path)
		}
	}
	return records
}

// --- Prompt builder (from config) ---

func isSingleLetter(s string) bool {
	return len(s) == 1 && ((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z'))
}

func isDecimalInt(s string) bool {
	if s == "" {
		return false
	}
	for _, ch := range s {
		if ch < '0' || ch > '9' {
			return false
		}
	}
	return true
}

// labelRange returns the option label range for n options, e.g. 4 -> "A through D"
func labelRange(n int) string {
	if n <= 0 || n > 26 {
		return "A through Z"
	}
	return fmt.Sprintf("A through %c", 'A'+rune(n-1))
}

func buildPrompt(dc *DatasetConfig, dsType string, q Question) string {
	if dc.Prompt != "" {
		return fmt.Sprintf(dc.Prompt, q.HeaderCSV, q.RawNoAns, labelRange(len(q.Options)))
	}

	// Ultimate fallback: send raw data directly
	return fmt.Sprintf("Problem:\n%s\n\nData:\n%s", q.HeaderCSV, q.RawNoAns)
}

// --- CSV loading ---

func loadQuestions(path string, dsType string) ([]Question, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	reader := csv.NewReader(f)
	reader.LazyQuotes = true
	reader.TrimLeadingSpace = true
	// Do not limit field count
	reader.FieldsPerRecord = -1

	allRows, err := reader.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(allRows) < 2 {
		return nil, fmt.Errorf("CSV has no data rows")
	}

	// Get column name candidates from config
	dc := globalConfig.Datasets[dsType]
	if dc == nil {
		return nil, fmt.Errorf("unknown dataset type: %s", dsType)
	}

	header := allRows[0]
	probIdx, _, optIdx := findColumns(header, dc)

	// Find all answer-related column indices (sorted by config priority, preserving order)
	ansIndices := make(map[int]bool)
	var ansIdxs []int // matched answer column indices, preserving config priority order
	for _, ac := range dc.AnswerColumns {
		acLower := strings.ToLower(ac)
		for i, col := range header {
			if strings.ToLower(strings.TrimSpace(col)) == acLower {
				if !ansIndices[i] {
					ansIndices[i] = true
					ansIdxs = append(ansIdxs, i)
				}
				break
			}
		}
	}

	if len(ansIdxs) == 0 {
		return nil, fmt.Errorf("no answer column found in header (tried: %s)", strings.Join(dc.AnswerColumns, ", "))
	}

	// choice type only: if the matched answer columns contain digits but no
	// letters at all, convert numeric indices to letters. The base (0-based or
	// 1-based) is inferred per column from its minimum value: min==0 -> 0->A,
	// min==1 -> 1->A. If any column has letter values, keep everything as-is.
	var ansBase map[int]int // answer col index -> base (0 or 1)
	if dsType == "choice" {
		anyLetter := false
		allNumeric := true
		colMin := make(map[int]int)
		colMax := make(map[int]int)
		for _, ai := range ansIdxs {
			colHasLetter := false
			mn, mx := -1, -1
			for i := 1; i < len(allRows); i++ {
				if ai >= len(allRows[i]) {
					continue
				}
				v := strings.TrimSpace(allRows[i][ai])
				if v == "" {
					continue
				}
				if isSingleLetter(v) {
					colHasLetter = true
					continue
				}
				if !isDecimalInt(v) {
					allNumeric = false
					continue
				}
				n, _ := strconv.Atoi(v)
				if mn < 0 || n < mn {
					mn = n
				}
				if n > mx {
					mx = n
				}
			}
			if colHasLetter {
				anyLetter = true
			}
			colMin[ai], colMax[ai] = mn, mx
		}
		if allNumeric && !anyLetter {
			ansBase = make(map[int]int)
			for _, ai := range ansIdxs {
				mn := colMin[ai]
				if mn < 0 {
					continue // column entirely empty, nothing to convert
				}
				var base int
				switch mn {
				case 0:
					base = 0
				case 1:
					base = 1
				default:
					return nil, fmt.Errorf("cannot infer index base for answer column (min value %d is not 0 or 1)", mn)
				}
				if colMax[ai] >= 26 {
					return nil, fmt.Errorf("answer index out of range (max value %d exceeds 26 options)", colMax[ai])
				}
				ansBase[ai] = base
			}
		}
	}

	// Build header without answer columns (using CSV writer to preserve format)
	var headerBuf strings.Builder
	w := csv.NewWriter(&headerBuf)
	headerCols := make([]string, 0, len(header)-len(ansIndices))
	for i, col := range header {
		if ansIndices[i] {
			continue
		}
		headerCols = append(headerCols, strings.TrimSpace(col))
	}
	w.Write(headerCols)
	w.Flush()
	headerCSV := strings.TrimSuffix(headerBuf.String(), "\r\n")

	var questions []Question
	var skippedEmptyRows []int // CSV row numbers (1-indexed, header = row 1) of rows with empty answer value(s)
	for i := 1; i < len(allRows); i++ {
		row := allRows[i]
		if probIdx >= len(row) {
			continue
		}
		// Collect all answer column values (in priority order)
		var answers []string
		for _, ai := range ansIdxs {
			if ai < len(row) {
				v := strings.TrimSpace(row[ai])
				if b, ok := ansBase[ai]; ok && isDecimalInt(v) {
					if n, err := strconv.Atoi(v); err == nil {
						n -= b
						if n >= 0 && n < 26 {
							v = string(rune('A' + n))
						}
					}
				}
				answers = append(answers, v)
			}
		}
		// If all matched answer cells are empty, skip this row
		allEmpty := true
		for _, a := range answers {
			if a != "" {
				allEmpty = false
				break
			}
		}
		if allEmpty {
			// No correct answer available: this question cannot be judged, so it is
			// skipped (no record will ever be written for its row number). The row
			// number becomes a hole in the results file; -count/-random targets are
			// counted over loadable questions only, not raw CSV row count.
			skippedEmptyRows = append(skippedEmptyRows, i+1)
			continue
		}
		// Build raw row without answer columns (using CSV writer to preserve format)
		var rowBuf strings.Builder
		w2 := csv.NewWriter(&rowBuf)
		rowCols := make([]string, 0, len(row)-len(ansIndices))
		for j, cell := range row {
			if ansIndices[j] {
				continue
			}
			rowCols = append(rowCols, cell)
		}
		w2.Write(rowCols)
		w2.Flush()
		rawNoAns := strings.TrimSuffix(rowBuf.String(), "\r\n")

		q := Question{
			RowNumber: i + 1,
			Raw:       row,
			Problem:   strings.TrimSpace(row[probIdx]),
			Answers:   answers,
			RawNoAns:  rawNoAns,
			HeaderCSV: headerCSV,
		}
		// Parse options column (MMLU style)
		if optIdx >= 0 && optIdx < len(row) {
			opts := parseOptions(strings.TrimSpace(row[optIdx]))
			if len(opts) > 0 {
				q.Options = opts
			}
		}
		questions = append(questions, q)
	}
	if len(skippedEmptyRows) > 0 {
		if len(skippedEmptyRows) <= 20 {
			fmt.Fprintf(os.Stderr, "Warning: skipped %d row(s) with empty answer value(s), cannot be judged; CSV rows (holes in results file): %v\n", len(skippedEmptyRows), skippedEmptyRows)
		} else {
			fmt.Fprintf(os.Stderr, "Warning: skipped %d row(s) with empty answer value(s), cannot be judged; first 20 CSV rows: %v ...\n", len(skippedEmptyRows), skippedEmptyRows[:20])
		}
	}
	return questions, nil
}

func findColumns(header []string, dc *DatasetConfig) (pi, ai, oi int) {
	pi, ai, oi = -1, -1, -1
	for i, col := range header {
		lower := strings.ToLower(strings.TrimSpace(col))
		// Problem column
		for _, pc := range dc.ProblemColumns {
			if lower == strings.ToLower(pc) {
				if pi < 0 {
					pi = i
				}
				break
			}
		}
		// Answer column
		for _, ac := range dc.AnswerColumns {
			if lower == strings.ToLower(ac) {
				if ai < 0 {
					ai = i
				}
				break
			}
		}
		// Option column
		for _, oc := range dc.OptionColumns {
			if lower == strings.ToLower(oc) {
				if oi < 0 {
					oi = i
				}
				break
			}
		}
	}
	// Default fallback
	if pi < 0 {
		pi = 0
	}
	if ai < 0 {
		ai = 1
	}
	return pi, ai, oi
}

// --- Dataset type detection ---

func normalizeType(raw string) string {
	lower := strings.ToLower(raw)
	switch lower {
	case "mmlu", "choice":
		return "choice"
	case "aime", "math":
		return "math"
	default:
		return lower // return as-is, validated later against config
	}
}

func detectDatasetType(path string) string {
	lower := strings.ToLower(path)
	// Match against filename_pattern in config
	for name, dc := range globalConfig.Datasets {
		if dc.FilenamePattern == "" {
			continue // empty pattern is fallback, not actively matched
		}
		patterns := strings.Split(dc.FilenamePattern, "|")
		for _, p := range patterns {
			if strings.Contains(lower, strings.TrimSpace(p)) {
				return name
			}
		}
	}
	// Fallback: return first type with empty filename_pattern
	for name, dc := range globalConfig.Datasets {
		if dc.FilenamePattern == "" {
			return name
		}
	}
	// No match and no fallback configured — caller must specify -t explicitly.
	return ""
}

// parseOptions parses MMLU-style options string, e.g. "['opt1', 'opt2', 'opt3']"
// returns ["A) opt1", "B) opt2", "C) opt3"]
func parseOptions(raw string) []string {
	raw = strings.TrimSpace(raw)
	if len(raw) < 2 {
		return nil
	}
	// Use regex to match all content inside '...' to handle Python-style lists
	re := regexp.MustCompile(`'([^']*)'`)
	matches := re.FindAllStringSubmatch(raw, -1)
	if len(matches) == 0 {
		return nil
	}
	var opts []string
	for _, m := range matches {
		opts = append(opts, m[1])
	}
	return opts
}

// sanitizeFilename extracts basename from path and removes common extensions (.csv/.txt/.json), then sanitizes
func sanitizeFilename(path string) string {
	base := path
	// Strip directory prefix, keep only filename
	if idx := strings.LastIndex(base, "/"); idx >= 0 {
		base = base[idx+1:]
	}
	// Remove common extensions
	for _, ext := range []string{".csv", ".txt", ".json"} {
		if strings.HasSuffix(strings.ToLower(base), ext) {
			base = base[:len(base)-len(ext)]
			break
		}
	}
	return sanitizeModelName(base)
}

// sanitizeModelName converts model name to a valid filename part (replacing / . : etc.)
func sanitizeModelName(name string) string {
	if name == "" {
		return "default"
	}
	re := regexp.MustCompile(`[^a-zA-Z0-9_-]`)
	return re.ReplaceAllString(name, "_")
}

// --- Offset parsing ---
// Supports: "0" → [0], "50,51,53" → [50,51,53], "127-133" → [127..133], "50,127-133,33" → combined
func parseOffset(raw string) []int {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []int{0}
	}
	// If no comma and no hyphen, treat as single value
	parts := strings.Split(raw, ",")
	var result []int
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if strings.Contains(part, "-") && !strings.HasPrefix(part, "-") {
			// Range: 127-133 (a leading '-' means a negative single value, handled below)
			bounds := strings.SplitN(part, "-", 2)
			if len(bounds) != 2 || bounds[0] == "" {
				fmt.Fprintf(os.Stderr, "Warning: ignoring invalid -offset part %q\n", part)
				continue
			}
			start, err1 := strconv.Atoi(strings.TrimSpace(bounds[0]))
			end, err2 := strconv.Atoi(strings.TrimSpace(bounds[1]))
			if err1 != nil || err2 != nil {
				fmt.Fprintf(os.Stderr, "Warning: ignoring invalid -offset range %q\n", part)
				continue
			}
			if start > end {
				fmt.Fprintf(os.Stderr, "Warning: reversed -offset range %q (start %d > end %d), ignored\n", part, start, end)
				continue
			}
			for i := start; i <= end; i++ {
				result = append(result, i)
			}
		} else {
			// Single value (a leading '-' means a negative value, not a range)
			v, err := strconv.Atoi(part)
			if err != nil {
				fmt.Fprintf(os.Stderr, "Warning: ignoring invalid -offset value %q\n", part)
				continue
			}
			if v < 1 {
				fmt.Fprintf(os.Stderr, "error: -offset value %d is not allowed (offsets are 1-indexed CSV row numbers, minimum is 1)\n", v)
				os.Exit(1)
			}
			result = append(result, v)
		}
	}
	if len(result) == 0 {
		return []int{0}
	}
	return result
}

// --- Question selection strategy ---

// min returns the smaller of two ints (helper for warning output)
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// selectQuestions returns the question slice indices to process, plus the list of
// result-file question_ids that have no matching question in the current CSV.
// offsetIndices are CSV row numbers (1-indexed, header = row 1), consistent with
// RowNumber/question_id. They are mapped to slice indices via qIdxByID.
func selectQuestions(questions []Question, qIdxByID map[int]int, offsetRows []int, count, randomN int, successRecords map[int]*ResultRecord, rawOffset string) ([]int, []int) {
	n := len(questions)

	// Build set of already-successful question slice indices (question_id -> slice index).
	// Records whose question_id does not exist in the CSV (e.g. blank rows shifted IDs
	// in an older results file) are NOT counted as completed; they are returned so the
	// caller can warn about them.
	successIdxSet := make(map[int]bool) // question slice indices that are already successful
	var unknownQIDs []int
	for qid := range successRecords {
		if idx, ok := qIdxByID[qid]; ok {
			successIdxSet[idx] = true
		} else {
			unknownQIDs = append(unknownQIDs, qid)
		}
	}
	sort.Slice(unknownQIDs, func(i, j int) bool { return unknownQIDs[i] < unknownQIDs[j] })
	successCount := len(successIdxSet)

	// Convert CSV row numbers (offsetRows) to sorted slice indices.
	// Rows that don't map to a loaded question (e.g. empty-answer rows) are skipped.
	rowToSlice := func(rows []int) []int {
		seen := make(map[int]bool)
		var idxs []int
		for _, row := range rows {
			if si, ok := qIdxByID[row]; ok && !seen[si] {
				seen[si] = true
				idxs = append(idxs, si)
			}
		}
		sort.Slice(idxs, func(i, j int) bool { return idxs[i] < idxs[j] })
		return idxs
	}

	// Determine if this is an "explicit index list" or "single offset value"
	isExplicitList := len(offsetRows) > 1 || strings.Contains(rawOffset, ",") || strings.Contains(rawOffset, "-")

	if isExplicitList {
		// Explicit question mode: complete all offset-specified CSV rows, filtering already successful ones
		sliceIdxs := rowToSlice(offsetRows)
		var valid []int
		for _, idx := range sliceIdxs {
			if !successIdxSet[idx] {
				valid = append(valid, idx)
			}
		}
		return valid, unknownQIDs
	}

	// Single offset mode (fill mode); negative values are already clamped in parseOffset.
	// Convert the single CSV row number to a slice index; if it doesn't exist, start from 0.
	offsetRow := offsetRows[0]
	startIdx := 0
	if si, ok := qIdxByID[offsetRow]; ok {
		startIdx = si
	}
	if startIdx >= n {
		return nil, unknownQIDs
	}

	// Random: randomly pick (N - successCount) questions from unsuccessful pool
	if randomN > 0 {
		remaining := randomN - successCount
		if remaining <= 0 {
			fmt.Printf("Already have %d success records, target %d reached, nothing to do\n", successCount, randomN)
			return nil, unknownQIDs
		}
		// Collect unsuccessful indices
		var available []int
		for i := 0; i < n; i++ {
			if !successIdxSet[i] {
				available = append(available, i)
			}
		}
		if len(available) == 0 {
			fmt.Println("All questions completed")
			return nil, unknownQIDs
		}
		numPick := remaining
		if numPick > len(available) {
			numPick = len(available)
		}
		perm := rand.Perm(len(available))
		indices := make([]int, numPick)
		for i := 0; i < numPick; i++ {
			indices[i] = available[perm[i]]
		}
		fmt.Printf("Already have %d success records, randomly picking %d this run (target %d)\n", successCount, numPick, randomN)
		return indices, unknownQIDs
	}

	// Count: sequentially take (count - successCount) questions from startIdx, skipping successful ones
	var needed int
	if count <= 0 {
		needed = n // all
	} else {
		needed = count - successCount
		if needed <= 0 {
			fmt.Printf("Already have %d success records, target %d reached, nothing to do\n", successCount, count)
			return nil, unknownQIDs
		}
	}

	// Traverse sequentially from startIdx, collecting unsuccessful questions.
	// Use a seen set to guarantee no duplicates (the two ranges [startIdx,end) and
	// [0,startIdx) do not overlap, but the set makes this explicit and safe).
	var indices []int
	seen := make(map[int]bool)
	end := startIdx + count
	if count <= 0 || end > n {
		end = n
	}
	for i := startIdx; i < end && len(indices) < needed; i++ {
		if !successIdxSet[i] && !seen[i] {
			indices = append(indices, i)
			seen[i] = true
		}
	}
	// If not enough in count mode (e.g. too many successful ones in range), fill from before startIdx
	if count > 0 && len(indices) < needed {
		for i := 0; i < startIdx && len(indices) < needed; i++ {
			if !successIdxSet[i] && !seen[i] {
				indices = append(indices, i)
				seen[i] = true
			}
		}
	}
	return indices, unknownQIDs
}

// envOr returns the value of environment variable name, or def if unset/empty.
func envOr(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

// --- API call ---

func callAPI(ctx context.Context, client *http.Client, baseURL, apiKey, model, prompt string, sampling SamplingParams, maxTokens int, stream bool, debugLevel int) (APICallResult, error) {
	reqMap := make(map[string]any)
	// Merge -extra-body keys first so explicit CLI flags always take precedence
	for k, v := range sampling.ExtraBody {
		reqMap[k] = v
	}
	reqMap["model"] = model
	reqMap["messages"] = []APIMessage{
		{Role: "user", Content: prompt},
	}
	if maxTokens > 0 {
		reqMap["max_tokens"] = maxTokens
	}
	if sampling.Temperature != nil {
		reqMap["temperature"] = *sampling.Temperature
	}
	if sampling.TopP != nil {
		reqMap["top_p"] = *sampling.TopP
	}
	if sampling.TopK != nil {
		reqMap["top_k"] = *sampling.TopK
	}
	if sampling.MinP != nil {
		reqMap["min_p"] = *sampling.MinP
	}
	if sampling.ReasoningEffort != "" {
		reqMap["reasoning_effort"] = sampling.ReasoningEffort
	}
	if stream {
		reqMap["stream"] = true
		reqMap["stream_options"] = StreamOptions{IncludeUsage: true}
	}

	payload, err := json.Marshal(reqMap)
	if err != nil {
		return APICallResult{}, fmt.Errorf("failed to serialize request: %v", err)
	}

	url := baseURL
	if !strings.HasSuffix(url, "/chat/completions") {
		url = strings.TrimSuffix(url, "/") + "/chat/completions"
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(payload))
	if err != nil {
		return APICallResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)

	// Debug: print request JSON
	if debugLevel >= 1 {
		var prettyReq bytes.Buffer
		json.Indent(&prettyReq, payload, "", "  ")
		fmt.Printf("\n  >>> API REQUEST:\n%s\n", prettyReq.String())
	}

	tStart := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return APICallResult{}, fmt.Errorf("HTTP request failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		respBody, _ := io.ReadAll(resp.Body)
		return APICallResult{}, fmt.Errorf("API error HTTP %d: %s", resp.StatusCode, string(respBody))
	}

	if stream {
		return parseStreamResponse(resp.Body, tStart, debugLevel)
	}

	// Non-streaming: read full response body
	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return APICallResult{}, fmt.Errorf("failed to read response: %v", err)
	}
	totalDur := time.Since(tStart)

	// Debug: print response JSON
	if debugLevel >= 1 {
		var prettyResp bytes.Buffer
		if err := json.Indent(&prettyResp, respBody, "", "  "); err == nil {
			fmt.Printf("\n  <<< API RESPONSE:\n%s\n", prettyResp.String())
		} else {
			fmt.Printf("\n  <<< API RESPONSE (raw):\n%s\n", string(respBody))
		}
	}

	var result struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"` // DeepSeek-style providers
				Reasoning        string `json:"reasoning"`         // OpenRouter-style providers
				Thinking         string `json:"thinking"`          // Anthropic-style proxies
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(respBody, &result); err != nil {
		return APICallResult{}, fmt.Errorf("failed to parse response: %v", err)
	}
	if len(result.Choices) == 0 {
		return APICallResult{}, fmt.Errorf("API returned empty response")
	}
	msg := result.Choices[0].Message
	content := combineReasoningAndContent(msg.ReasoningContent, msg.Reasoning, msg.Thinking, msg.Content)

	out := APICallResult{
		Content:          content,
		PromptTokens:     result.Usage.PromptTokens,
		CompletionTokens: result.Usage.CompletionTokens,
		FinishReason:     result.Choices[0].FinishReason,
		LatencyMs:        float64(totalDur.Microseconds()) / 1000.0,
	}
	if totalDur.Seconds() > 0 && out.CompletionTokens > 0 {
		out.DecodeTPS = float64(out.CompletionTokens) / totalDur.Seconds()
	}
	return out, nil
}

func parseStreamResponse(body io.Reader, tStart time.Time, debugLevel int) (APICallResult, error) {
	br := bufio.NewReaderSize(body, 256*1024)
	var contentBuf, reasoningBuf strings.Builder
	var firstTokenTime time.Time
	var promptTokens, completionTokens, tokenChunks int
	var finishReason string

	for {
		line, err := br.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "data:") {
				data := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
				if data == "[DONE]" {
					break
				}
				if debugLevel >= 1 {
					fmt.Printf("  <<< SSE: %s\n", data)
				}
				var chunk struct {
					Choices []struct {
						FinishReason string `json:"finish_reason"`
						Delta        struct {
							Content          string `json:"content"`
							ReasoningContent string `json:"reasoning_content"`
							Reasoning        string `json:"reasoning"`
							Thinking         string `json:"thinking"`
						} `json:"delta"`
					} `json:"choices"`
					Usage *struct {
						PromptTokens     int `json:"prompt_tokens"`
						CompletionTokens int `json:"completion_tokens"`
					} `json:"usage"`
				}
				if uerr := json.Unmarshal([]byte(data), &chunk); uerr == nil {
					if chunk.Usage != nil {
						if chunk.Usage.PromptTokens > 0 {
							promptTokens = chunk.Usage.PromptTokens
						}
						if chunk.Usage.CompletionTokens > 0 {
							completionTokens = chunk.Usage.CompletionTokens
						}
					}
					if len(chunk.Choices) > 0 {
						if chunk.Choices[0].FinishReason != "" {
							finishReason = chunk.Choices[0].FinishReason
						}
						d := chunk.Choices[0].Delta
						rPiece := d.ReasoningContent
						if rPiece == "" {
							rPiece = d.Reasoning
						}
						if rPiece == "" {
							rPiece = d.Thinking
						}
						if rPiece != "" || d.Content != "" {
							if firstTokenTime.IsZero() {
								firstTokenTime = time.Now()
							}
							tokenChunks++
						}
						if rPiece != "" {
							reasoningBuf.WriteString(rPiece)
						}
						if d.Content != "" {
							contentBuf.WriteString(d.Content)
						}
					}
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				break
			}
			return APICallResult{}, fmt.Errorf("failed to read stream: %v", err)
		}
	}

	totalDur := time.Since(tStart)
	if completionTokens == 0 && tokenChunks > 0 {
		completionTokens = tokenChunks
	}

	content := combineReasoningAndContent(reasoningBuf.String(), "", "", contentBuf.String())
	out := APICallResult{
		Content:          content,
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		FinishReason:     finishReason,
		LatencyMs:        float64(totalDur.Microseconds()) / 1000.0,
	}
	if !firstTokenTime.IsZero() {
		ttftDur := firstTokenTime.Sub(tStart)
		out.TTFTMs = float64(ttftDur.Microseconds()) / 1000.0
		if ttftDur.Seconds() > 0 && promptTokens > 0 {
			out.PrefillTPS = float64(promptTokens) / ttftDur.Seconds()
		}
		decodeDur := totalDur - ttftDur
		if decodeDur.Seconds() > 0 && completionTokens > 0 {
			out.DecodeTPS = float64(completionTokens) / decodeDur.Seconds()
		} else if totalDur.Seconds() > 0 && completionTokens > 0 {
			out.DecodeTPS = float64(completionTokens) / totalDur.Seconds()
		}
	} else if totalDur.Seconds() > 0 && completionTokens > 0 {
		out.DecodeTPS = float64(completionTokens) / totalDur.Seconds()
	}
	return out, nil
}

func combineReasoningAndContent(reasoningContent, reasoning, thinking, content string) string {
	// Include the model's reasoning/thinking trace if the provider returns one.
	// Reasoning is placed before content so "take the last match" extraction still
	// prefers a marker in content when both contain one.
	r := strings.TrimSpace(reasoningContent)
	if r == "" {
		r = strings.TrimSpace(reasoning)
	}
	if r == "" {
		r = strings.TrimSpace(thinking)
	}
	if r != "" {
		return r + "\n" + content
	}
	return content
}

// --- Answer extraction and comparison ---

func extractAnswer(modelOutput string, re *regexp.Regexp) string {
	if re == nil {
		return ""
	}
	// Find the LAST match even when the regex is greedy to EOF (e.g. fillin's [\s\S]*):
	// advancing by loc[0]+1 allows matching later occurrences inside the greedy span.
	var raw string
	found := false
	for pos := 0; pos < len(modelOutput); {
		loc := re.FindStringSubmatchIndex(modelOutput[pos:])
		if loc == nil {
			break
		}
		if len(loc) >= 4 && loc[2] >= 0 && loc[3] >= 0 {
			raw = modelOutput[pos+loc[2] : pos+loc[3]]
			found = true
		}
		pos += loc[0] + 1
	}
	if !found {
		return ""
	}
	// For greedy captures that may include trailing explanation text after the
	// answer (e.g. fillin type regex capturing to EOF), truncate at the first
	// blank line so only the answer block is kept.
	if idx := strings.Index(raw, "\n\n"); idx >= 0 {
		raw = raw[:idx]
	}
	return strings.TrimSpace(raw)
}

func compareAnswer(extracted, correct, compareMode string) bool {
	extracted = strings.TrimSpace(extracted)
	correct = strings.TrimSpace(correct)

	switch compareMode {
	case "case_insensitive":
		return strings.EqualFold(extracted, correct)
	case "normalized":
		// Try exact match first
		if extracted == correct {
			return true
		}
		// Normalize: remove ALL whitespace (space/tab/newline/...) and unify quotes.
		// Removing all whitespace (not just spaces) matters for multi-line answers
		// such as Python literals that the model may format across several lines.
		normExtracted := removeWhitespace(extracted)
		normCorrect := removeWhitespace(correct)
		if normExtracted == normCorrect {
			return true
		}
		normExtracted = strings.ReplaceAll(normExtracted, "'", `"`)
		normCorrect = strings.ReplaceAll(normCorrect, "'", `"`)
		return normExtracted == normCorrect
	default: // "exact"
		return extracted == correct
	}
}

// removeWhitespace strips every unicode whitespace character (spaces, tabs, newlines...).
func removeWhitespace(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if !unicode.IsSpace(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// --- Result file I/O ---

// appendResultsBatch appends one or more results to file in a single write
func appendResultsBatch(path string, records []ResultRecord) {
	if len(records) == 0 {
		return
	}
	var buf bytes.Buffer
	for _, record := range records {
		fmt.Fprintf(&buf, "\n--- Record question_id=%d ---\n", record.QuestionID)
		enc := json.NewEncoder(&buf)
		enc.SetIndent("", "  ")
		if err := enc.Encode(record); err != nil {
			fmt.Fprintf(os.Stderr, "failed to encode result: %v\n", err)
			continue
		}
	}

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to write results file: %v\n", err)
		return
	}
	defer f.Close()

	if _, err := f.Write(buf.Bytes()); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write results file: %v\n", err)
	}
}

// writeAllResults writes all success records sorted by question_id to file (overwrite)
func writeAllResults(path string, records map[int]*ResultRecord) {
	if len(records) == 0 {
		return
	}
	// Sort by question_id
	qids := make([]int, 0, len(records))
	for qid := range records {
		qids = append(qids, qid)
	}
	sort.Slice(qids, func(i, j int) bool { return qids[i] < qids[j] })

	f, err := os.Create(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to write results file: %v\n", err)
		return
	}
	defer f.Close()

	w := bufio.NewWriterSize(f, 256*1024)
	for _, qid := range qids {
		rec := records[qid]
		fmt.Fprintf(w, "\n--- Record question_id=%d ---\n", qid)
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		enc.Encode(rec)
	}
	if err := w.Flush(); err != nil {
		fmt.Fprintf(os.Stderr, "failed to write results file: %v\n", err)
	}
}

// Simple JSON record scanner (skips separator lines, reads formatted JSON objects)
type jsonScanner struct {
	buf     []byte
	hasNext bool
	scanner *lineScanner
}

func newJSONScanner(f *os.File) *jsonScanner {
	return &jsonScanner{scanner: newLineScanner(f)}
}

type lineScanner struct {
	br  *bufio.Reader
	err error
}

func newLineScanner(f *os.File) *lineScanner {
	return &lineScanner{br: bufio.NewReaderSize(f, 256*1024)}
}

// NextLine returns one line without the trailing newline.
// At EOF it sets err and returns "" (a final partial line without newline is still returned first).
func (ls *lineScanner) NextLine() string {
	line, rerr := ls.br.ReadString('\n')
	if rerr != nil && rerr != io.EOF {
		ls.err = rerr
		return ""
	}
	if line == "" {
		ls.err = io.EOF
		return ""
	}
	return strings.TrimSuffix(line, "\n")
}

func (js *jsonScanner) Next() bool {
	// Skip separator lines, accumulate JSON content until closing '}'
	js.buf = js.buf[:0]
	for {
		line := js.scanner.NextLine()
		if js.scanner.err != nil {
			js.hasNext = false
			return false
		}
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "---") {
			continue
		}
		js.buf = append(js.buf, []byte(line+"\n")...)
		if strings.HasSuffix(trimmed, "}") {
			js.hasNext = true
			return true
		}
	}
}

func (js *jsonScanner) Record() []byte {
	return js.buf
}

// isContextExhausted reports whether a record hit max_tokens or the model's context window limit.
// Uses finish_reason="length" when present, and falls back to token-boundary heuristics for legacy files.
func isContextExhausted(r ResultRecord) (bool, string) {
	if r.FinishReason == "length" {
		return true, "finish_reason=length"
	}
	if r.MaxTokens > 0 && r.CompletionTokens >= r.MaxTokens {
		return true, fmt.Sprintf("hit max_tokens=%d", r.MaxTokens)
	}
	if r.FinishReason == "" && r.CompletionTokens >= 16384 {
		totalTok := r.PromptTokens + r.CompletionTokens
		for _, limit := range []int{32768, 65536, 131072, 262144, 524288, 1048576} {
			if totalTok >= limit-64 && totalTok <= limit+64 {
				return true, fmt.Sprintf("hit ~%dK ctx limit", limit/1024)
			}
		}
	}
	return false, ""
}

// --- Summary ---

func printSummary(path string) {
	f, err := os.Open(path)
	if err != nil {
		fmt.Printf("\n[No results file]\n")
		return
	}
	defer f.Close()

	type exhaustedItem struct {
		qid    int
		prompt int
		comp   int
		reason string
	}
	var total, correct, wrong, unchecked int
	var ds string
	var exhausted []exhaustedItem
	scanner := newJSONScanner(f)
	for scanner.Next() {
		var record ResultRecord
		if err := json.Unmarshal(scanner.Record(), &record); err != nil {
			continue
		}
		total++
		ds = record.Dataset
		if record.Correct != nil {
			if *record.Correct {
				correct++
			} else {
				wrong++
			}
		} else {
			unchecked++
		}
		if hit, reason := isContextExhausted(record); hit {
			exhausted = append(exhausted, exhaustedItem{
				qid:    record.QuestionID,
				prompt: record.PromptTokens,
				comp:   record.CompletionTokens,
				reason: reason,
			})
		}
	}

	fmt.Printf("\n================== Summary (%s) ==================\n", ds)
	fmt.Printf("Total:    %d\n", total)
	fmt.Printf("Correct:  %d\n", correct)
	fmt.Printf("Wrong:    %d\n", wrong)
	fmt.Printf("Unchecked: %d (extraction failed; not judged, but still in the total below)\n", unchecked)
	if total > 0 {
		rate := float64(correct) / float64(total) * 100
		fmt.Printf("Accuracy: %.1f%% (= correct / total; wrong and unchecked both lower it)\n", rate)
	}
	if len(exhausted) > 0 {
		sort.Slice(exhausted, func(i, j int) bool { return exhausted[i].qid < exhausted[j].qid })
		fmt.Printf("Ctx Exhausted: %d (possible loop/truncation):\n", len(exhausted))
		for _, e := range exhausted {
			fmt.Printf("  - question_id=%d (total=%d tok: %d prompt + %d output, %s)\n",
				e.qid, e.prompt+e.comp, e.prompt, e.comp, e.reason)
		}
	} else {
		fmt.Printf("Ctx Exhausted: 0\n")
	}
	fmt.Printf("Results file: %s\n", path)
	fmt.Println("==============================================")
}

func printPerfSummary(records []ResultRecord, wallTime time.Duration, concurrency int, stream bool) {
	if len(records) == 0 {
		return
	}
	var okCount int
	var totalPromptTok, totalCompTok int
	var sumLatMs, minLatMs, maxLatMs float64
	var maxDecodeTPS float64
	var ttfts []float64
	var weightedPrefillTok, weightedDecodeTok int
	var weightedPrefillSec, weightedDecodeSec float64

	for _, r := range records {
		if r.ModelAns == "" {
			continue
		}
		okCount++
		totalPromptTok += r.PromptTokens
		totalCompTok += r.CompletionTokens
		if r.LatencyMs > 0 {
			sumLatMs += r.LatencyMs
			if minLatMs == 0 || r.LatencyMs < minLatMs {
				minLatMs = r.LatencyMs
			}
			if r.LatencyMs > maxLatMs {
				maxLatMs = r.LatencyMs
			}
		}
		if r.TTFTMs > 0 {
			ttfts = append(ttfts, r.TTFTMs)
			if r.PromptTokens > 0 {
				weightedPrefillTok += r.PromptTokens
				weightedPrefillSec += r.TTFTMs / 1000.0
			}
		}
		if r.DecodeTPS > maxDecodeTPS {
			maxDecodeTPS = r.DecodeTPS
		}
		if r.CompletionTokens > 0 && r.LatencyMs > 0 {
			decodeMs := r.LatencyMs
			if r.TTFTMs > 0 && r.LatencyMs > r.TTFTMs {
				decodeMs = r.LatencyMs - r.TTFTMs
			}
			weightedDecodeTok += r.CompletionTokens
			weightedDecodeSec += decodeMs / 1000.0
		}
	}

	if okCount == 0 || (sumLatMs == 0 && totalPromptTok == 0 && totalCompTok == 0) {
		return
	}

	peaks := computePeakMetrics(records)
	wallSec := wallTime.Seconds()
	if concurrency > 0 {
		fmt.Printf("\n================== Performance (c=%d, stream=%v) ==================\n", concurrency, stream)
	} else {
		fmt.Printf("\n================== Performance (from records, stream=%v) ==================\n", stream)
	}
	fmt.Printf("Completed:            %d/%d questions\n", okCount, len(records))
	if wallSec > 0 {
		if concurrency > 0 {
			fmt.Printf("Total Wall Time:      %.2fs\n", wallSec)
		} else {
			fmt.Printf("Est. Wall Time:       %.2fs\n", wallSec)
		}
	}
	if sumLatMs > 0 {
		fmt.Printf("Per-Question Time:    avg=%.2fs | min=%.2fs | max=%.2fs\n",
			(sumLatMs/float64(okCount))/1000.0, minLatMs/1000.0, maxLatMs/1000.0)
	}
	if len(ttfts) > 0 {
		sort.Float64s(ttfts)
		var sumTTFT float64
		for _, v := range ttfts {
			sumTTFT += v
		}
		p95Idx := int(float64(len(ttfts)-1) * 0.95)
		fmt.Printf("TTFT (Prefill):       avg=%.2fs | p95=%.2fs | max=%.2fs\n",
			(sumTTFT/float64(len(ttfts)))/1000.0, ttfts[p95Idx]/1000.0, ttfts[len(ttfts)-1]/1000.0)
	}
	if peaks.prefillPeakTPS > 0 {
		fmt.Printf("Prefill Peak:         %.1f tok/s (c=%d)\n", peaks.prefillPeakTPS, peaks.prefillPeakConc)
	}
	if peaks.decodePeakTPS > 0 {
		fmt.Printf("Decode Peak:          %.1f tok/s (c=%d)\n", peaks.decodePeakTPS, peaks.decodePeakConc)
	}
	if peaks.totalPeakTPS > 0 && len(ttfts) > 0 {
		fmt.Printf("Prefill+Decode Peak:  %.1f tok/s (c=%d: %.1f + %.1f)\n",
			peaks.totalPeakTPS, peaks.totalPeakConc, peaks.totalPeakPrefill, peaks.totalPeakDecode)
	}
	if weightedPrefillSec > 0 {
		fmt.Printf("Prefill (per stream): %.1f tok/s (weighted avg, total %d prompt tokens)\n",
			float64(weightedPrefillTok)/weightedPrefillSec, totalPromptTok)
	} else if totalPromptTok > 0 {
		fmt.Printf("Prompt Tokens:        %d (enable -stream to measure TTFT & prefill tok/s)\n", totalPromptTok)
	}
	if peaks.activePrefillSec > 0 && peaks.activePrefillTok > 0 {
		fmt.Printf("Prefill Active Avg:   %.1f tok/s (active %.2fs)\n",
			float64(peaks.activePrefillTok)/peaks.activePrefillSec, peaks.activePrefillSec)
	}
	if weightedDecodeSec > 0 {
		label := "Decode (per stream):"
		if !stream {
			label = "Output (per stream):"
		}
		if maxDecodeTPS > 0 {
			fmt.Printf("%-21s %.1f tok/s (weighted avg, max=%.1f tok/s, total %d output tokens)\n",
				label, float64(weightedDecodeTok)/weightedDecodeSec, maxDecodeTPS, totalCompTok)
		} else {
			fmt.Printf("%-21s %.1f tok/s (weighted avg, total %d output tokens)\n",
				label, float64(weightedDecodeTok)/weightedDecodeSec, totalCompTok)
		}
	}
	if peaks.activeDecodeSec > 0 && peaks.activeDecodeTok > 0 {
		avgDecode := float64(peaks.activeDecodeTok) / peaks.activeDecodeSec
		avgConc := peaks.activeDecodeStreamSec / peaks.activeDecodeSec
		if wallSec > 0 {
			fmt.Printf("Decode Active Avg:    %.1f tok/s (active %.2fs, avg c=%.1f, wall %.1f tok/s)\n",
				avgDecode, peaks.activeDecodeSec, avgConc, float64(totalCompTok)/wallSec)
		} else {
			fmt.Printf("Decode Active Avg:    %.1f tok/s (active %.2fs, avg c=%.1f)\n",
				avgDecode, peaks.activeDecodeSec, avgConc)
		}
	}
	if wallSec > 0 && (totalPromptTok+totalCompTok) > 0 {
		fmt.Printf("Total Throughput:     %.1f tok/s (%.1f prompt + %.1f output, aggregate)\n",
			float64(totalPromptTok+totalCompTok)/wallSec, float64(totalPromptTok)/wallSec, float64(totalCompTok)/wallSec)
	}
	fmt.Println("=============================================================================")
}
