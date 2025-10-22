# Tool Calling Evaluation Report

**Generated:** 2025-10-22T14:11:47.665049

## Overall Performance Summary

**Total Test Cases**: 105

| Model | Success Rate (%) | Parameter Extraction Accuracy (%) | Avg Latency (ms) | P75 Latency (ms) | P95 Latency (ms) |
|-------|------------------|-----------------------------------|------------------|------------------|------------------|
| qwen3:latest | 93.3 | 85.6 | 7195.3 | 7857.6 | 14758.6 |
| claude-sonnet-4-5-20250929 | 80.0 | 70.0 | 2964.0 | 2978.9 | 4016.4 |
| gemini-2.5-pro | 80.0 | 60.0 | 3665.3 | 3976.6 | 5364.0 |
| qwen2.5:0.5b | 73.3 | 57.8 | 498.5 | 511.7 | 1286.2 |
| claude-haiku-4-5-20251001 | 73.3 | 63.3 | 1358.4 | 1557.5 | 1850.1 |
| gemini-2.5-flash-lite | 73.3 | 67.8 | 675.8 | 723.2 | 972.4 |
| gpt-5-2025-08-07 | 60.0 | 55.6 | 6568.9 | 6941.1 | 14882.4 |

## Model Performance by Difficulty Level
![Performance by Difficulty](plots/performance_by_difficulty.png)


## Metric Definitions

- **Success Rate**: Percentage of test cases where the model correctly selected the intended tool
- **Parameter Extraction Accuracy**: Percentage accuracy in extracting the correct parameters for tool calls
- **Avg Latency**: Average response time in milliseconds
- **P75 Latency**: 75th percentile latency (75% of requests completed within this time)
- **P95 Latency**: 95th percentile latency (95% of requests completed within this time)

## Confusion Matrices

The following confusion matrices show expected vs. predicted tool selections for each model:

### claude-haiku-4-5-20251001

![Confusion Matrix - claude-haiku-4-5-20251001](plots/confusion_matrix_claude-haiku-4-5-20251001.png)

### claude-sonnet-4-5-20250929

![Confusion Matrix - claude-sonnet-4-5-20250929](plots/confusion_matrix_claude-sonnet-4-5-20250929.png)

### gemini-2.5-flash-lite

![Confusion Matrix - gemini-2.5-flash-lite](plots/confusion_matrix_gemini-2.5-flash-lite.png)

### gemini-2.5-pro

![Confusion Matrix - gemini-2.5-pro](plots/confusion_matrix_gemini-2.5-pro.png)

### gpt-5-2025-08-07

![Confusion Matrix - gpt-5-2025-08-07](plots/confusion_matrix_gpt-5-2025-08-07.png)

### qwen2.5:0.5b

![Confusion Matrix - qwen2.5:0.5b](plots/confusion_matrix_qwen2.5_0.5b.png)

### qwen3:latest

![Confusion Matrix - qwen3:latest](plots/confusion_matrix_qwen3_latest.png)
