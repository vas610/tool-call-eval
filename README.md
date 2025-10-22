# LLM Tool Calling Evaluation Framework

A data-driven framework for evaluating tool calling capabilities across different LLM providers.

## 📋 Overview

This framework tests and compares how well different language models can:
- Select the correct tool for a given task
- Extract and format parameters correctly
- Handle edge cases and ambiguous prompts
- Maintain performance across different difficulty levels

## ✨ Features

- Multi-provider support (OpenAI, Anthropic, Gemini, Ollama)
- Comprehensive test suite with varying difficulty levels
- Detailed performance metrics and visualizations
- Confusion matrices for tool selection analysis
- Markdown and JSON report generation
- Latency tracking (average, P75, P95)

## 📦 Prerequisites

- Python 3.12 or higher
- uv package manager

## 🚀 Setup

### 1. Install uv

```bash
pip install uv
```

### 2. Create Virtual Environment

```bash
uv venv .venv --python 3.12
```

### 3. Activate Virtual Environment

**On macOS/Linux:**
```bash
source .venv/bin/activate
```

**On Windows:**
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
OPENAI_API_KEY=your_openai_api_key
GEMINI_API_KEY=your_gemini_api_key
```

**Note:** For Ollama, no API key is required. Make sure Ollama is running locally on `http://localhost:11434`.

## 💻 Usage

### Running the Test Suite

```bash
python tool_calling_tester.py
```

This will:
1. Run all test cases across configured models
2. Generate performance reports
3. Create visualizations (confusion matrices, performance charts)
4. Save results to the `reports/` directory

### Configuring Models

Edit the `models_to_test` list to select which models to evaluate:

```python
models_to_test = [
    {
        "provider": "openai",
        "model": "gpt-4-turbo-preview",
        "api_key": api_keys["OPENAI_API_KEY"]
    },
    {
        "provider": "anthropic",
        "model": "claude-3-5-sonnet-20241022",
        "api_key": api_keys["ANTHROPIC_API_KEY"]
    },
    {
        "provider": "gemini",
        "model": "gemini-1.5-pro",
        "api_key": api_keys["GEMINI_API_KEY"]
    },
    {
        "provider": "ollama",
        "model": "llama3.1:8b",
        "base_url": "http://localhost:11434/v1"
    }
]
```

### Regenerating Reports

If you want to regenerate the markdown report from existing JSON data:

```bash
python tool_calling_tester.py --regenerate
```

## 🧪 Test Cases

The framework includes 15 test cases across three difficulty levels:

- **Easy (5 tests)**: Simple, straightforward tool calls
- **Medium (5 tests)**: Multiple parameters and context understanding
- **Hard (5 tests)**: Edge cases, ambiguous inputs, inference required

### Tools Tested

1. `get_weather` - Weather information retrieval
2. `calculate` - Mathematical calculations
3. `search_database` - Database querying
4. `send_email` - Email sending
5. `get_stock_price` - Stock price lookup
6. `book_appointment` - Appointment scheduling
7. `translate_text` - Language translation

## ➕ Adding New Test Cases

### Method 1: Using the Helper Function

You can add custom test cases programmatically using the `create_custom_test_case()` helper function:

```python
from tool_calling_tester import ToolCallTester, create_custom_test_case

# Create a new test case
custom_test = create_custom_test_case(
    test_id="custom_01",
    prompt="What's the weather in London in celsius?",
    expected_tool="get_weather",
    expected_params={"location": "London", "units": "celsius"},
    category="simple",
    difficulty="easy"
)

# Initialize the tester and add your custom test
tester = ToolCallTester()
tester.test_cases.append(custom_test)

# Run the tests as usual
# ...
```

### Method 2: Editing the Test Suite Directly

Open `tool_calling_tester.py` and locate the `_define_test_cases()` method in the `ToolCallTester` class (around line 251). Add your new test case to the returned list:

```python
def _define_test_cases(self) -> List[TestCase]:
    """Define comprehensive test cases"""
    return [
        # ... existing test cases ...

        # Your new test case
        TestCase(
            id="custom_01",
            prompt="Book a table for 4 at 7 PM tonight at the Italian restaurant",
            expected_tool="book_appointment",
            expected_params={
                "service": "restaurant reservation",
                "date": "tonight",
                "time": "7 PM"
            },
            category="simple",
            difficulty="medium"
        ),
    ]
```

### Method 3: Adding New Tools

To add a completely new tool to test:

1. **Define the tool** in the `_define_tools()` method (around line 123):

```python
Tool(
    name="create_reminder",
    description="Create a reminder for a specific date and time",
    parameters={
        "title": {
            "type": "string",
            "description": "Reminder title",
            "required": True
        },
        "date": {
            "type": "string",
            "description": "Date for the reminder",
            "required": True
        },
        "time": {
            "type": "string",
            "description": "Time for the reminder",
            "required": False
        }
    }
)
```

2. **Create test cases** for the new tool in `_define_test_cases()`:

```python
TestCase(
    id="reminder_01",
    prompt="Remind me to call mom tomorrow at 3 PM",
    expected_tool="create_reminder",
    expected_params={
        "title": "call mom",
        "date": "tomorrow",
        "time": "3 PM"
    },
    category="simple",
    difficulty="easy"
)
```

### Test Case Parameters

When creating test cases, use these parameters:

- **test_id**: Unique identifier (e.g., "custom_01", "reminder_02")
- **prompt**: The natural language prompt to send to the model
- **expected_tool**: The tool name that should be selected
- **expected_params**: Dictionary of expected parameters (can be partial)
- **category**: Test category - "simple", "multi_tool", "chaining", or "edge_case"
- **difficulty**: Difficulty level - "easy", "medium", or "hard"

### Tips for Good Test Cases

1. **Vary complexity**: Include simple cases and edge cases
2. **Test ambiguity**: Add prompts that are intentionally vague to test model reasoning
3. **Cover all parameters**: Test both required and optional parameters
4. **Use realistic prompts**: Write prompts as users would naturally phrase them
5. **Test inference**: Include cases where models must infer missing information

## 📊 Output

The framework generates the following outputs in the `reports/` directory:

## 📄 License

MIT License. See [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Feel free to add more test cases, support for additional providers, or improve the evaluation metrics.
