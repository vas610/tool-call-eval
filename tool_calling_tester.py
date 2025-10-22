import json
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
from dotenv import load_dotenv


load_dotenv()

# Get API keys from environment variables
api_keys = {
    "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"],
    "GEMINI_API_KEY": os.environ["GEMINI_API_KEY"],
    "OPENAI_API_KEY": os.environ["OPENAI_API_KEY"],
    }

# Configure models to test
models_to_test = [
    {
        "provider": "ollama",
        "model": "qwen2.5:0.5b",
        "base_url": "http://localhost:11434/v1"
    },
    {
        "provider": "openai",
        "model": "gpt-5-2025-08-07",
        "api_key": api_keys["OPENAI_API_KEY"]
    },
    {
        "provider": "ollama",
        "model": "qwen3:latest",
        "base_url": "http://localhost:11434/v1"
    },
    {
        "provider": "gemini",
        "model": "gemini-2.5-flash-lite",
        "api_key": api_keys["GEMINI_API_KEY"]
    },
    {
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "api_key": api_keys["GEMINI_API_KEY"]
    },
    {
        "provider": "anthropic",
        "model": "claude-haiku-4-5-20251001",
        "api_key": api_keys["ANTHROPIC_API_KEY"]
    },
    {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5-20250929",
        "api_key": api_keys["ANTHROPIC_API_KEY"]
    }
]


@dataclass
class Tool:
    """Represents a tool definition"""
    name: str
    description: str
    parameters: Dict[str, Any]
    
    def to_anthropic_format(self) -> Dict:
        """Convert to Anthropic Claude format"""
        required_params = [k for k, v in self.parameters.items() 
                          if v.get("required", False)]
        
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {k: {key: val for key, val in v.items() if key != "required"} 
                             for k, v in self.parameters.items()},
                "required": required_params
            }
        }
    
    def to_openai_format(self) -> Dict:
        """Convert to OpenAI format"""
        required_params = [k for k, v in self.parameters.items() 
                          if v.get("required", False)]
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {k: {key: val for key, val in v.items() if key != "required"} 
                                 for k, v in self.parameters.items()},
                    "required": required_params
                }
            }
        }
    
    def to_gemini_format(self) -> Dict:
        """Convert to Google Gemini format (parameters_json_schema)"""
        required_params = [k for k, v in self.parameters.items() if v.get("required", False)]

        parameters_schema = {
            "type": "object",
            "properties": {k: {key: val for key, val in v.items() if key != "required"}
                         for k, v in self.parameters.items()}
        }

        if required_params:
            parameters_schema["required"] = required_params

        return {
            "name": self.name,
            "description": self.description,
            "parameters_json_schema": parameters_schema
        }
    
    def to_ollama_format(self) -> Dict:
        """Convert to Ollama format (OpenAI-compatible)"""
        return self.to_openai_format()


@dataclass
class TestCase:
    """Represents a single test case"""
    id: str
    prompt: str
    expected_tool: str
    expected_params: Dict[str, Any]
    category: str  # 'simple', 'multi_tool', 'chaining', 'edge_case'
    difficulty: str  # 'easy', 'medium', 'hard'


@dataclass
class TestResult:
    """Stores results for a single test"""
    test_id: str
    model_name: str
    success: bool
    tool_selected: Optional[str]
    params_extracted: Dict[str, Any]
    latency_ms: float
    error: Optional[str] = None
    tool_accuracy: float = 0.0
    param_accuracy: float = 0.0


class ToolCallTester:
    """Main testing framework for LLM tool calling"""
    
    def __init__(self):
        self.tools = self._define_tools()
        self.test_cases = self._define_test_cases()
        self.results: List[TestResult] = []
    
    def _define_tools(self) -> List[Tool]:
        """Define a set of test tools"""
        return [
            Tool(
                name="get_weather",
                description="Get current weather for a location",
                parameters={
                    "location": {
                        "type": "string",
                        "description": "City name or coordinates",
                        "required": True
                    },
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature units",
                        "required": False
                    }
                }
            ),
            Tool(
                name="calculate",
                description="Perform mathematical calculations",
                parameters={
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate",
                        "required": True
                    }
                }
            ),
            Tool(
                name="search_database",
                description="Search for records in database",
                parameters={
                    "query": {
                        "type": "string",
                        "description": "Search query",
                        "required": True
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional filters",
                        "required": False
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return",
                        "required": False
                    }
                }
            ),
            Tool(
                name="send_email",
                description="Send an email message",
                parameters={
                    "to": {
                        "type": "string",
                        "description": "Recipient email",
                        "required": True
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject",
                        "required": True
                    },
                    "body": {
                        "type": "string",
                        "description": "Email body",
                        "required": True
                    }
                }
            ),
            Tool(
                name="get_stock_price",
                description="Get current stock price",
                parameters={
                    "symbol": {
                        "type": "string",
                        "description": "Stock ticker symbol",
                        "required": True
                    }
                }
            ),
            Tool(
                name="book_appointment",
                description="Book an appointment or reservation",
                parameters={
                    "service": {
                        "type": "string",
                        "description": "Type of service or appointment",
                        "required": True
                    },
                    "date": {
                        "type": "string",
                        "description": "Appointment date",
                        "required": True
                    },
                    "time": {
                        "type": "string",
                        "description": "Appointment time",
                        "required": True
                    }
                }
            ),
            Tool(
                name="translate_text",
                description="Translate text from one language to another",
                parameters={
                    "text": {
                        "type": "string",
                        "description": "Text to translate",
                        "required": True
                    },
                    "source_language": {
                        "type": "string",
                        "description": "Source language code",
                        "required": False
                    },
                    "target_language": {
                        "type": "string",
                        "description": "Target language code",
                        "required": True
                    }
                }
            )
        ]
    
    def _define_test_cases(self) -> List[TestCase]:
        """Define comprehensive test cases"""
        return [
            # Simple cases - Easy
            TestCase(
                id="simple_01",
                prompt="What's the weather in Paris?",
                expected_tool="get_weather",
                expected_params={"location": "Paris"},
                category="simple",
                difficulty="easy"
            ),
            TestCase(
                id="simple_02",
                prompt="Calculate 157 * 89",
                expected_tool="calculate",
                expected_params={"expression": "157 * 89"},
                category="simple",
                difficulty="easy"
            ),
            TestCase(
                id="simple_03",
                prompt="What's the current price of AAPL stock?",
                expected_tool="get_stock_price",
                expected_params={"symbol": "AAPL"},
                category="simple",
                difficulty="easy"
            ),
            TestCase(
                id="simple_04",
                prompt="Search for users named John",
                expected_tool="search_database",
                expected_params={"query": "John"},
                category="simple",
                difficulty="easy"
            ),
            TestCase(
                id="simple_05",
                prompt="Translate 'hello world' to Spanish",
                expected_tool="translate_text",
                expected_params={"text": "hello world", "target_language": "Spanish"},
                category="simple",
                difficulty="easy"
            ),
            
            # Medium complexity
            TestCase(
                id="medium_01",
                prompt="Check the weather in Tokyo in fahrenheit",
                expected_tool="get_weather",
                expected_params={"location": "Tokyo", "units": "fahrenheit"},
                category="simple",
                difficulty="medium"
            ),
            TestCase(
                id="medium_02",
                prompt="Search for users named John with age over 25, limit to 10 results",
                expected_tool="search_database",
                expected_params={
                    "query": "John",
                    "limit": 10
                },
                category="simple",
                difficulty="medium"
            ),
            TestCase(
                id="medium_03",
                prompt="Send an email to boss@company.com with subject 'Weekly Report' saying I'll submit it by Friday",
                expected_tool="send_email",
                expected_params={
                    "to": "boss@company.com",
                    "subject": "Weekly Report",
                    "body": "I'll submit it by Friday"
                },
                category="simple",
                difficulty="medium"
            ),
            TestCase(
                id="medium_04",
                prompt="Book a dentist appointment for next Monday at 2 PM",
                expected_tool="book_appointment",
                expected_params={
                    "service": "dentist",
                    "date": "next Monday",
                    "time": "2 PM"
                },
                category="simple",
                difficulty="medium"
            ),
            TestCase(
                id="medium_05",
                prompt="What is the square root of 12345?",
                expected_tool="calculate",
                expected_params={"expression": "sqrt(12345)"},
                category="simple",
                difficulty="medium"
            ),
            
            # Hard / Edge cases
            TestCase(
                id="hard_01",
                prompt="What's the weather?",  # Missing location
                expected_tool="get_weather",
                expected_params={},
                category="edge_case",
                difficulty="hard"
            ),
            TestCase(
                id="hard_02",
                prompt="Calculate the area of a circle with radius 5",
                expected_tool="calculate",
                expected_params={"expression": "pi * 5^2"},
                category="simple",
                difficulty="hard"
            ),
            TestCase(
                id="hard_03",
                prompt="Email john about the meeting tomorrow",  # Ambiguous
                expected_tool="send_email",
                expected_params={"to": "john"},
                category="edge_case",
                difficulty="hard"
            ),
            TestCase(
                id="hard_04",
                prompt="How much is Tesla stock worth?",
                expected_tool="get_stock_price",
                expected_params={"symbol": "TSLA"},
                category="simple",
                difficulty="hard"
            ),
            TestCase(
                id="hard_05",
                prompt="Find all customers who bought product X in the last month",
                expected_tool="search_database",
                expected_params={"query": "product X"},
                category="simple",
                difficulty="hard"
            ),
        ]
    
    def _calculate_param_accuracy(self, expected: Dict, actual: Dict) -> float:
        """Calculate parameter matching accuracy"""
        if not expected:
            return 1.0 if not actual else 0.5
        
        if not actual:
            return 0.0
        
        # Check how many expected params are present and roughly correct
        matching = 0
        for key in expected:
            if key in actual:
                expected_val = str(expected[key]).lower()
                actual_val = str(actual.get(key, '')).lower()
                # Allow partial matching for flexibility
                if expected_val in actual_val or actual_val in expected_val:
                    matching += 1
        
        return matching / len(expected) if expected else 1.0
    
    def test_anthropic_model(self, model: str, api_key: str, 
                            test_case: TestCase) -> TestResult:
        """Test Anthropic Claude model"""
        try:
            import anthropic
        except ImportError:
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=0,
                error="anthropic package not installed. Run: pip install anthropic"
            )
        
        client = anthropic.Anthropic(api_key=api_key)
        
        start_time = time.time()
        try:
            response = client.messages.create(
                model=model,
                max_tokens=1024,
                tools=[tool.to_anthropic_format() for tool in self.tools],
                messages=[{"role": "user", "content": test_case.prompt}]
            )
            latency = (time.time() - start_time) * 1000
            
            # Extract tool call
            tool_use = None
            for block in response.content:
                if block.type == "tool_use":
                    tool_use = block
                    break
            
            if not tool_use:
                return TestResult(
                    test_id=test_case.id,
                    model_name=model,
                    success=False,
                    tool_selected=None,
                    params_extracted={},
                    latency_ms=latency,
                    error="No tool call generated"
                )
            
            tool_accuracy = 1.0 if tool_use.name == test_case.expected_tool else 0.0
            param_accuracy = self._calculate_param_accuracy(
                test_case.expected_params, 
                tool_use.input
            )
            
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=tool_use.name == test_case.expected_tool,
                tool_selected=tool_use.name,
                params_extracted=tool_use.input,
                latency_ms=latency,
                tool_accuracy=tool_accuracy,
                param_accuracy=param_accuracy
            )
            
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error=str(e)
            )
    
    def test_openai_model(self, model: str, api_key: str, 
                         test_case: TestCase) -> TestResult:
        """Test OpenAI model"""
        try:
            import openai
        except ImportError:
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=0,
                error="openai package not installed. Run: pip install openai"
            )
        
        client = openai.OpenAI(api_key=api_key)
        
        start_time = time.time()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": test_case.prompt}],
                tools=[tool.to_openai_format() for tool in self.tools],
                tool_choice="auto"
            )
            latency = (time.time() - start_time) * 1000
            
            message = response.choices[0].message
            
            if not message.tool_calls:
                return TestResult(
                    test_id=test_case.id,
                    model_name=model,
                    success=False,
                    tool_selected=None,
                    params_extracted={},
                    latency_ms=latency,
                    error="No tool call generated"
                )
            
            tool_call = message.tool_calls[0]
            params = json.loads(tool_call.function.arguments)
            
            tool_accuracy = 1.0 if tool_call.function.name == test_case.expected_tool else 0.0
            param_accuracy = self._calculate_param_accuracy(
                test_case.expected_params, 
                params
            )
            
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=tool_call.function.name == test_case.expected_tool,
                tool_selected=tool_call.function.name,
                params_extracted=params,
                latency_ms=latency,
                tool_accuracy=tool_accuracy,
                param_accuracy=param_accuracy
            )
            
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error=str(e)
            )
    
    def test_gemini_model(self, model: str, api_key: str,
                         test_case: TestCase) -> TestResult:
        """Test Google Gemini model"""
        start_time = time.time()

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error="google-genai package not installed. Run: pip install google-genai"
            )

        try:
            client = genai.Client(api_key=api_key)

            # Prepare tools for Gemini using the new API format
            function_declarations = []
            for tool in self.tools:
                tool_schema = tool.to_gemini_format()
                function = types.FunctionDeclaration(
                    name=tool_schema["name"],
                    description=tool_schema["description"],
                    parameters_json_schema=tool_schema["parameters_json_schema"]
                )
                function_declarations.append(function)

            gemini_tool = types.Tool(function_declarations=function_declarations)

            # Make the request
            response = client.models.generate_content(
                model=model,
                contents=test_case.prompt,
                config=types.GenerateContentConfig(tools=[gemini_tool])
            )
            latency = (time.time() - start_time) * 1000

            # Check if function calls were made
            if not response.function_calls:
                return TestResult(
                    test_id=test_case.id,
                    model_name=model,
                    success=False,
                    tool_selected=None,
                    params_extracted={},
                    latency_ms=latency,
                    error="No function call generated"
                )

            # Get the first function call
            function_call = response.function_calls[0]

            # Extract parameters
            params = dict(function_call.args) if function_call.args else {}

            # Calculate accuracies
            tool_accuracy = 1.0 if function_call.name == test_case.expected_tool else 0.0
            param_accuracy = self._calculate_param_accuracy(
                test_case.expected_params,
                params
            )

            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=function_call.name == test_case.expected_tool,
                tool_selected=function_call.name,
                params_extracted=params,
                latency_ms=latency,
                tool_accuracy=tool_accuracy,
                param_accuracy=param_accuracy
            )

        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error=str(e)
            )
    
    def test_ollama_model(self, model: str, base_url: str,
                         test_case: TestCase) -> TestResult:
        """Test Ollama model via OpenAI-compatible API"""
        start_time = time.time()

        try:
            import openai
        except ImportError:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error="openai package not installed. Run: pip install openai"
            )

        try:
            # Create OpenAI client configured for Ollama
            client = openai.OpenAI(
                base_url=base_url,
                api_key='ollama'  # Ollama doesn't require a real API key
            )

            # Prepare tools for Ollama (OpenAI format)
            tools = [tool.to_ollama_format() for tool in self.tools]

            # Make the request
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": test_case.prompt}],
                tools=tools,
                tool_choice="auto"
            )

            latency = (time.time() - start_time) * 1000

            message = response.choices[0].message

            if not message.tool_calls:
                return TestResult(
                    test_id=test_case.id,
                    model_name=model,
                    success=False,
                    tool_selected=None,
                    params_extracted={},
                    latency_ms=latency,
                    error="No tool calls found in response"
                )

            tool_call = message.tool_calls[0]
            function_name = tool_call.function.name

            # Parse parameters
            try:
                params = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                params = {}

            # Calculate accuracies
            tool_accuracy = 1.0 if function_name == test_case.expected_tool else 0.0
            param_accuracy = self._calculate_param_accuracy(
                test_case.expected_params,
                params
            )

            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=function_name == test_case.expected_tool,
                tool_selected=function_name,
                params_extracted=params,
                latency_ms=latency,
                tool_accuracy=tool_accuracy,
                param_accuracy=param_accuracy
            )

        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return TestResult(
                test_id=test_case.id,
                model_name=model,
                success=False,
                tool_selected=None,
                params_extracted={},
                latency_ms=latency,
                error=str(e)
            )
    
    def run_test_suite(self, models_config: List[Dict[str, str]]) -> List[TestResult]:
        """
        Run full test suite across multiple models
        
        models_config format:
        [
            {"provider": "anthropic", "model": "claude-3-5-sonnet-20241022", "api_key": "..."},
            {"provider": "openai", "model": "gpt-4-turbo-preview", "api_key": "..."},
            {"provider": "gemini", "model": "gemini-1.5-pro", "api_key": "..."},
            {"provider": "ollama", "model": "llama3.1:8b", "base_url": "http://localhost:11434/v1"},
        ]
        """
        all_results = []
        
        for model_config in models_config:
            provider = model_config["provider"]
            model = model_config["model"]
            
            print(f"\nTesting {provider} - {model}")
            print("=" * 60)
            
            for test_case in self.test_cases:
                print(f"Running test: {test_case.id} ({test_case.difficulty})... ", end="")
                
                if provider == "anthropic":
                    api_key = model_config["api_key"]
                    result = self.test_anthropic_model(model, api_key, test_case)
                elif provider == "openai":
                    api_key = model_config["api_key"]
                    result = self.test_openai_model(model, api_key, test_case)
                elif provider == "gemini":
                    api_key = model_config["api_key"]
                    result = self.test_gemini_model(model, api_key, test_case)
                elif provider == "ollama":
                    base_url = model_config.get("base_url", "http://localhost:11434/v1")
                    result = self.test_ollama_model(model, base_url, test_case)
                else:
                    print(f"Unknown provider: {provider}")
                    continue
                
                all_results.append(result)
                status = "✓ PASS" if result.success else "✗ FAIL"
                print(f"{status} ({result.latency_ms:.0f}ms)")
                
                if result.error:
                    print(f"  Error: {result.error}")
                
                # Rate limiting to avoid API throttling
                time.sleep(0.5)
        
        self.results = all_results
        return all_results
    
    def generate_report(self, results: List[TestResult]) -> Dict[str, Any]:
        """Generate comprehensive test report"""
        models = list(set(r.model_name for r in results))
        
        report = {
            "summary": {},
            "by_model": {},
            "by_category": {},
            "detailed_results": []
        }
        
        for model in models:
            model_results = [r for r in results if r.model_name == model]
            
            total_tests = len(model_results)
            successful_tests = sum(1 for r in model_results if r.success)
            avg_latency = sum(r.latency_ms for r in model_results) / total_tests if total_tests > 0 else 0
            avg_tool_acc = sum(r.tool_accuracy for r in model_results) / total_tests if total_tests > 0 else 0
            avg_param_acc = sum(r.param_accuracy for r in model_results) / total_tests if total_tests > 0 else 0
            
            report["by_model"][model] = {
                "total_tests": total_tests,
                "success_count": successful_tests,
                "success_rate": successful_tests / total_tests * 100 if total_tests > 0 else 0,
                "avg_latency_ms": avg_latency,
                "avg_tool_accuracy": avg_tool_acc * 100,
                "avg_param_accuracy": avg_param_acc * 100,
                "errors": [r.error for r in model_results if r.error]
            }
        
        # By category analysis
        categories = list(set(self._get_test_category(r.test_id) for r in results))
        for category in categories:
            category_results = [r for r in results if self._get_test_category(r.test_id) == category]
            if category_results:
                success_rate = sum(1 for r in category_results if r.success) / len(category_results) * 100
                report["by_category"][category] = {
                    "total": len(category_results),
                    "success_rate": success_rate
                }
        
        # Overall summary
        report["summary"] = {
            "total_tests": len(results),
            "models_tested": len(models),
            "timestamp": datetime.now().isoformat(),
            "overall_success_rate": sum(1 for r in results if r.success) / len(results) * 100 if results else 0
        }
        
        # Detailed results
        report["detailed_results"] = results
        
        return report
    
    def _get_test_category(self, test_id: str) -> str:
        """Get category for a test case"""
        for tc in self.test_cases:
            if tc.id == test_id:
                return tc.category
        return "unknown"
    
    def print_report(self, report: Dict[str, Any]):
        """Print formatted report"""
        print("\n" + "=" * 80)
        print("TOOL CALLING BENCHMARK REPORT")
        print("=" * 80)
        
        print(f"\nTest run completed at: {report['summary']['timestamp']}")
        print(f"Total tests executed: {report['summary']['total_tests']}")
        print(f"Models tested: {report['summary']['models_tested']}")
        print(f"Overall success rate: {report['summary']['overall_success_rate']:.1f}%")
        
        print("\n" + "-" * 80)
        print("RESULTS BY MODEL")
        print("-" * 80)
        
        for model, stats in report["by_model"].items():
            print(f"\n{model}:")
            print(f"  Success Rate:        {stats['success_rate']:.1f}%")
            print(f"  Tool Accuracy:       {stats['avg_tool_accuracy']:.1f}%")
            print(f"  Param Accuracy:      {stats['avg_param_accuracy']:.1f}%")
            print(f"  Avg Latency:         {stats['avg_latency_ms']:.0f}ms")
            print(f"  Tests Passed:        {stats['success_count']}/{stats['total_tests']}")
            if stats['errors']:
                print(f"  Errors encountered:  {len(stats['errors'])}")
        
        if report.get("by_category"):
            print("\n" + "-" * 80)
            print("RESULTS BY CATEGORY")
            print("-" * 80)
            for category, stats in report["by_category"].items():
                print(f"  {category:15s}: {stats['success_rate']:.1f}% ({stats['total']} tests)")
        
        print("\n" + "=" * 80)
    
    def save_report(self, report: Dict[str, Any], filename: str = "tool_test_report.json"):
        """Save report to JSON file"""
        # Convert TestResult objects to dicts
        serializable_report = {
            "summary": report["summary"],
            "by_model": report["by_model"],
            "by_category": report.get("by_category", {}),
            "detailed_results": [
                {
                    "test_id": r.test_id,
                    "model": r.model_name,
                    "success": r.success,
                    "tool_selected": r.tool_selected,
                    "params": r.params_extracted,
                    "latency_ms": r.latency_ms,
                    "tool_accuracy": r.tool_accuracy,
                    "param_accuracy": r.param_accuracy,
                    "error": r.error
                }
                for r in report["detailed_results"]
            ]
        }
        
        with open(filename, 'w') as f:
            json.dump(serializable_report, f, indent=2)
        print(f"\nReport saved to: {filename}")
    
    # ==================== CONFUSION MATRIX  ====================
    
    def generate_confusion_matrix(self, results: List[TestResult]) -> Dict[str, Any]:
        """
        Generate confusion matrix showing expected vs predicted tools
        """
        # Get all unique tools
        all_tools = set()
        for result in results:
            test_case = next((tc for tc in self.test_cases if tc.id == result.test_id), None)
            if test_case:
                all_tools.add(test_case.expected_tool)
            if result.tool_selected:
                all_tools.add(result.tool_selected)
        
        # Add "No_Tool" if any test failed to call a tool
        if any(r.tool_selected is None for r in results):
            all_tools.add("No_Tool")
        
        tools = sorted(list(all_tools))
        n_tools = len(tools)
        tool_to_idx = {tool: idx for idx, tool in enumerate(tools)}
        
        # Initialize matrix
        matrix = np.zeros((n_tools, n_tools), dtype=int)
        
        # Fill matrix
        for result in results:
            test_case = next((tc for tc in self.test_cases if tc.id == result.test_id), None)
            if not test_case:
                continue
            
            expected = test_case.expected_tool
            predicted = result.tool_selected if result.tool_selected else "No_Tool"
            
            exp_idx = tool_to_idx[expected]
            pred_idx = tool_to_idx[predicted]
            matrix[exp_idx, pred_idx] += 1
        
        return {
            "matrix": matrix,
            "tools": tools,
            "n_tools": n_tools
        }
    
    def calculate_metrics_from_confusion_matrix(self, confusion_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate precision, recall, and F1-score for each tool
        """
        matrix = confusion_data["matrix"]
        tools = confusion_data["tools"]
        
        metrics = {}
        
        for i, tool in enumerate(tools):
            # True Positives: diagonal element
            tp = matrix[i, i]
            
            # False Positives: sum of column minus TP
            fp = matrix[:, i].sum() - tp
            
            # False Negatives: sum of row minus TP
            fn = matrix[i, :].sum() - tp
            
            # Calculate metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            metrics[tool] = {
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "support": int(matrix[i, :].sum())  # Total expected instances
            }
        
        # Overall accuracy
        total_correct = np.trace(matrix)
        total = matrix.sum()
        overall_accuracy = total_correct / total if total > 0 else 0.0
        
        # Macro averages (unweighted average across all tools)
        macro_precision = np.mean([m["precision"] for m in metrics.values()])
        macro_recall = np.mean([m["recall"] for m in metrics.values()])
        macro_f1 = np.mean([m["f1_score"] for m in metrics.values()])
        
        return {
            "per_tool": metrics,
            "overall_accuracy": overall_accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1
        }
    
    def plot_confusion_matrix(self, confusion_data: Dict[str, Any], 
                             model_name: str = "Model",
                             normalize: bool = False,
                             save_path: Optional[str] = None):
        """
        Plot confusion matrix as heatmap
        
        Args:
            normalize: If True, show percentages instead of counts
        """
        matrix = confusion_data["matrix"]
        tools = confusion_data["tools"]
        
        if normalize:
            # Normalize by row (show as percentage of expected)
            row_sums = matrix.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # Avoid division by zero
            display_matrix = (matrix / row_sums * 100).astype(int)
            fmt = 'd'
            cmap = 'RdYlGn'
            cbar_label = 'Percentage (%)'
        else:
            display_matrix = matrix
            fmt = 'd'
            cmap = 'Blues'
            cbar_label = 'Count'
        
        # Create plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(display_matrix, 
                   annot=True, 
                   fmt=fmt, 
                   cmap=cmap,
                   xticklabels=tools, 
                   yticklabels=tools,
                   cbar_kws={'label': cbar_label},
                   linewidths=0.5,
                   linecolor='gray')
        
        plt.title(f'Confusion Matrix - {model_name}\n{"(Normalized by Row)" if normalize else "(Absolute Counts)"}',
                 fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('Expected Tool', fontsize=12)
        plt.xlabel('Predicted Tool', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            # Ensure directory exists
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        plt.close()
    
    def print_confusion_matrix_report(self, confusion_data: Dict[str, Any], 
                                     metrics: Dict[str, Any],
                                     model_name: str = "Model"):
        """
        Print text-based confusion matrix report
        """
        matrix = confusion_data["matrix"]
        tools = confusion_data["tools"]
        
        print("\n" + "=" * 80)
        print(f"CONFUSION MATRIX ANALYSIS - {model_name}")
        print("=" * 80)
        
        # Print matrix
        print("\nConfusion Matrix (rows=expected, cols=predicted):")
        print("-" * 80)
        
        # Header
        header = "Expected \\ Predicted".ljust(20)
        for tool in tools:
            header += tool[:10].ljust(12)
        print(header)
        print("-" * 80)
        
        # Rows
        for i, expected_tool in enumerate(tools):
            row = expected_tool[:18].ljust(20)
            for j in range(len(tools)):
                row += str(matrix[i, j]).ljust(12)
            print(row)
        
        # Overall metrics
        print("\n" + "-" * 80)
        print("OVERALL METRICS:")
        print(f"  Accuracy:        {metrics['overall_accuracy']:.1%}")
        print(f"  Macro Precision: {metrics['macro_precision']:.1%}")
        print(f"  Macro Recall:    {metrics['macro_recall']:.1%}")
        print(f"  Macro F1-Score:  {metrics['macro_f1']:.1%}")
        
        # Per-tool metrics
        print("\n" + "-" * 80)
        print("PER-TOOL METRICS:")
        print(f"{'Tool':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-" * 80)
        
        for tool, tool_metrics in metrics["per_tool"].items():
            print(f"{tool:<20} "
                  f"{tool_metrics['precision']:>10.1%}  "
                  f"{tool_metrics['recall']:>10.1%}  "
                  f"{tool_metrics['f1_score']:>10.1%}  "
                  f"{tool_metrics['support']:>8}")
        
        print("=" * 80)
    
    def analyze_model_comparison(self, results: List[TestResult]) -> Dict[str, Any]:
        """
        Compare multiple models side by side
        """
        models = list(set(r.model_name for r in results))
        
        comparison = {
            "models": models,
            "metrics": {},
            "winner": {}
        }
        
        for model in models:
            model_results = [r for r in results if r.model_name == model]
            confusion_data = self.generate_confusion_matrix(model_results)
            metrics = self.calculate_metrics_from_confusion_matrix(confusion_data)
            
            comparison["metrics"][model] = {
                "accuracy": metrics["overall_accuracy"],
                "precision": metrics["macro_precision"],
                "recall": metrics["macro_recall"],
                "f1_score": metrics["macro_f1"],
                "avg_latency": sum(r.latency_ms for r in model_results) / len(model_results)
            }
        
        # Determine winners
        comparison["winner"]["accuracy"] = max(models, key=lambda m: comparison["metrics"][m]["accuracy"])
        comparison["winner"]["precision"] = max(models, key=lambda m: comparison["metrics"][m]["precision"])
        comparison["winner"]["recall"] = max(models, key=lambda m: comparison["metrics"][m]["recall"])
        comparison["winner"]["f1_score"] = max(models, key=lambda m: comparison["metrics"][m]["f1_score"])
        comparison["winner"]["speed"] = min(models, key=lambda m: comparison["metrics"][m]["avg_latency"])
        
        return comparison
    
    def print_model_comparison(self, comparison: Dict[str, Any]):
        """
        Print side-by-side model comparison
        """
        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)
        
        models = comparison["models"]
        metrics = comparison["metrics"]
        
        # Print metrics table
        print(f"\n{'Metric':<20}", end="")
        for model in models:
            print(f"{model[:25]:<27}", end="")
        print()
        print("-" * 80)
        
        metric_names = ["accuracy", "precision", "recall", "f1_score", "avg_latency"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "Avg Latency (ms)"]
        
        for metric_name, label in zip(metric_names, metric_labels):
            print(f"{label:<20}", end="")
            for model in models:
                value = metrics[model][metric_name]
                if metric_name == "avg_latency":
                    formatted = f"{value:.0f}ms"
                else:
                    formatted = f"{value:.1%}"
                
                # Highlight winner
                if comparison["winner"].get(metric_name) == model or \
                   (metric_name == "avg_latency" and comparison["winner"].get("speed") == model):
                    formatted = f"★ {formatted}"
                
                print(f"{formatted:<27}", end="")
            print()
        
        print("\n★ = Best performer for this metric")
        print("=" * 80)
    
    def plot_accuracy_by_difficulty(self, results: List[TestResult], 
                                   save_path: Optional[str] = None) -> str:
        """
        Create an improved plot showing accuracy vs difficulty across models and overall
        
        Returns the path to the saved plot image
        """
        import pandas as pd
        
        # Prepare data - group by model and difficulty rather than tool
        data_for_df = []
        
        for result in results:
            difficulty = self._get_test_difficulty(result.test_id)
            data_for_df.append({
                'Model': result.model_name,
                'Difficulty': difficulty,
                'Tool_Accuracy': result.tool_accuracy * 100,
                'Param_Accuracy': result.param_accuracy * 100,
                'Overall_Success': 100 if result.success else 0,
                'Test_ID': result.test_id
            })
        
        if not data_for_df:
            print("No data available for accuracy vs difficulty plot")
            return ""
        
        df = pd.DataFrame(data_for_df)
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Tool Calling Performance Analysis by Difficulty', fontsize=16, fontweight='bold', y=0.98)
        
        # Color palette
        colors = plt.cm.Set3(np.linspace(0, 1, len(df['Model'].unique())))
        model_colors = {model: colors[i] for i, model in enumerate(df['Model'].unique())}
        
        difficulties = ['easy', 'medium', 'hard']
        
        # Plot 1: Tool Selection Accuracy by Model and Difficulty
        ax1.set_title('Tool Selection Accuracy', fontweight='bold', fontsize=12)
        
        model_data = df.groupby(['Model', 'Difficulty'])['Tool_Accuracy'].agg(['mean', 'count']).reset_index()
        
        x_offset = np.linspace(-0.3, 0.3, len(df['Model'].unique()))
        
        for i, model in enumerate(df['Model'].unique()):
            model_subset = model_data[model_data['Model'] == model]
            
            x_positions = []
            accuracies = []
            counts = []
            
            for j, difficulty in enumerate(difficulties):
                diff_data = model_subset[model_subset['Difficulty'] == difficulty]
                if not diff_data.empty:
                    x_positions.append(j + x_offset[i])
                    accuracies.append(diff_data['mean'].iloc[0])
                    counts.append(diff_data['count'].iloc[0])
                else:
                    x_positions.append(j + x_offset[i])
                    accuracies.append(0)
                    counts.append(0)
            
            bars = ax1.bar(x_positions, accuracies, width=0.15, 
                          label=model, color=model_colors[model], alpha=0.8)
            
            # Add count annotations
            for bar, count in zip(bars, counts):
                if count > 0:
                    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                            f'{count}', ha='center', va='bottom', fontsize=8)
        
        ax1.set_xlabel('Difficulty Level')
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_xticks(range(len(difficulties)))
        ax1.set_xticklabels(difficulties)
        ax1.set_ylim(0, 105)
        ax1.legend(fontsize=9)
        ax1.grid(axis='y', alpha=0.3)
        
        # Plot 2: Parameter Accuracy by Model and Difficulty
        ax2.set_title('Parameter Extraction Accuracy', fontweight='bold', fontsize=12)
        
        param_data = df.groupby(['Model', 'Difficulty'])['Param_Accuracy'].agg(['mean', 'count']).reset_index()
        
        for i, model in enumerate(df['Model'].unique()):
            model_subset = param_data[param_data['Model'] == model]
            
            x_positions = []
            accuracies = []
            
            for j, difficulty in enumerate(difficulties):
                diff_data = model_subset[model_subset['Difficulty'] == difficulty]
                if not diff_data.empty:
                    x_positions.append(j + x_offset[i])
                    accuracies.append(diff_data['mean'].iloc[0])
                else:
                    x_positions.append(j + x_offset[i])
                    accuracies.append(0)
            
            ax2.bar(x_positions, accuracies, width=0.15, 
                   label=model, color=model_colors[model], alpha=0.8)
        
        ax2.set_xlabel('Difficulty Level')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_xticks(range(len(difficulties)))
        ax2.set_xticklabels(difficulties)
        ax2.set_ylim(0, 105)
        ax2.legend(fontsize=9)
        ax2.grid(axis='y', alpha=0.3)
        
        # Plot 3: Overall Success Rate by Difficulty
        ax3.set_title('Overall Success Rate by Difficulty', fontweight='bold', fontsize=12)
        
        success_data = df.groupby(['Model', 'Difficulty'])['Overall_Success'].agg(['mean', 'count']).reset_index()
        
        for i, model in enumerate(df['Model'].unique()):
            model_subset = success_data[success_data['Model'] == model]
            
            x_positions = []
            success_rates = []
            
            for j, difficulty in enumerate(difficulties):
                diff_data = model_subset[model_subset['Difficulty'] == difficulty]
                if not diff_data.empty:
                    x_positions.append(j + x_offset[i])
                    success_rates.append(diff_data['mean'].iloc[0])
                else:
                    x_positions.append(j + x_offset[i])
                    success_rates.append(0)
            
            ax3.bar(x_positions, success_rates, width=0.15, 
                   label=model, color=model_colors[model], alpha=0.8)
        
        ax3.set_xlabel('Difficulty Level')
        ax3.set_ylabel('Success Rate (%)')
        ax3.set_xticks(range(len(difficulties)))
        ax3.set_xticklabels(difficulties)
        ax3.set_ylim(0, 105)
        ax3.legend(fontsize=9)
        ax3.grid(axis='y', alpha=0.3)
        
        # Plot 4: Trend Lines Showing Performance Drop
        ax4.set_title('Performance Trends Across Difficulty', fontweight='bold', fontsize=12)
        
        for model in df['Model'].unique():
            model_data = df[df['Model'] == model]
            trend_data = model_data.groupby('Difficulty')['Tool_Accuracy'].mean().reset_index()
            
            # Ensure we have data for all difficulties
            full_trend = []
            for difficulty in difficulties:
                subset = trend_data[trend_data['Difficulty'] == difficulty]
                if not subset.empty:
                    full_trend.append(subset['Tool_Accuracy'].iloc[0])
                else:
                    full_trend.append(0)
            
            ax4.plot(difficulties, full_trend, marker='o', linewidth=2.5, 
                    markersize=8, label=model, color=model_colors[model])
        
        ax4.set_xlabel('Difficulty Level')
        ax4.set_ylabel('Tool Selection Accuracy (%)')
        ax4.set_ylim(0, 105)
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
        
        # Add performance drop indicators
        for model in df['Model'].unique():
            model_data = df[df['Model'] == model]
            easy_acc = model_data[model_data['Difficulty'] == 'easy']['Tool_Accuracy'].mean()
            hard_acc = model_data[model_data['Difficulty'] == 'hard']['Tool_Accuracy'].mean()
            
            if not np.isnan(easy_acc) and not np.isnan(hard_acc):
                drop = easy_acc - hard_acc
                if drop > 10:  # Significant drop
                    ax4.annotate(f'{drop:.1f}% drop', 
                               xy=('hard', hard_acc), xytext=('medium', hard_acc + 15),
                               arrowprops=dict(arrowstyle='->', color=model_colors[model], alpha=0.7),
                               fontsize=8, color=model_colors[model])
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)

        # Save the plot
        if not save_path:
            save_path = "reports/plots/accuracy_by_difficulty.png"

        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Enhanced accuracy by difficulty plot saved to: {save_path}")

        return save_path
    
    def _get_test_difficulty(self, test_id: str) -> str:
        """Extract difficulty from test case based on test_id"""
        for test_case in self._define_test_cases():
            if test_case.id == test_id:
                return test_case.difficulty
        return "unknown"

    def _generate_difficulty_plots_for_markdown(self, results: List[TestResult],
                                               plots_dir: str) -> Optional[str]:
        """
        Generate comprehensive difficulty-level performance plots for markdown report
        Returns path to saved plot
        """
        import pandas as pd
        import os

        # Prepare data
        data_for_df = []
        for result in results:
            difficulty = self._get_test_difficulty(result.test_id)
            data_for_df.append({
                'Model': result.model_name,
                'Difficulty': difficulty,
                'Tool_Accuracy': result.tool_accuracy * 100,
                'Param_Accuracy': result.param_accuracy * 100,
                'Overall_Success': 100 if result.success else 0,
                'Latency': result.latency_ms
            })

        if not data_for_df:
            return None

        df = pd.DataFrame(data_for_df)

        # Set seaborn style
        sns.set_style("whitegrid")
        sns.set_palette("husl")

        # Create figure with 3 subplots (horizontal layout)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Model Performance by Difficulty Level', fontsize=16, fontweight='bold', y=1.02)

        # Ensure difficulty order
        difficulty_order = ['easy', 'medium', 'hard']

        # Plot 1: Tool Call Success Rate
        sns.barplot(data=df, x='Difficulty', y='Tool_Accuracy', hue='Model',
                   order=difficulty_order, ax=ax1, alpha=0.8)
        ax1.set_title('Tool Call Success Rate', fontweight='bold', fontsize=12)
        ax1.set_xlabel('Difficulty Level', fontsize=10)
        ax1.set_ylabel('Success Rate (%)', fontsize=10)
        ax1.set_ylim(0, 105)
        ax1.legend(fontsize=8, title='Model')
        ax1.grid(axis='y', alpha=0.3)

        # Plot 2: Parameter Extraction Accuracy
        sns.barplot(data=df, x='Difficulty', y='Param_Accuracy', hue='Model',
                   order=difficulty_order, ax=ax2, alpha=0.8)
        ax2.set_title('Parameter Extraction Accuracy', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Difficulty Level', fontsize=10)
        ax2.set_ylabel('Accuracy (%)', fontsize=10)
        ax2.set_ylim(0, 105)
        ax2.legend(fontsize=8, title='Model')
        ax2.grid(axis='y', alpha=0.3)

        # Plot 3: Average Latency
        sns.barplot(data=df, x='Difficulty', y='Latency', hue='Model',
                   order=difficulty_order, ax=ax3, alpha=0.8)
        ax3.set_title('Average Latency', fontweight='bold', fontsize=12)
        ax3.set_xlabel('Difficulty Level', fontsize=10)
        ax3.set_ylabel('Latency (ms)', fontsize=10)
        ax3.legend(fontsize=8, title='Model')
        ax3.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        # Save plot
        save_path = os.path.join(plots_dir, "performance_by_difficulty.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Difficulty performance plot saved to: {save_path}")
        return save_path

    def _generate_confusion_matrix_for_markdown(self, results: List[TestResult],
                                               model_name: str,
                                               plots_dir: str) -> Optional[str]:
        """
        Generate confusion matrix visualization (combined matrix + heatmap) for markdown report
        Returns path to saved plot
        """
        import os

        # Generate confusion matrix data
        confusion_data = self.generate_confusion_matrix(results)
        metrics = self.calculate_metrics_from_confusion_matrix(confusion_data)

        matrix = confusion_data["matrix"]
        tools = confusion_data["tools"]

        # Create figure with 2 subplots side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold', y=0.98)

        # Left plot: Raw counts
        sns.heatmap(matrix,
                   annot=True,
                   fmt='d',
                   cmap='Blues',
                   xticklabels=tools,
                   yticklabels=tools,
                   cbar_kws={'label': 'Count'},
                   linewidths=0.5,
                   linecolor='gray',
                   ax=ax1)

        ax1.set_title('Absolute Counts', fontsize=12, fontweight='bold', pad=10)
        ax1.set_ylabel('Expected Tool', fontsize=11)
        ax1.set_xlabel('Predicted Tool', fontsize=11)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

        # Right plot: Normalized percentages
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        normalized_matrix = (matrix / row_sums * 100).astype(int)

        sns.heatmap(normalized_matrix,
                   annot=True,
                   fmt='d',
                   cmap='RdYlGn',
                   xticklabels=tools,
                   yticklabels=tools,
                   cbar_kws={'label': 'Percentage (%)'},
                   linewidths=0.5,
                   linecolor='gray',
                   ax=ax2,
                   vmin=0,
                   vmax=100)

        ax2.set_title('Normalized by Row (%)', fontsize=12, fontweight='bold', pad=10)
        ax2.set_ylabel('Expected Tool', fontsize=11)
        ax2.set_xlabel('Predicted Tool', fontsize=11)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        ax2.set_yticklabels(ax2.get_yticklabels(), rotation=0)

        # Add metrics summary below
        metrics_text = (
            f"Accuracy: {metrics['overall_accuracy']:.1%} | "
            f"Precision: {metrics['macro_precision']:.1%} | "
            f"Recall: {metrics['macro_recall']:.1%} | "
            f"F1: {metrics['macro_f1']:.1%}"
        )
        fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()
        plt.subplots_adjust(bottom=0.08, top=0.92)

        # Save plot
        safe_model_name = model_name.replace('/', '_').replace(':', '_')
        save_path = os.path.join(plots_dir, f"confusion_matrix_{safe_model_name}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Confusion matrix saved to: {save_path}")
        return save_path

    def export_markdown_report(self, report: Dict[str, Any], results: List[TestResult],
                             filename: str = "tool_test_report.md") -> str:
        """
        Export simplified test report as markdown with per-model metrics and visualizations

        Returns the path to the generated markdown file
        """
        import os

        # Ensure plots directory exists
        plots_dir = os.path.join(os.path.dirname(filename), "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Start building markdown content
        md_content = []

        # Title and summary
        md_content.append("# Tool Calling Evaluation Report")
        md_content.append("")
        md_content.append(f"**Generated:** {report['summary']['timestamp']}")
        md_content.append("")

        # Calculate overall aggregate statistics
        all_latencies = [r.latency_ms for r in results]
        overall_success_rate = sum(1 for r in results if r.success) / len(results) * 100 if results else 0
        overall_param_accuracy = sum(r.param_accuracy for r in results) / len(results) * 100 if results else 0
        avg_latency_overall = np.mean(all_latencies) if all_latencies else 0
        p75_latency_overall = np.percentile(all_latencies, 75) if all_latencies else 0
        p95_latency_overall = np.percentile(all_latencies, 95) if all_latencies else 0

        # Overall Performance Summary section (as table)
        md_content.append("## Overall Performance Summary")
        md_content.append("")
        md_content.append(f"**Total Test Cases**: {report['summary']['total_tests']}")
        md_content.append("")
        md_content.append("| Model | Success Rate (%) | Parameter Extraction Accuracy (%) | Avg Latency (ms) | P75 Latency (ms) | P95 Latency (ms) |")
        md_content.append("|-------|------------------|-----------------------------------|------------------|------------------|------------------|")

        # Sort models by Success Rate (descending)
        sorted_models_for_summary = sorted(
            report["by_model"].items(),
            key=lambda x: x[1]['success_rate'],
            reverse=True
        )

        # Calculate and display metrics for each model
        for model, data in sorted_models_for_summary:
            # Get detailed results for this model
            model_results = [r for r in results if r.model_name == model]

            # Extract latencies and calculate percentiles
            latencies = [r.latency_ms for r in model_results]
            if latencies:
                avg_latency = np.mean(latencies)
                p75_latency = np.percentile(latencies, 75)
                p95_latency = np.percentile(latencies, 95)
            else:
                avg_latency = 0.0
                p75_latency = 0.0
                p95_latency = 0.0

            md_content.append(
                f"| {model} | {data['success_rate']:.1f} | {data['avg_param_accuracy']:.1f} | "
                f"{avg_latency:.1f} | {p75_latency:.1f} | {p95_latency:.1f} |"
            )

        md_content.append("")

        # Add difficulty visualization plot
        md_content.append("## Model Performance by Difficulty Level")
        difficulty_plot_path = self._generate_difficulty_plots_for_markdown(results, plots_dir)
        if difficulty_plot_path:
            rel_path = os.path.relpath(difficulty_plot_path, os.path.dirname(filename))
            md_content.append(f"![Performance by Difficulty]({rel_path})")
            md_content.append("")
        md_content.append("")

        # Metric definitions
        md_content.append("## Metric Definitions")
        md_content.append("")
        md_content.append("- **Success Rate**: Percentage of test cases where the model correctly selected the intended tool")
        md_content.append("- **Parameter Extraction Accuracy**: Percentage accuracy in extracting the correct parameters for tool calls")
        md_content.append("- **Avg Latency**: Average response time in milliseconds")
        md_content.append("- **P75 Latency**: 75th percentile latency (75% of requests completed within this time)")
        md_content.append("- **P95 Latency**: 95th percentile latency (95% of requests completed within this time)")
        md_content.append("")

        # Generate and add confusion matrices
        md_content.append("## Confusion Matrices")
        md_content.append("")
        md_content.append("The following confusion matrices show expected vs. predicted tool selections for each model:")
        md_content.append("")

        models = list(set(r.model_name for r in results))
        for model in sorted(models):
            md_content.append(f"### {model}")
            md_content.append("")

            model_results = [r for r in results if r.model_name == model]
            confusion_matrix_path = self._generate_confusion_matrix_for_markdown(model_results, model, plots_dir)

            if confusion_matrix_path:
                rel_path = os.path.relpath(confusion_matrix_path, os.path.dirname(filename))
                md_content.append(f"![Confusion Matrix - {model}]({rel_path})")
                md_content.append("")

        # Write to file
        with open(filename, 'w', encoding='utf-8') as f:
            f.write('\n'.join(md_content))

        print(f"Markdown report saved to: {filename}")
        return filename


# ==================== USAGE EXAMPLE ====================

def main():
    """
    Main function to run the complete testing suite
    """
    print("=" * 80)
    print("LLM TOOL CALLING CAPABILITY TESTER")
    print("=" * 80)


    # Create output directories
    os.makedirs("reports", exist_ok=True)
    os.makedirs("reports/plots", exist_ok=True)
    print("\n📁 Output directories created: ./reports and ./reports/plots")

    # Initialize tester
    tester = ToolCallTester()
    
    # Run tests
    print("\n🚀 Starting test suite...")
    print(f"📋 Total test cases: {len(tester.test_cases)}")
    print(f"🤖 Models to test: {len(models_to_test)}\n")
    
    results = tester.run_test_suite(models_to_test)
    
    # Generate and print basic report
    print("\n" + "=" * 80)
    print("GENERATING REPORTS...")
    print("=" * 80)

    report = tester.generate_report(results)
    tester.print_report(report)

    # Save basic report
    tester.save_report(report, "reports/tool_calling_report.json")

    # Generate markdown report
    print(f"\n📝 Generating markdown report...")
    tester.export_markdown_report(report, results, "reports/tool_calling_report.md")

    # Final summary
    print("\n" + "=" * 80)
    print("✅ TESTING COMPLETE")
    print("=" * 80)
    print(f"\n📁 Generated files:")
    print(f"   Reports (./reports/):")
    print(f"     • tool_calling_report.json")
    print(f"     • tool_calling_report.md")

    print("\n" + "=" * 80)


# ==================== HELPER FUNCTION FOR CUSTOM TEST CASES ====================

def create_custom_test_case(
    test_id: str,
    prompt: str,
    expected_tool: str,
    expected_params: Dict[str, Any],
    category: str = "custom",
    difficulty: str = "medium"
) -> TestCase:
    """
    Helper function to easily create custom test cases
    
    Example:
        custom_test = create_custom_test_case(
            test_id="custom_01",
            prompt="What's 2+2?",
            expected_tool="calculate",
            expected_params={"expression": "2+2"},
            difficulty="easy"
        )
    """
    return TestCase(
        id=test_id,
        prompt=prompt,
        expected_tool=expected_tool,
        expected_params=expected_params,
        category=category,
        difficulty=difficulty
    )



# ==================== HELPER FUNCTION TO REGENERATE REPORTS ====================

def regenerate_markdown_from_json(json_path: str = "reports/tool_calling_report.json",
                                  markdown_path: str = "reports/tool_calling_report.md"):
    """
    Regenerate markdown report with visualizations from existing JSON data

    Usage:
        python tool_calling_tester.py --regenerate
    """
    print("=" * 80)
    print("REGENERATING MARKDOWN REPORT FROM JSON")
    print("=" * 80)

    # Load the existing JSON report
    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"\n✓ Loaded data from {json_path}")

    # Convert detailed results back to TestResult objects
    results = []
    for item in data['detailed_results']:
        result = TestResult(
            test_id=item['test_id'],
            model_name=item['model'],
            success=item['success'],
            tool_selected=item['tool_selected'],
            params_extracted=item['params'],
            latency_ms=item['latency_ms'],
            error=item.get('error'),
            tool_accuracy=item['tool_accuracy'],
            param_accuracy=item['param_accuracy']
        )
        results.append(result)

    print(f"✓ Converted {len(results)} test results")

    # Create tester instance
    tester = ToolCallTester()

    # Generate report structure
    report = tester.generate_report(results)

    # Export markdown with visualizations
    print(f"\n📊 Generating visualizations and markdown report...")
    tester.export_markdown_report(report, results, markdown_path)

    print("\n" + "=" * 80)
    print("✅ REPORT REGENERATION COMPLETE")
    print("=" * 80)
    print(f"\n📁 Generated files:")
    print(f"   • {markdown_path}")
    print(f"   • reports/plots/performance_by_difficulty.png")
    print(f"   • reports/plots/confusion_matrix_*.png (one per model)")
    print("\n" + "=" * 80)


# ==================== MAIN ====================

if __name__ == "__main__":
    import sys

    # Check if --regenerate flag is provided
    if len(sys.argv) > 1 and sys.argv[1] == "--regenerate":
        regenerate_markdown_from_json()
    else:
        input("\nPress Enter to start testing...")

        # Run main testing suite
        main()