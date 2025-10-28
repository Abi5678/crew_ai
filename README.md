# CrewAI Multi-Agent System

A multi-agent AI system built with CrewAI for competitive analysis and content strategy using local LLMs (Mistral 7B).

## 🚀 Overview

This project demonstrates a multi-agent AI workflow where specialized agents collaborate to analyze competitors and create marketing strategies. The system uses local LLM inference with llama-cpp-python to run Mistral 7B model entirely on your machine.

## 🤖 Agents

### 1. Market Research Analyst
- **Role**: Analyze competitors and their marketing strategies
- **Specialization**: Market intelligence and competitive analysis
- **Focus**: Coffee subscription market analysis

### 2. Content Strategist
- **Role**: Create compelling marketing strategy documents
- **Specialization**: Content strategy and storytelling
- **Focus**: Sustainable brand marketing

## 📋 Use Case: EcoBrew

The current implementation analyzes **EcoBrew**, a sustainable coffee subscription service, and its competitors:
- Blue Bottle Coffee
- Trade Coffee
- Craft Coffee

The agents work together to:
1. Research competitive marketing strategies
2. Develop content marketing recommendations
3. Create differentiated positioning strategies

## 🛠️ Setup

### Prerequisites

```bash
# Install Python 3.12+
python3 --version

# Install required packages
pip install crewai llama-cpp-python
```

### Model Setup

1. Download Mistral 7B model (or use your own GGUF model)
2. Place it in the `models/` directory:
   ```
   models/mistral-7b-instruct-v0.1.Q4_K_M.gguf
   ```

### Configuration

Update the model path in the code if your model is in a different location:

```python
model_path="/path/to/your/model.gguf"
```

## 🚦 Usage

### Run the Simple Version

```bash
python simple.py
```

### Run the Alternative Implementation

```bash
python multi_agent_crew_ai.py
```

## 📁 Project Structure

```
crew_ai/
├── simple.py                  # Main implementation with EcoBrew analysis
├── multi_agent_crew_ai.py     # Alternative implementation
├── models/                    # Local LLM models (not included)
│   └── mistral-7b-instruct-v0.1.Q4_K_M.gguf
├── .gitignore
└── README.md
```

## 🔧 How It Works

1. **Local LLM Wrapper**: Custom implementation of CrewAI's `BaseLLM` interface
2. **Message Formatting**: Converts CrewAI messages to Mistral's instruction format
3. **Agent Collaboration**: Two agents work sequentially on research and strategy
4. **Task Dependencies**: The content strategist depends on research findings

## 🌟 Features

- ✅ **100% Local**: No API calls, runs entirely on your machine
- ✅ **Privacy-First**: All data stays on your device
- ✅ **Custom LLM Integration**: Easy to integrate different models
- ✅ **Multi-Agent Workflow**: Agents collaborate on complex tasks
- ✅ **Mistral Support**: Optimized for Mistral 7B instruction format

## 🎯 Customization

### Change the Company

Edit the task descriptions in `simple.py`:

```python
task1 = Task(
    description="Analyze the top 3 competitors of YOUR_COMPANY...",
    # ...
)
```

### Use Different Models

Update the `LocalLLMWrapper` class to use different GGUF models or adjust parameters:

```python
llm = Llama(
    model_path="/path/to/your/model.gguf",
    n_ctx=4096,  # Increase context window
    n_threads=8,  # Adjust for your CPU
    n_gpu_layers=1  # Enable GPU acceleration if available
)
```

### Modify Agent Roles

Customize agent roles, goals, and backstories for your use case:

```python
researcher = Agent(
    role='Your Custom Role',
    goal='Your specific goal',
    backstory='Your agent's expertise',
    # ...
)
```

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Feel free to fork this repository and submit pull requests.

## 📞 Contact

For questions or issues, please open an issue on GitHub.

---

**Built with ❤️ using CrewAI and llama-cpp-python**

