



from llama_cpp import Llama
from crewai.llm import BaseLLM
from typing import List, Dict, Any, Optional

llm = Llama(
    model_path="/Users/abishek/PycharmProjects/crew_ai/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=4,
    n_gpu_layers=0
)

def local_llm(prompt: str) -> str:
    output = llm(prompt, max_tokens=500, stop=["</s>"])
    return output["choices"][0]["text"].strip()

class LocalLLMWrapper(BaseLLM):
    def __init__(self, engine):
        super().__init__(model="local-mistral-7b", temperature=0.7)
        self.engine = engine
        
    def _messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert CrewAI message format to prompt"""
        prompt_parts = []
        for message in messages:
            role = message.get('role', 'user')
            content = message.get('content', '')
            if role == 'system':
                prompt_parts.append(f"<s>[INST] {content} [/INST]")
            elif role == 'user':
                prompt_parts.append(f"<s>[INST] {content} [/INST]")
            elif role == 'assistant':
                prompt_parts.append(content)
        return "\n".join(prompt_parts)

    def call(self, messages: List[Dict[str, str]], **kwargs) -> str:
        prompt = self._messages_to_prompt(messages)
        return self.engine(prompt)
    
    def supports_function_calling(self) -> bool:
        return False
    
    def supports_stop_words(self) -> bool:
        return True
    
    def get_context_window_size(self) -> int:
        return 2048

llm_wrapper = LocalLLMWrapper(local_llm)

from crewai import Agent

researcher = Agent(
    role='Market Research Analyst for EcoBrew',
    goal='Analyze EcoBrew\'s competitors in the coffee subscription market and identify their marketing strategies',
    backstory='A specialized market intelligence analyst with deep expertise in the coffee and subscription economy. You help coffee brands understand their competitive landscape and identify opportunities.',
    llm=llm_wrapper,
    allow_delegation=False
)

writer = Agent(
    role='Content Strategist for EcoBrew',
    goal='Create a winning content marketing strategy for EcoBrew that differentiates them from competitors',
    backstory='A creative content strategist specializing in sustainable brands and subscription services. You excel at crafting compelling narratives that resonate with eco-conscious consumers.',
    llm=llm_wrapper
)

from crewai import Task

task1 = Task(
    description="Analyze the top 3 competitors of EcoBrew (a sustainable coffee subscription service) and their marketing strategies. Focus on companies like Blue Bottle Coffee, Trade Coffee, and Craft Coffee.",
    agent=researcher,
    expected_output="A summary of 3 competitors with key marketing strategies, including their social media approach, email campaigns, and brand messaging."
)

task2 = Task(
    description="Create a comprehensive content marketing strategy for EcoBrew based on the competitor analysis. Include recommendations for social media content, blog topics, and email marketing campaigns.",
    agent=writer,
    expected_output="A structured document with EcoBrew's content strategy, including specific campaign ideas and content themes that differentiate them from competitors.",
    depends_on=[task1]
)

from crewai import Crew

crew = Crew(
    agents=[researcher, writer],
    tasks=[task1, task2],
    verbose=True  # see what each agent does
)

result = crew.kickoff()
print(result)