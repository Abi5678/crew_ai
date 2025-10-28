from llama_cpp import Llama
from crewai.llm import BaseLLM
from typing import List, Dict, Any, Optional

class LocalLLMWrapper(BaseLLM):
    def __init__(self):
        super().__init__(model="local-mistral-7b", temperature=0.7)
        self.model = Llama(
            model_path="/Users/abishek/PycharmProjects/crew_ai/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
            n_ctx=2048,
            n_threads=4,
            n_gpu_layers=0
        )
    
    def call(self, messages: List[Dict[str, str]], tools: Optional[List[Any]] = None, 
             callbacks: Optional[Any] = None, **kwargs) -> str:
        """Process messages and return LLM response"""
        # Convert messages to prompt format for Mistral
        prompt = self._messages_to_prompt(messages)
        
        max_tokens = kwargs.get('max_tokens', 500)
        temperature = kwargs.get('temperature', 0.7)
        
        output = self.model(prompt, max_tokens=max_tokens, temperature=temperature, stop=["</s>"], echo=False)
        return output["choices"][0]["text"].strip()
    
    def _messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert CrewAI message format to Mistral prompt format"""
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
    
    def supports_function_calling(self) -> bool:
        return False
    
    def supports_stop_words(self) -> bool:
        return True
    
    def get_context_window_size(self) -> int:
        return 2048

llm_wrapper = LocalLLMWrapper()

from crewai import Agent

researcher = Agent(
    role='Market Research Analyst',
    goal='Analyze competitors and summarize their marketing strategies',
    backstory='An expert in market intelligence and competitive analysis.',
    llm=llm_wrapper,
    allow_delegation=False
)

writer = Agent(
    role='Content Strategist',
    goal='Use research to create a compelling marketing strategy document',
    backstory='A seasoned content strategist with a flair for storytelling.',
    llm=llm_wrapper
)

from crewai import Task

task1 = Task(
    description="List top 3 competitors and their marketing strategies based on current trends.",
    agent=researcher,
    expected_output="A summary of 3 competitors with key marketing strategies."
)

task2 = Task(
    description="Create a content marketing strategy based on the competitor summary.",
    agent=writer,
    expected_output="A structured document with our content strategy inspired by competitors.",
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







#
# from llama_cpp import Llama
#
# llm = Llama(
#     model_path="/Users/abishek/PycharmProjects/crew_ai/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
#     n_ctx=2048,
#     n_threads=4,
#     n_gpu_layers=0
# )
#
# def local_llm(prompt: str) -> str:
#     output = llm(prompt, max_tokens=500, stop=["</s>"])
#     return output["choices"][0]["text"].strip()
#
# class LocalLLMWrapper:
#     def __init__(self, engine):
#         self.engine = engine
#
#     def complete(self, prompt: str) -> str:
#         return self.engine(prompt)
#
# llm_wrapper = LocalLLMWrapper(local_llm)
#
# from crewai import Agent
#
# researcher = Agent(
#     role='Market Research Analyst',
#     goal='Analyze competitors and summarize their marketing strategies',
#     backstory='An expert in market intelligence and competitive analysis.',
#     llm=llm_wrapper,
#     allow_delegation=False
# )
#
# writer = Agent(
#     role='Content Strategist',
#     goal='Use research to create a compelling marketing strategy document',
#     backstory='A seasoned content strategist with a flair for storytelling.',
#     llm=llm_wrapper
# )
#
# from crewai import Task
#
# task1 = Task(
#     description="List top 3 competitors and their marketing strategies based on current trends.",
#     agent=researcher,
#     expected_output="A summary of 3 competitors with key marketing strategies."
# )
#
# task2 = Task(
#     description="Create a content marketing strategy based on the competitor summary.",
#     agent=writer,
#     expected_output="A structured document with our content strategy inspired by competitors.",
#     depends_on=[task1]
# )
#
# from crewai import Crew
#
# crew = Crew(
#     agents=[researcher, writer],
#     tasks=[task1, task2],
#     verbose=True  # see what each agent does
# )
#
# result = crew.kickoff()
# print(result)