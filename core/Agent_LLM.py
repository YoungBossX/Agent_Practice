import os
from openai import OpenAI
from typing import Optional
from .llm import LLM

class AgentsLLM(LLM):
    """
    大语言模型集成类
    该类继承自LLM，用于与大语言模型进行交互。
    通过 OpenAI API 进行调用，支持复杂的思考和推理任务
    """
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = "auto",**kwargs
    ):
        
        # 检查provider是否为想处理的'siliconcloud'
        if provider == "siliconcloud":
            print("正在使用自定义的 SiliconCloud Provider")
            self.provider = "siliconcloud"
        
            # 解析 ModelScope 的凭证
            self.api_key = api_key or os.getenv("LLM_API_KEY")
            self.base_url = base_url or os.getenv("LLM_BASE_URL")

            # 验证凭证是否存在
            if not self.api_key:
                raise ValueError("SiliconCloud API key not found. Please set LLM_API_KEY environment variable.")
            
            # 设置默认模型和其他参数
            self.model = model or os.getenv("LLM_MODEL_ID")
            self.temperature = kwargs.get('temperature', 0.7)
            self.max_tokens = kwargs.get('max_tokens')
            self.timeout = kwargs.get('timeout', 60)

            # 使用获取的参数创建OpenAI客户端实例
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

        else:
            # 如果不是 siliconcloud, 则完全使用父类的原始逻辑来处理
            super().__init__(model=model, api_key=api_key, base_url=base_url, provider=provider, **kwargs)