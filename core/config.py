"""配置管理"""
import os
from typing import Optional, Dict, Any
from pydantic import BaseModel

class Config(BaseModel):
    """HelloAgents配置类"""
    
    # LLM配置
    default_model: str = None
    default_provider: str = None
    temperature: float = None
    max_tokens: Optional[int] = None
    
    # 系统配置
    debug: bool = None
    log_level: str = None
    
    # 其他配置
    max_history_length: int = 100
    
    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量创建配置"""
        return cls(
            debug=os.getenv("DEBUG").lower() == "true",
            log_level=os.getenv("LOG_LEVEL"),
            temperature=float(os.getenv("TEMPERATURE")),
            max_tokens=int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.model_dump()