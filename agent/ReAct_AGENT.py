import re
from typing import Optional, List, Tuple
from core.Agent_LLM import AgentsLLM
from core.agent import Agent
from core.config import Config
from core.message import Message
from tools.registry import ToolRegistry
from tools.base import Tool

MY_REACT_PROMPT = """
你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应，每次只能执行一个步骤:

Thought: 分析当前问题，思考需要什么信息或采取什么行动。
Action: 选择一个行动，格式必须是以下之一:
- `{{tool_name}}[{{tool_input}}]` - 调用指定工具
- `Finish[最终答案]` - 当你有足够信息给出最终答案时

## 重要提醒
1. 每次回应必须包含Thought和Action两部分。
2. 工具调用的格式必须严格遵循:工具名[参数]。
3. 只有当你确信有足够信息回答问题时，才使用Finish。
4. 如果工具返回的信息不够，继续使用其他工具或相同工具的不同参数。
5. **Action: Finish[...]** 是你向用户汇报的唯一途径。
6. **严禁**输出空的Finish[]。
7. 在Finish中，不要只堆砌数据，要用**自然语言**进行总结。

## 当前任务
**Question:** {question}

## 执行历史
{history}

现在开始你的推理和行动:
"""

class ReActAgent(Agent):
    """
    ReAct (Reasoning and Acting) Agent
    
    结合推理和行动的智能体，能够：
    1. 分析问题并制定行动计划
    2. 调用外部工具获取信息
    3. 基于观察结果进行推理
    4. 迭代执行直到得出最终答案
    
    这是一个经典的Agent范式，特别适合需要外部信息的任务。
    """
    
    def __init__(
        self,
        name: str,
        llm: AgentsLLM,
        tool_registry: Optional[ToolRegistry] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_steps: int = 10,
        custom_prompt: Optional[str] = None
    ):
        """
        初始化ReActAgent

        Args:
            name: Agent名称
            llm: LLM实例
            tool_registry: 工具注册表（可选，如果不提供则创建空的工具注册表）
            system_prompt: 系统提示词
            config: 配置对象
            max_steps: 最大执行步数
            custom_prompt: 自定义提示词模板
        """
        super().__init__(name, llm, system_prompt, config)

        # 如果没有提供tool_registry，创建一个空的
        if tool_registry is None:
            self.tool_registry = ToolRegistry()
        else:
            self.tool_registry = tool_registry

        self.max_steps = max_steps
        self.current_history: List[str] = []

        # 设置提示词模板：用户自定义优先，否则使用默认模板
        self.prompt_template = custom_prompt if custom_prompt else MY_REACT_PROMPT

    def add_tool(self, tool):
        """
        添加工具到工具注册表
        支持MCP工具的自动展开

        Args:
            tool: 工具实例(可以是普通Tool或MCPTool)
        """
        # 检查是否是MCP工具
        if hasattr(tool, 'auto_expand') and tool.auto_expand:
            # MCP工具会自动展开为多个工具
            if hasattr(tool, '_available_tools') and tool._available_tools:
                for mcp_tool in tool._available_tools:
                    # 创建包装工具
                    wrapped_tool = Tool(
                        name=f"{tool.name}_{mcp_tool['name']}",
                        description=mcp_tool.get('description', ''),
                        func=lambda input_text, t=tool, tn=mcp_tool['name']: t.run({
                            "action": "call_tool",
                            "tool_name": tn,
                            "arguments": {"input": input_text}
                        })
                    )
                    self.tool_registry.register_tool(wrapped_tool)
                print(f"✅ MCP工具 '{tool.name}' 已展开为 {len(tool._available_tools)} 个独立工具")
            else:
                self.tool_registry.register_tool(tool)
        else:
            self.tool_registry.register_tool(tool)

    def run(self, input_text: str, **kwargs) -> str:
        """
        运行ReAct Agent
        
        Args:
            input_text: 用户问题
            **kwargs: 其他参数
            
        Returns:
            最终答案
        """
        self.current_history = []
        current_step = 0
        
        print(f"\n🤖 {self.name} 开始处理问题: {input_text}")
        
        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")
            
            # 构建提示词
            tools_desc = self.tool_registry.get_tools_description()
            history_str = "\n".join(self.current_history)
            prompt = self.prompt_template.format(
                tools=tools_desc,
                question=input_text,
                history=history_str
            )
            
            # 调用LLM
            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm.invoke(messages, **kwargs)
            
            if not response_text:
                print("❌ 错误：LLM未能返回有效响应。")
                break
            
            # 解析输出
            thought, action = self._parse_output(response_text)
            
            if thought:
                print(f"🤔 思考: {thought}")
            
            if not action:
                if "Finish" not in response_text and current_step > 1:
                    print("⚠️ 警告：未检测到标准 Action，尝试将最后一行视为回答")
                    pass 
                else:
                    print("⚠️ 警告：未能解析出有效的Action，流程终止。")
                    break
                continue
            
            # 检查是否完成
            if action.startswith("Finish"):
                final_answer = self._parse_action_input(action)

                if not final_answer or not final_answer.strip():
                    print("⚠️ 检测到 Finish 内容为空，将使用最后的思考作为答案。")

                    raw_thought = thought if thought else "任务完成。"

                    clean_answer = raw_thought.strip().rstrip("])}").strip()

                    if clean_answer.startswith(":") or clean_answer.startswith("-"):
                        clean_answer = clean_answer[1:].strip()
                    
                    final_answer = clean_answer

                print(f"🎉 最终答案: {final_answer}")
                
                # 保存到历史记录
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))
                
                return final_answer
            
            # 执行工具调用
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or tool_input is None:
                self.current_history.append("Observation: 无效的Action格式，请检查。")
                continue
            
            print(f"🎬 行动: {tool_name}[{tool_input}]")
            
            # 调用工具
            observation = self.tool_registry.execute_tool(tool_name, tool_input)
            print(f"👀 观察: {observation}")
            
            # 更新历史
            self.current_history.append(f"Action: {action}")
            self.current_history.append(f"Observation: {observation}")
        
        print("⏰ 已达到最大步数，流程终止。")
        final_answer = "抱歉，我无法在限定步数内完成这个任务。"
        
        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))
        
        return final_answer
    
    def _parse_output(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """解析LLM输出，提取思考和行动"""
        # 提取 Thought
        thought_match = re.search(r"Thought:\s*(.*?)(?=Action:|Finish\[|$)", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        
        # 提取 Action
        action = None
        # 优先匹配标准的 Action: 
        action_match = re.search(r"Action:\s*(.*)", text, re.DOTALL)

        if action_match:
            raw_action = action_match.group(1).strip()
            if "]" in raw_action:
                last_bracket_index = raw_action.rfind("]")
                action = raw_action[:last_bracket_index+1]
            else:
                action = raw_action
        else:
            # 检查是不是直接输出了 Finish[...]
            finish_match = re.search(r"(Finish\[.*?\])", text, re.DOTALL)
            if finish_match:
                action = finish_match.group(1).strip()
                if not thought and text.strip() != action:
                    thought = text.replace(action, "").strip()

        return thought, action
    
    def _parse_action(self, action_text: str) -> Tuple[Optional[str], Optional[str]]:
        """解析行动文本，提取工具名称和输入"""
        match = re.match(r"^(\w+)\[(.*)\]$", action_text.strip(), re.DOTALL)
        if match:
            return match.group(1)
        if "[" in action_text and action_text.endswith("]"):
            start = action_text.index("[")
            return action_text[start+1:-1]
        return ""
    
    def _parse_action_input(self, action_text: str) -> str:
        """解析行动输入"""
        match = re.match(r"\w+\[(.*)\]", action_text)
        return match.group(1) if match else ""