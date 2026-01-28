import os
import json
from typing import Any
import platform
import logging
from typing import List, Dict, Optional
from datetime import datetime
from dotenv import load_dotenv
from tools.registry import ToolRegistry
from core.Agent_LLM import AgentsLLM
from agent.AGENT import Agent
from agent.ReAct_AGENT import ReActAgent
from tools.builtin.memory_tool import MemoryTool
from tools.builtin.rag_tool import RAGTool
from tools.builtin.note_tool import NoteTool
from tools.builtin.terminal_tool import TerminalTool
from context.builder import ContextBuilder, ContextConfig, ContextPacket
from core.message import Message

# ============= 日志配置 =============
LOG_LEVEL = os.getenv('LOG_LEVEL', 'WARNING').upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)

# 静默第三方库的详细日志
SILENT_LOGGERS = [
    'httpx',
    'memory.storage.qdrant_store',
    'memory.storage.neo4j_store', 
    'memory.types.semantic',
    'memory.manager',
    'neo4j.notifications',
    'numexpr.utils'
]

for logger_name in SILENT_LOGGERS:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

class CodebaseMaintainer:
    """
    代码库维护助手 - 长程智能体示例

    整合 ContextBuilder + NoteTool + TerminalTool + MemoryTool
    实现跨会话的代码库维护任务管理
    """
    def __init__(self, project_name: str, codebase_path: str, llm: Optional[AgentsLLM] = None):
        self.project_name = project_name
        self.codebase_path = codebase_path
        # 初始化 LLM
        self.llm = llm

        self.memory_tool = MemoryTool(user_id=f"{project_name}_codebase_maintainer_memory")
        self.note_tool = NoteTool(workspace=f"./{project_name}_codebase_maintainer_notes")
        self.terminal_tool = TerminalTool(workspace=codebase_path, timeout=60)
        self.session_id = f"{project_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 初始化上下文构建器
        self.context_builder = ContextBuilder(
            memory_tool=self.memory_tool,
            rag_tool=None,
            config=ContextConfig(
                max_tokens=4000,
                reserve_ratio=0.15,
                min_relevance=0.2,
                enable_compression=True
            )
        )

        # 对话历史
        self.conversation_history: List[Message] = []

        # 统计信息
        self.stats = {
            "session_start": datetime.now(),
            "commands_executed": 0,
            "notes_created": 0,
            "issues_found": 0
        }

        print(f"✅ 代码库维护助手已初始化: {project_name}")
        print(f"📁 工作目录: {codebase_path}")
        print(f"🆔 会话ID: {self.session_id}")

    def run(self, user_input: str, mode: str = "auto") -> str:
        """运行助手

        Args:
            user_input: 用户输入
            mode: 运行模式
                - "auto": 自动决策是否使用工具
                - "explore": 侧重代码探索
                - "analyze": 侧重问题分析
                - "plan": 侧重任务规划

        Returns:
            str: 助手的回答
        """
        print(f"\n{'='*80}")
        print(f"👤 用户: {user_input}")
        print(f"{'='*80}\n")

        # 第一步:根据模式执行预处理
        pre_context = self._preprocess_by_mode(user_input, mode)

        # 第二步:检索相关笔记
        relevant_notes = self._retrieve_relevant_notes(user_input)
        note_packets = self._notes_to_packets(relevant_notes)

        # 第三步:构建优化的上下文
        context = self.context_builder.build(
            user_query=user_input,
            conversation_history=self.conversation_history,
            system_instructions=self._build_system_instructions(mode),
            additional_packets=note_packets + pre_context
        )

        # 第四步:调用 LLM
        print("🤖 正在思考和执行...")
        prompt_input = f"{context}\n\n用户问题: {user_input}"
        messages = [{"role": "user", "content": prompt_input}]
        response = self.llm.invoke(messages)

        # 第五步:后处理
        self._postprocess_response(user_input, response)

        # 第六步:更新对话历史
        self._update_history(user_input, response)

        print(f"\n🤖 助手: {response}\n")
        print(f"{'='*80}\n")

        return response
    
    def _preprocess_by_mode(
        self,
        user_input: str,
        mode: str
    ) -> List[ContextPacket]:
        """根据模式执行预处理,收集相关信息"""
        packets = []

        if mode == "explore" or mode == "auto":
            # 探索模式:自动查看项目结构
            print("🔍 探索代码库结构...")

            if platform.system() == "Windows":
                cmd = "dir /s /b"
            else:
                cmd = "find . -maxdepth 3 -not -path '*/.*'"
            structure = self.terminal_tool.run({"command": cmd})

            packets.append(ContextPacket(
                content=f"[代码库结构]\n{structure}",
                timestamp=datetime.now(),
                token_count=len(structure) // 4,
                relevance_score=0.6,
                metadata={"type": "code_structure", "source": "terminal"}
            ))
        
        if mode == "analyze":
            print("📊 正在深度分析代码质量 (Python Native)...")
            
            import os
            
            # 初始化统计数据
            file_stats = []
            todo_list = []
            total_lines = 0
            
            # 遍历代码库 (使用 Python 原生方法，兼容 Windows/Linux)
            # 假设 self.codebase_path 是项目根目录
            for root, dirs, files in os.walk(self.codebase_path):
                # 排除 .git, __pycache__, venv 等目录
                if '.git' in dirs: dirs.remove('.git')
                if '__pycache__' in dirs: dirs.remove('__pycache__')
                
                for file in files:
                    if file.endswith('.py'):
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, self.codebase_path)
                        
                        try:
                            with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                                lines = f.readlines()
                                line_count = len(lines)
                                total_lines += line_count
                                
                                # 简单复杂度估算: 检查最大缩进层级
                                max_indent = 0
                                for line in lines:
                                    stripped = line.lstrip()
                                    if stripped and not stripped.startswith('#'):
                                        # 假设 4 空格缩进
                                        indent = (len(line) - len(stripped)) // 4
                                        max_indent = max(max_indent, indent)
                                        
                                        # 检查 TODO
                                        if "TODO" in line or "FIXME" in line:
                                            todo_list.append(f"{rel_path}: {stripped.strip()}")

                                file_stats.append({
                                    "file": rel_path,
                                    "lines": line_count,
                                    "complexity_score": max_indent # 用最大缩进层级近似复杂度
                                })
                        except Exception as e:
                            print(f"读取文件失败 {rel_path}: {e}")

            # 整理数据：找出最大的文件
            file_stats.sort(key=lambda x: x['lines'], reverse=True)
            top_large_files = file_stats[:3]
            
            # 整理数据：找出最复杂的文件
            file_stats.sort(key=lambda x: x['complexity_score'], reverse=True)
            top_complex_files = file_stats[:3]

            # 构建分析报告文本给 LLM
            analysis_data = f"""
            [代码静态分析数据]
            1. 总体统计:
            - Python文件数: {len(file_stats)}
            - 总行数: {total_lines}
            - 平均行数: {int(total_lines / len(file_stats)) if file_stats else 0}

            2. 最大文件 (可能包含上帝类):
            {chr(10).join([f"- {f['file']} ({f['lines']} 行)" for f in top_large_files])}

            3. 高复杂度嫌疑 (基于缩进层级):
            {chr(10).join([f"- {f['file']} (最大缩进层级: {f['complexity_score']})" for f in top_complex_files])}

            4. 待办事项 (TODO/FIXME):
            {chr(10).join(todo_list[:10])}
            """
            
            self.stats["commands_executed"] += 1 # 模拟计数

            packets.append(ContextPacket(
                content=analysis_data,
                timestamp=datetime.now(),
                token_count=len(analysis_data) // 4,
                relevance_score=0.9, # 提高相关性
                metadata={"type": "code_analysis", "source": "python_native"}
            ))

        if mode == "plan":
            # 规划模式:加载最近的笔记
            print("📋 加载任务规划...")

            task_notes = self.note_tool.run_raw({
                "action": "list",
                "note_type": "task_state",
                "limit": 3
            })

            if isinstance(task_notes, list) and task_notes:
                # 现在 task_notes 是 list[dict]，可以直接用 note['title']
                content = "\n".join([f"- {note.get('title', '无标题')}" for note in task_notes])
                packets.append(ContextPacket(
                    content=f"[当前任务]\n{content}",
                    timestamp=datetime.now(),
                    token_count=len(content) // 4,
                    relevance_score=0.8,
                    metadata={"type": "task_plan", "source": "notes"}
                ))

        return packets
    
    def _retrieve_relevant_notes(self, query: str, limit: int = 3) -> List[Dict]:
        """检索相关笔记 (已修复：使用 run_raw 获取结构化数据)"""
        try:
            print(f"🔍 [记忆检索] 正在搜索关于 '{query}' 的笔记...")
            
            # 1. 检索 blocker (使用 run_raw)
            # 注意：这里调用的是 run_raw，不是 run
            blockers = self.note_tool.run_raw({
                "action": "list",
                "note_type": "blocker",
                "limit": 2
            })
            # 防御性编程：确保返回的是列表
            if not isinstance(blockers, list): blockers = []

            # 2. 搜索相关笔记 (使用 run_raw)
            search_results = self.note_tool.run_raw({
                "action": "search",
                "query": query,
                "limit": limit
            })
            if not isinstance(search_results, list): search_results = []

            # 3. 合并去重
            all_notes = {}
            
            # 合并 blocker
            for note in blockers:
                nid = note.get('note_id') or note.get('id')
                if nid: all_notes[nid] = note
            
            # 合并搜索结果
            for note in search_results:
                nid = note.get('note_id') or note.get('id')
                if nid: all_notes[nid] = note

            result_list = list(all_notes.values())[:limit]
            print(f"✅ [记忆检索] 找到 {len(result_list)} 条相关笔记")
            
            return result_list

        except Exception as e:
            print(f"⚠️ [WARNING] 笔记检索失败: {e}")
            # 打印堆栈以便调试
            import traceback
            traceback.print_exc()
            return []

    def _notes_to_packets(self, notes: List[Dict]) -> List[ContextPacket]:
        """将笔记转换为上下文包"""
        # 添加空值检查
        if not notes:
            return []
        
        packets = []
        
        for note in notes:
            # 根据笔记类型设置不同的相关性分数
            relevance_map = {
                "blocker": 0.9,
                "action": 0.8,
                "task_state": 0.75,
                "conclusion": 0.7
            }
            
            note_type = note.get('type', 'general')
            relevance = relevance_map.get(note_type, 0.6)
            
            content = f"[笔记:{note.get('title', 'Untitled')}]\n类型: {note_type}\n\n{note.get('content', '')}"
            
            packets.append(ContextPacket(
                content=content,
                timestamp=datetime.fromisoformat(note.get('updated_at', datetime.now().isoformat())),
                token_count=len(content) // 4,
                relevance_score=relevance,
                metadata={
                    "type": "note",
                    "note_type": note_type,
                    "note_id": note.get('note_id') or note.get('id')
                }
            ))
        
        return packets

    def _build_system_instructions(self, mode: str) -> str:
        """构建系统指令"""
        # 1. 检测操作系统
        current_os = platform.system()

        # 2. 根据系统生成特定的 Shell 提示
        if current_os == "Windows":
            os_instruction = """
            IMPORTANT: 当前运行环境是 **Windows (cmd.exe)**。
            1. **路径分隔符必须使用反斜杠 `\\`**。
            2. 严禁使用 Linux 命令 (ls, cat, grep 等)。
            3. 请使用 Windows 对应命令:
            - 列出目录: `dir`
            - 查看文件: `type`
            - 查找文件: `dir /s /b filename`
            - 创建文件夹: `mkdir`
            """
        else:
            os_instruction = """
            当前运行环境是 **Linux/Unix**。
            请使用标准的 Bash 命令 (ls, cat, find, grep 等)。
            """

        # 3. 拼接到基础指令中
        base_instructions = f"""你是 {self.project_name} 项目的代码库维护助手。

        {os_instruction}
        **重要原则 (Anti-Hallucination Protocol)**:
        1. **绝对禁止编造文件结构**。如果你在 Context 中没有看到真实的文件列表，**必须**使用 `terminal` 工具执行 `dir` 命令去查看。
        2. 不要假设文件夹里有什么（例如不要假设有 automation 目录），一切以工具返回的 Observation 为准。
        3. 如果预处理信息为空，你必须亲自行动。

        你的核心能力:
        1. 使用 TerminalTool 探索代码库
        2. 使用 NoteTool 记录发现和任务
        3. 基于历史笔记提供连贯的建议

        当前会话ID: {self.session_id}
        """

        mode_specific = {
            "explore": """
            当前模式: 探索代码库
            你应该:
            - 主动使用 terminal 命令了解代码结构
            - 识别关键模块和文件
            - 记录项目架构到笔记
            """,
            "analyze": """
            当前模式: 分析代码质量

            **重要提示**:
            1. **不要** 尝试运行任何 Python 命令 (如 `python main.py`)。
            2. **不要** 使用 `type` 或 `cat` 查看文件内容。
            3. **直接阅读** 下方 Context 中提供的 **[代码静态分析数据]**。
            - 这些数据已经包含了所有文件的行数、复杂度和 TODO 列表。
            - 你的任务是基于这些现成的数据写报告，而不是自己去搜集数据。

            我已为你提供了[代码静态分析数据]，请基于这些数据生成一份专业的《代码质量分析报告》。

            **必须严格遵守以下输出格式**：

            🤖 助手: 代码质量分析报告:

            📊 代码统计:
            - 总行数: [数字] 行
            - 平均文件长度: 约 [数字] 行
            - 最大文件: [文件名] ([数字] 行)

            ⚠️ 发现的问题:

            1. 复杂度过高 (High/Medium):
            - [指出具体文件]
            - 依据: 最大缩进层级达到 [数字] 层，说明嵌套过深
            - 建议: 拆分为多个小方法

            2. 潜在维护风险 (Medium):
            - [指出大文件]
            - 依据: 单文件行数过多，违反单一职责原则
            - 建议: 提取类或服务

            3. 待办事项堆积:
            - 发现 [数字] 个 TODO
            - 建议: 评估优先级

            4. [其他基于你专业知识的发现]

            (请最后说明你已将核心问题记录为笔记)
            """,
            "plan": """...""",
            "auto": """..."""
        }

        return base_instructions + mode_specific.get(mode, mode_specific["auto"])

    def _postprocess_response(self, user_input: str, response: str):
        """后处理:分析回答,自动记录重要信息"""

        # 如果发现问题,自动创建 blocker 笔记
        if any(keyword in response.lower() for keyword in ["问题", "bug", "错误", "阻塞"]):
            try:
                self.note_tool.run({
                    "action": "create",
                    "title": f"发现问题: {user_input[:30]}...",
                    "content": f"## 用户输入\n{user_input}\n\n## 问题分析\n{response[:500]}...",
                    "note_type": "blocker",
                    "tags": [self.project_name, "auto_detected", self.session_id]
                })
                self.stats["notes_created"] += 1
                self.stats["issues_found"] += 1
                print("📝 已自动创建问题笔记")
            except Exception as e:
                print(f"[WARNING] 创建笔记失败: {e}")

        # 如果是任务规划,自动创建 action 笔记
        elif any(keyword in user_input.lower() for keyword in ["计划", "下一步", "任务", "todo"]):
            try:
                self.note_tool.run({
                    "action": "create",
                    "title": f"任务规划: {user_input[:30]}...",
                    "content": f"## 讨论\n{user_input}\n\n## 行动计划\n{response[:500]}...",
                    "note_type": "action",
                    "tags": [self.project_name, "planning", self.session_id]
                })
                self.stats["notes_created"] += 1
                print("📝 已自动创建行动计划笔记")
            except Exception as e:
                print(f"[WARNING] 创建笔记失败: {e}")

    def _update_history(self, user_input: str, response: str):
        """更新对话历史"""
        self.conversation_history.append(
            Message(content=user_input, role="user", timestamp=datetime.now())
        )
        self.conversation_history.append(
            Message(content=response, role="assistant", timestamp=datetime.now())
        )

        # 限制历史长度(保留最近10轮对话)
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]

    # === 便捷方法 ===

    def explore(self) -> str:
        """探索代码库"""
        return self.run(f"请探索 {self.codebase_path} 的代码结构", mode="explore")

    def analyze(self, focus: str = "") -> str:
        """分析代码质量"""
        query = f"请分析代码质量" + (f",重点关注{focus}" if focus else "")
        return self.run(query, mode="analyze")

    def plan_next_steps(self) -> str:
        """规划下一步任务"""
        return self.run("根据当前进度,规划下一步任务", mode="plan")

    def execute_command(self, command: str) -> str:
        """执行终端命令"""
        result = self.terminal_tool.run({"command": command})
        self.stats["commands_executed"] += 1
        return result

    def create_note(
        self,
        title: str,
        content: str,
        note_type: str = "general",
        tags: List[str] = None
    ) -> str:
        """创建笔记"""
        result = self.note_tool.run({
            "action": "create",
            "title": title,
            "content": content,
            "note_type": note_type,
            "tags": tags or [self.project_name]
        })
        self.stats["notes_created"] += 1
        return result

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        duration = (datetime.now() - self.stats["session_start"]).total_seconds()

        # 获取笔记摘要
        try:
            note_summary = self.note_tool.run({"action": "summary"})
        except:
            note_summary = {}

        return {
            "session_info": {
                "session_id": self.session_id,
                "project": self.project_name,
                "duration_seconds": duration
            },
            "activity": {
                "commands_executed": self.stats["commands_executed"],
                "notes_created": self.stats["notes_created"],
                "issues_found": self.stats["issues_found"]
            },
            "notes": note_summary
        }

    def generate_report(self, save_to_file: bool = True) -> Dict[str, Any]:
        """生成会话报告"""
        report = self.get_stats()

        if save_to_file:
            report_file = f"maintainer_report_{self.session_id}.json"
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)
            report["report_file"] = report_file
            print(f"📄 报告已保存: {report_file}")

        return report
    
maintainer = CodebaseMaintainer(
    project_name="XCC_Task",
    codebase_path="./tools",
    llm=AgentsLLM()
)

response = maintainer.explore()