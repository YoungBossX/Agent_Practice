"""
TerminalTool - 命令行工具 (Windows/Linux 兼容增强版)
"""
from typing import Dict, Any, List, Optional
import subprocess
import os
import platform
from pathlib import Path
import shlex

from ..base import Tool, ToolParameter

class TerminalTool(Tool):
    """命令行工具"""
    
    # 允许的命令白名单 (兼容 Windows & Linux)
    ALLOWED_COMMANDS = {
        # === Linux / Unix ===
        'ls', 'cat', 'head', 'tail', 'less', 'more',
        'find', 'grep', 'egrep', 'fgrep',
        'wc', 'sort', 'uniq', 'cut', 'awk', 'sed',
        'pwd', 'cd', 'file', 'stat', 'du', 'df',
        'echo', 'which', 'whereis',
        'python', 'pip', 'node', 'npm', 'bash', 'sh',
        'mkdir', 'rm', 'cp', 'mv', 'touch', 'tree',
        
        # === Windows Specific ===
        'dir', 'type', 'copy', 'move', 'del', 'erase', 
        'rd', 'rmdir', 'md', 'ren', 'rename', 'where', 'attrib',
        'xcopy', 'robocopy'
    }
    
    def __init__(
        self,
        workspace: str = ".",
        timeout: int = 60,  # 增加默认超时时间
        max_output_size: int = 10 * 1024 * 1024,
        allow_cd: bool = True
    ):
        super().__init__(
            name="terminal",
            description="命令行工具 - 支持 dir, type, ls, cat, grep 等常用命令。自动适配 Windows/Linux 环境。"
        )
        
        # 转换工作目录为绝对路径
        self.workspace = Path(workspace).resolve()
        self.timeout = timeout
        self.max_output_size = max_output_size
        self.allow_cd = allow_cd
        
        # 当前工作目录
        self.current_dir = self.workspace
        
        # 确保工作目录存在
        if not self.workspace.exists():
            try:
                self.workspace.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                print(f"⚠️ [TerminalTool] 无法创建工作目录: {e}")
    
    def run(self, parameters: Dict[str, Any]) -> str:
        """执行工具"""
        if not self.validate_parameters(parameters):
            return "❌ 参数验证失败"
        
        command = parameters.get("command", "").strip()
        
        if not command:
            return "❌ 命令不能为空"
        
        # ---------------------------------------------------------
        # 1. 智能命令解析 (适配 Windows/Linux)
        # ---------------------------------------------------------
        try:
            # 在 Windows 上，shlex 处理反斜杠路径可能会出错，改用简单分割
            if platform.system() == "Windows":
                # 简单按空格分割，取出第一个词作为命令
                # 这里只做粗略检查，真正执行交给 shell
                parts = command.split()
            else:
                parts = shlex.split(command)
        except ValueError as e:
            return f"❌ 命令解析失败: {e}"
        
        if not parts:
            return "❌ 命令不能为空"
        
        # 提取基础命令 (转小写比较)
        base_command = parts[0].lower()
        
        # ---------------------------------------------------------
        # 2. 白名单检查
        # ---------------------------------------------------------
        if base_command not in self.ALLOWED_COMMANDS:
            # 模糊匹配提示（方便用户纠错）
            suggestions = [cmd for cmd in self.ALLOWED_COMMANDS if base_command in cmd]
            msg = f"❌ 不允许的命令: {base_command}"
            if suggestions:
                msg += f"\n你是想用这些吗? {', '.join(suggestions[:3])}"
            else:
                msg += f"\n允许的命令: {', '.join(sorted(list(self.ALLOWED_COMMANDS)))}"
            return msg
        
        # ---------------------------------------------------------
        # 3. 执行逻辑
        # ---------------------------------------------------------
        
        # 特殊处理 cd
        if base_command == 'cd':
            return self._handle_cd(parts)
        
        # 执行普通命令
        return self._execute_command(command)
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="command",
                type="string",
                description="要执行的终端命令 (例如: 'dir', 'type main.py', 'ls -la')",
                required=True
            ),
        ]
    
    def _handle_cd(self, parts: List[str]) -> str:
        """处理 cd 命令 (增强版)"""
        if not self.allow_cd:
            return "❌ cd 命令已禁用"
        
        # 处理 `cd` (无参) 或 `cd .`
        if len(parts) < 2:
            return f"当前目录: {self.current_dir}"
        
        # 获取目标路径参数 (如果在 Windows 下，可能包含空格，需要重新拼接)
        if platform.system() == "Windows":
            target_str = " ".join(parts[1:])
            # 去除可能存在的引号
            target_str = target_str.strip('"').strip("'")
        else:
            target_str = parts[1]

        target_path = Path(target_str)
        
        try:
            # 解析目标绝对路径
            if target_path.is_absolute():
                new_dir = target_path.resolve()
            else:
                new_dir = (self.current_dir / target_path).resolve()
            
            # 安全检查：是否逃逸出 Workspace
            # 注意：在 analyze 模式下，有时需要访问 workspace 外的库，这里可以选择放宽或保持严格
            # 这里保持严格模式：
            if not str(new_dir).startswith(str(self.workspace)):
                 return f"❌ 访问被拒绝: 只能在工作目录 {self.workspace} 内活动"

            if not new_dir.exists():
                return f"❌ 目录不存在: {target_str}"
            if not new_dir.is_dir():
                return f"❌ 不是目录: {target_str}"
            
            self.current_dir = new_dir
            return f"✅ 已切换到: {self.current_dir}"
            
        except Exception as e:
            return f"❌ cd 失败: {e}"
    
    def _execute_command(self, command: str) -> str:
        """执行命令 (增强版)"""
        try:
            # Windows 下必须 shell=True 才能执行 dir, type 等内置命令
            is_windows = platform.system() == "Windows"
            
            # 在当前工作目录执行
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.current_dir),
                capture_output=True,
                text=True,  # 自动解码
                timeout=self.timeout,
                encoding='utf-8' if not is_windows else 'gbk', # Windows CMD 默认 GBK
                errors='replace' # 防止解码错误导致崩溃
            )
            
            output = result.stdout
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"
            
            # 截断过长输出
            if len(output) > self.max_output_size:
                output = output[:self.max_output_size] + f"\n... [输出过长，已截断。剩余 {len(output)-self.max_output_size} 字节]"
            
            # 状态码提示
            status = "✅" if result.returncode == 0 else "⚠️"
            if result.returncode != 0:
                output = f"{status} 返回码: {result.returncode}\n{output}"
            
            return output.strip() if output.strip() else f"{status} 命令执行完成 (无输出)"
            
        except subprocess.TimeoutExpired:
            return f"❌ 执行超时 ({self.timeout}s)"
        except Exception as e:
            return f"❌ 系统错误: {str(e)}"