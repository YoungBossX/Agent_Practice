"""
NoteTool - 结构化笔记工具 (Refactored for programmatic access)
"""
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from pathlib import Path
import json
import os
import re

from ..base import Tool, ToolParameter

class NoteTool(Tool):
    """笔记工具"""
    
    def __init__(
        self,
        workspace: str = "./notes",
        auto_backup: bool = True,
        max_notes: int = 1000
    ):
        super().__init__(
            name="note",
            description="笔记工具 - 创建、读取、更新、删除结构化笔记，支持任务状态、结论、阻塞项等类型"
        )
        
        self.workspace = Path(workspace)
        self.auto_backup = auto_backup
        self.max_notes = max_notes
        
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.index_file = self.workspace / "notes_index.json"
        self._load_index()
    
    # ... [保持 _load_index, _save_index, _generate_note_id, _get_note_path 不变] ...
    def _load_index(self):
        """加载笔记索引"""
        if self.index_file.exists():
            with open(self.index_file, 'r', encoding='utf-8') as f:
                self.notes_index = json.load(f)
        else:
            self.notes_index = {
                "notes": [],
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "total_notes": 0
                }
            }
            self._save_index()
    
    def _save_index(self):
        """保存笔记索引"""
        with open(self.index_file, 'w', encoding='utf-8') as f:
            json.dump(self.notes_index, f, ensure_ascii=False, indent=2)
    
    def _generate_note_id(self) -> str:
        """生成笔记ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        count = len(self.notes_index["notes"])
        return f"note_{timestamp}_{count}"
    
    def _get_note_path(self, note_id: str) -> Path:
        """获取笔记文件路径"""
        return self.workspace / f"{note_id}.md"

    # ... [保持 _note_to_markdown, _markdown_to_note 不变] ...
    def _note_to_markdown(self, note: Dict[str, Any]) -> str:
        frontmatter = "---\n"
        frontmatter += f"id: {note['id']}\n"
        frontmatter += f"title: {note['title']}\n"
        frontmatter += f"type: {note['type']}\n"
        if note.get('tags'):
            tags_str = json.dumps(note['tags'], ensure_ascii=False)
            frontmatter += f"tags: {tags_str}\n"
        frontmatter += f"created_at: {note['created_at']}\n"
        frontmatter += f"updated_at: {note['updated_at']}\n"
        frontmatter += "---\n\n"
        content = f"# {note['title']}\n\n"
        content += note['content']
        return frontmatter + content
    
    def _markdown_to_note(self, markdown_text: str) -> Dict[str, Any]:
        frontmatter_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', markdown_text, re.DOTALL)
        if not frontmatter_match:
            raise ValueError("无效的笔记格式：缺少YAML前置元数据")
        frontmatter_text = frontmatter_match.group(1)
        content_start = frontmatter_match.end()
        note = {}
        for line in frontmatter_text.split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                if key == 'tags':
                    try:
                        note[key] = json.loads(value)
                    except:
                        note[key] = []
                else:
                    note[key] = value
        markdown_content = markdown_text[content_start:].strip()
        lines = markdown_content.split('\n')
        if lines and lines[0].startswith('# '):
            markdown_content = '\n'.join(lines[1:]).strip()
        note['content'] = markdown_content
        note['metadata'] = {'word_count': len(markdown_content), 'status': 'active'}
        return note

    def run_raw(self, parameters: Dict[str, Any]) -> Any:
        """
        [程序接口] 执行操作并返回原始数据对象 (Dict 或 List)，不进行字符串格式化。
        供 CodebaseMaintainer 等上层代码调用。
        """
        if not self.validate_parameters(parameters):
            raise ValueError("参数验证失败")
        
        action = parameters.get("action")
        
        if action == "create":
            return self._create_note_raw(parameters)
        elif action == "read":
            return self._read_note_raw(parameters)
        elif action == "update":
            return self._update_note_raw(parameters)
        elif action == "delete":
            return self._delete_note_raw(parameters)
        elif action == "list":
            return self._list_notes_raw(parameters)
        elif action == "search":
            return self._search_notes_raw(parameters)
        elif action == "summary":
            return self._get_summary_raw()
        else:
            raise ValueError(f"不支持的操作: {action}")

    def run(self, parameters: Dict[str, Any]) -> str:
        """
        [LLM接口] 执行操作并返回人类可读的字符串。
        """
        try:
            # 1. 获取原始数据
            result_data = self.run_raw(parameters)
            action = parameters.get("action")

            # 2. 根据 Action 格式化输出字符串
            if action == "list":
                return self._format_list_output(result_data)
            elif action == "search":
                return self._format_search_output(result_data, query=parameters.get("query"))
            elif action == "read":
                return self._format_note(result_data, compact=False)
            elif action == "summary":
                return self._format_summary_output(result_data)
            elif action == "create":
                return f"✅ 笔记创建成功\nID: {result_data['id']}\n标题: {result_data['title']}\n类型: {result_data['type']}"
            elif action == "update":
                return f"✅ 笔记更新成功: {result_data['id']}"
            elif action == "delete":
                return f"✅ 笔记已删除: {result_data['id']}"
            else:
                return str(result_data)

        except Exception as e:
            return f"❌ 执行出错: {str(e)}"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="action", type="string", description="操作类型: create, read, update, delete, list, search, summary", required=True),
            ToolParameter(name="title", type="string", description="笔记标题", required=False),
            ToolParameter(name="content", type="string", description="笔记内容", required=False),
            ToolParameter(name="note_type", type="string", description="笔记类型", required=False, default="general"),
            ToolParameter(name="tags", type="array", description="标签列表", required=False),
            ToolParameter(name="note_id", type="string", description="笔记ID", required=False),
            ToolParameter(name="query", type="string", description="搜索关键词", required=False),
            ToolParameter(name="limit", type="integer", description="数量限制", required=False, default=10),
        ]

    def _create_note_raw(self, params: Dict[str, Any]) -> Dict[str, Any]:
        title = params.get("title")
        content = params.get("content")
        note_type = params.get("note_type", "general")
        tags = params.get("tags", [])
        
        if not title or not content:
            raise ValueError("创建笔记需要提供 title 和 content")
        
        if len(self.notes_index["notes"]) >= self.max_notes:
            raise ValueError(f"笔记数量已达上限 ({self.max_notes})")
        
        note_id = self._generate_note_id()
        
        note = {
            "id": note_id,
            "title": title,
            "content": content,
            "type": note_type,
            "tags": tags if isinstance(tags, list) else [],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "metadata": {"word_count": len(content), "status": "active"}
        }
        
        note_path = self._get_note_path(note_id)
        with open(note_path, 'w', encoding='utf-8') as f:
            f.write(self._note_to_markdown(note))
        
        self.notes_index["notes"].append({
            "id": note_id,
            "title": title,
            "type": note_type,
            "tags": tags if isinstance(tags, list) else [],
            "created_at": note["created_at"]
        })
        self.notes_index["metadata"]["total_notes"] = len(self.notes_index["notes"])
        self._save_index()
        
        return note

    def _read_note_raw(self, params: Dict[str, Any]) -> Dict[str, Any]:
        note_id = params.get("note_id")
        if not note_id: raise ValueError("需要提供 note_id")
        
        note_path = self._get_note_path(note_id)
        if not note_path.exists(): raise ValueError(f"笔记不存在: {note_id}")
        
        with open(note_path, 'r', encoding='utf-8') as f:
            return self._markdown_to_note(f.read())

    def _update_note_raw(self, params: Dict[str, Any]) -> Dict[str, Any]:
        note_id = params.get("note_id")
        if not note_id: raise ValueError("需要提供 note_id")
        
        note_path = self._get_note_path(note_id)
        if not note_path.exists(): raise ValueError(f"笔记不存在: {note_id}")
        
        with open(note_path, 'r', encoding='utf-8') as f:
            note = self._markdown_to_note(f.read())
        
        if "title" in params: note["title"] = params["title"]
        if "content" in params:
            note["content"] = params["content"]
            note["metadata"]["word_count"] = len(params["content"])
        if "note_type" in params: note["type"] = params["note_type"]
        if "tags" in params: note["tags"] = params["tags"] if isinstance(params["tags"], list) else []
        
        note["updated_at"] = datetime.now().isoformat()
        
        with open(note_path, 'w', encoding='utf-8') as f:
            f.write(self._note_to_markdown(note))
        
        for idx_note in self.notes_index["notes"]:
            if idx_note["id"] == note_id:
                idx_note["title"] = note["title"]
                idx_note["type"] = note["type"]
                idx_note["tags"] = note["tags"]
                break
        self._save_index()
        
        return note

    def _delete_note_raw(self, params: Dict[str, Any]) -> Dict[str, Any]:
        note_id = params.get("note_id")
        if not note_id: raise ValueError("需要提供 note_id")
        
        note_path = self._get_note_path(note_id)
        if not note_path.exists(): raise ValueError(f"笔记不存在: {note_id}")
        
        note_path.unlink()
        
        self.notes_index["notes"] = [n for n in self.notes_index["notes"] if n["id"] != note_id]
        self.notes_index["metadata"]["total_notes"] = len(self.notes_index["notes"])
        self._save_index()
        
        return {"id": note_id, "status": "deleted"}

    def _list_notes_raw(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        note_type = params.get("note_type")
        limit = params.get("limit", 10)
        
        filtered_notes = self.notes_index["notes"]
        if note_type:
            filtered_notes = [n for n in filtered_notes if n["type"] == note_type]
        
        return filtered_notes[:limit]

    def _search_notes_raw(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        query = params.get("query", "").lower()
        limit = params.get("limit", 10)
        
        if not query: raise ValueError("搜索需要提供 query")
        
        matched_notes = []
        for idx_note in self.notes_index["notes"]:
            note_path = self._get_note_path(idx_note["id"])
            if note_path.exists():
                try:
                    with open(note_path, 'r', encoding='utf-8') as f:
                        note = self._markdown_to_note(f.read())
                    
                    if (query in note["title"].lower() or
                        query in note["content"].lower() or
                        any(query in tag.lower() for tag in note.get("tags", []))):
                        matched_notes.append(note)
                except Exception as e:
                    print(f"⚠️ 解析笔记失败 {idx_note['id']}: {e}")
                    continue
        
        return matched_notes[:limit]

    def _get_summary_raw(self) -> Dict[str, Any]:
        total = len(self.notes_index["notes"])
        type_counts = {}
        for note in self.notes_index["notes"]:
            t = note["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        return {"total": total, "type_counts": type_counts}

    # =========================================================================
    # 格式化辅助方法 (用于 run 方法的字符串输出)
    # =========================================================================

    def _format_list_output(self, notes: List[Dict]) -> str:
        if not notes: return "📝 暂无笔记"
        result = f"📝 笔记列表（共 {len(notes)} 条）\n\n"
        for note in notes:
            result += f"• [{note['type']}] {note['title']}\n"
            result += f"  ID: {note['id']}\n"
            if note.get('tags'): result += f"  标签: {', '.join(note['tags'])}\n"
            result += f"  创建时间: {note['created_at']}\n\n"
        return result

    def _format_search_output(self, notes: List[Dict], query: str) -> str:
        if not notes: return f"📝 未找到匹配 '{query}' 的笔记"
        result = f"🔍 搜索结果（共 {len(notes)} 条）\n\n"
        for note in notes:
            result += self._format_note(note, compact=True) + "\n"
        return result

    def _format_summary_output(self, summary: Dict) -> str:
        result = f"📊 笔记摘要\n\n总笔记数: {summary['total']}\n\n按类型统计:\n"
        for t, count in sorted(summary['type_counts'].items()):
            result += f"  • {t}: {count}\n"
        return result

    def _format_note(self, note: Dict[str, Any], compact: bool = False) -> str:
        if compact:
            content_prev = note['content'][:100] + ('...' if len(note['content']) > 100 else '')
            return f"[{note['type']}] {note['title']}\nID: {note['id']}\n内容: {content_prev}"
        else:
            tags_str = ', '.join(note.get('tags', []))
            return (f"📝 笔记详情\n\nID: {note['id']}\n标题: {note['title']}\n类型: {note['type']}\n"
                    f"标签: {tags_str}\n创建时间: {note['created_at']}\n\n内容:\n{note['content']}\n")