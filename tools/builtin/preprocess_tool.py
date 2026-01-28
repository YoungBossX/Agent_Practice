import os
import json
import ast
from tools.builtin.uatr_modules.preprocess.preprocess import UATRPreprocessor

_PREPROCESSOR_INSTANCE = None

def init_preprocessor():
    global _PREPROCESSOR_INSTANCE
    if _PREPROCESSOR_INSTANCE is None:
        print("🔄 [工具] 初始化 UATR 预处理器...")
        _PREPROCESSOR_INSTANCE = UATRPreprocessor(
            sample_rate=16000,
            frame_duration=3
        )

def run_preprocess_task(audio_full_path: str, metadata_path: str = "") -> str:
    """
    预处理测试工具：支持智能解析 Agent 传入的 JSON/字典字符串参数。
    """
    try:
        # 1. 获取原始输入字符串
        raw_input = str(audio_full_path).strip()
        
        real_audio = raw_input
        real_meta = str(metadata_path).strip()
        
        # 模式 A: JSON 或 Python 字典字符串 (以 { 开头)
        if raw_input.startswith("{") and raw_input.endswith("}"):
            try:
                try:
                    args = json.loads(raw_input)
                except:
                    args = ast.literal_eval(raw_input)
                
                if isinstance(args, dict):
                    real_audio = args.get("audio_full_path") or args.get("audio_path")
                    real_meta = args.get("metadata_path") or args.get("metadata") or ""
            except:
                pass # 解析失败则继续往下走

        # 模式 B: 逗号分隔的字符串 (Agent 常用: "path1, path2")
        # 只有当不是 JSON 且包含逗号时才触发
        elif "," in raw_input and not raw_input.startswith("{"):
            # 尝试只分割第一个逗号
            parts = raw_input.split(",", 1)
            part1 = parts[0].strip()
            part2 = parts[1].strip()
            
            # 辅助函数：去除 key= 前缀和引号
            def clean_kv(val):
                if "=" in val:
                    val = val.split("=", 1)[1]
                return val.strip().strip("'").strip('"')

            real_audio = clean_kv(part1)
            real_meta = clean_kv(part2)

        # 模式 C: 纯字符串路径 (Agent 可能真的分两个参数传了)
        else:
            # 如果 metadata_path 有值，说明 Python 成功接收到了第二个参数
            # 此时只需要清洗引号
            real_audio = raw_input.strip().strip("'").strip('"')
            if metadata_path:
                real_meta = str(metadata_path).strip().strip("'").strip('"')

        # =================================================
        # 2. 路径标准化 (修复 Windows 反斜杠)
        # =================================================
        if real_audio: real_audio = str(real_audio).replace("\\\\", "\\")
        if real_meta: real_meta = str(real_meta).replace("\\\\", "\\")

        # =================================================
        # 3. 校验与执行
        # =================================================
        if not real_audio or not os.path.exists(real_audio):
            return json.dumps({"status": "error", "message": f"文件不存在: {real_audio}"}, ensure_ascii=False)

        # 初始化单例
        global _PREPROCESSOR_INSTANCE
        if _PREPROCESSOR_INSTANCE is None: 
            init_preprocessor()
        
        # 调用提取
        result = _PREPROCESSOR_INSTANCE.extract(
            filename=os.path.basename(real_audio),
            audio_base_dir=os.path.dirname(real_audio),
            text_base_dir=real_meta if (real_meta and os.path.exists(real_meta)) else None
        )

        # 返回结果
        return json.dumps({
            "status": "success",
            "file_info": {
                "filename": result['file_info'].get('filename', os.path.basename(real_audio)),
                "segments_total": result['file_info']['segments_count']
            },
            "features_shape": {
                "mel": str(list(result['mel_spectrogram'].shape)),
                "mfcc": str(list(result['mfcc'].shape))
            },
            "annotation": {
                "found": bool(result['text_raw']),
                "preview": result['text_raw'][:60] + "..." if result['text_raw'] else ""
            }
        }, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)

def register_preprocess_tool(registry):
    """
    注册预处理测试工具
    """
    # 先初始化
    init_preprocessor()
    
    registry.register_function(
        name="preprocessing_tool",
        description=(
            "音频预处理测试工具。用于验证特征提取流程是否正常。\n"
            "输入参数:\n"
            "1. audio_full_path: 音频文件的完整绝对路径。\n"
            "2. metadata_path: 标注CSV文件的路径。"
        ),
        func=run_preprocess_task
    )
    print("✅ 预处理测试工具 (preprocessing_tool) 已挂载。")