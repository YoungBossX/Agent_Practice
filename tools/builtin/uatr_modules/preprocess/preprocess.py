import os
import numpy as np
import librosa
import torch
import soundfile as sf
import noisereduce as nr
import scipy.signal as signal
from typing import Dict, Any, Optional, Tuple
import shutil
import time
import pandas as pd
import traceback

_METADATA_CACHE = None

class UATRPreprocessor:
    """
    水声目标识别预处理器
    
    流程:
    1. 加载音频 (Resample to 16k)
    2. 频谱门限降噪 (Spectral Gating)
    3. 归一化 & 去均值
    4. 预加重 (Pre-emphasis)
    5. 分帧 (Framing) & 加窗 (Hanning)
    6. 特征提取 (Mel + MFCC)
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration: int = 3,       # 切片时长 (秒)
        overlap_rate: float = 0.0,     # 重叠率
        n_mels: int = 128,
        n_mfcc: int = 40,
        n_fft: int = 2048,
        hop_length: int = 512,
        noise_duration: float = 0.5,   # 用于估计噪声分布的时长
        pre_emphasis_alpha: float = 0.97
    ):
        # 保存配置参数
        self.sr = sample_rate
        self.frame_len = int(frame_duration * sample_rate)
        self.hop_len_frame = int(self.frame_len * (1.0 - overlap_rate))
        
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        self.noise_duration = noise_duration
        self.alpha = pre_emphasis_alpha

    def _denoise(self, waveform: np.ndarray) -> np.ndarray:
        """步骤2: 降噪"""
        noise_samples = min(int(self.noise_duration * self.sr), len(waveform))
        if noise_samples == 0:
            return waveform
            
        y_noise = waveform[:noise_samples]
        return nr.reduce_noise(
            y=waveform,
            sr=self.sr,
            stationary=True,
            y_noise=y_noise,
            n_fft=4096,
            hop_length=512,
            prop_decrease=0.8,
            time_mask_smooth_ms=80,
            freq_mask_smooth_hz=400
        )

    def _normalize_and_center(self, audio: np.ndarray) -> np.ndarray:
        """步骤3: 归一化"""
        max_amp = np.max(np.abs(audio))
        normalized = audio / max_amp if max_amp > 1e-6 else audio
        return normalized - normalized.mean()

    def _pre_emphasis(self, audio: np.ndarray) -> np.ndarray:
        """步骤4: 预加重"""
        filter_kernel = np.array([1.0, -self.alpha])
        return signal.lfilter(filter_kernel, 1, audio)

    def _apply_window(self, frame: np.ndarray) -> np.ndarray:
        """加汉宁窗"""
        window = np.hanning(len(frame))
        return frame * window

    def _framing(self, waveform: np.ndarray) -> np.ndarray:
        """步骤5: 分帧"""
        total_samples = len(waveform)
        
        # 补零逻辑
        if total_samples < self.frame_len:
            pad_len = self.frame_len - total_samples
            waveform_padded = np.pad(waveform, (0, pad_len), mode="constant")
        else:
            remainder = (total_samples - self.frame_len) % self.hop_len_frame
            pad_len = 0 if remainder == 0 else self.hop_len_frame - remainder
            waveform_padded = np.pad(waveform, (0, pad_len), mode="constant")

        # 分帧 (return: Frame_Len, N_Frames)
        frames = librosa.util.frame(
            waveform_padded, 
            frame_length=self.frame_len, 
            hop_length=self.hop_len_frame
        )
        return frames.T # 转置为 (N_Frames, Frame_Len)

    def _extract_spectrograms(self, frames_windowed: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """步骤6: 批量特征提取"""
        mel_list = []
        mfcc_list = []

        for frame in frames_windowed:
            # Mel
            mel = librosa.feature.melspectrogram(
                y=frame, sr=self.sr, 
                n_mels=self.n_mels, n_fft=self.n_fft, hop_length=self.hop_length
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            
            # MFCC
            mfcc = librosa.feature.mfcc(
                y=frame, sr=self.sr, n_mfcc=self.n_mfcc
            )
            
            mel_list.append(mel_db)
            mfcc_list.append(mfcc)

        # 转换为 Tensor: [Batch, Channel=1, Freq, Time]
        mel_tensor = torch.tensor(np.array(mel_list), dtype=torch.float32).unsqueeze(1)
        mfcc_tensor = torch.tensor(np.array(mfcc_list), dtype=torch.float32).unsqueeze(1)
        
        return mel_tensor, mfcc_tensor

    def process_audio(self, file_path: str) -> Dict[str, Any]:
        """处理单音频文件的核心管线"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # 1. Load
        try:
            waveform, _ = librosa.load(file_path, sr=self.sr)
        except Exception as e:
            raise RuntimeError(f"Audio load failed: {e}")

        # 2-4. Pre-processing
        waveform = self._denoise(waveform)
        waveform = self._normalize_and_center(waveform)
        waveform = self._pre_emphasis(waveform)

        # 5. Framing & Windowing
        frames = self._framing(waveform)
        frames_windowed = np.apply_along_axis(self._apply_window, 1, frames)

        # 6. Feature Extraction
        mel_t, mfcc_t = self._extract_spectrograms(frames_windowed)

        return {
            "mel": mel_t,       # [Batch, 1, 128, T]
            "mfcc": mfcc_t,     # [Batch, 1, 40, T]
            "num_segments": len(frames)
        }

    def _get_text_from_metadata(self, filename: str, metadata_path: str) -> str:
        """
        通用元数据查找器 (自动适配 DeepShip 和 ShipsEar 格式)
        """
        global _METADATA_CACHE
        
        # 1. 准备查询键 (全名和无后缀名)
        key_full = filename.strip()
        key_stem = os.path.splitext(filename)[0]

        # 2. 加载表格 (带缓存机制)
        should_reload = False
        if _METADATA_CACHE is None:
            should_reload = True
        elif _METADATA_CACHE.get("source_path") != metadata_path:
            print(f"🔄 [系统] 检测到元数据文件变更 ({_METADATA_CACHE.get('source_path')} -> {metadata_path})，正在重新加载...")
            should_reload = True

        if should_reload:
            try:
                # 兼容 metadata_path 为空的情况
                if not metadata_path or not os.path.exists(metadata_path):
                    print(f"⚠️ 警告: 元数据路径无效: {metadata_path}")
                    return ""

                print(f"📄 [系统] 正在加载元数据表格: {metadata_path} ...")
                if metadata_path.endswith('.csv'):
                    df = pd.read_csv(metadata_path)
                else:
                    df = pd.read_excel(metadata_path)
                
                temp_dict = {}

                # --- 分支 A: DeepShip ---
                if 'prompt_en' in df.columns and 'segment_id' in df.columns:
                    print("✅ 检测到 DeepShip 格式元数据")
                    df['segment_id'] = df['segment_id'].astype(str)
                    for _, row in df.iterrows():
                        sid = str(row['segment_id']).strip()
                        prompt = str(row['prompt_en']).strip()
                        temp_dict[sid] = prompt
                        parts = sid.split('_')
                        if len(parts) >= 2:
                            short_id = f"{parts[0]}_{parts[1]}"
                            if short_id not in temp_dict:
                                temp_dict[short_id] = prompt
                    
                    # 存入 source_path 标记
                    _METADATA_CACHE = {
                        "source_path": metadata_path, 
                        "type": "deepship", 
                        "data": temp_dict
                    }

                # --- 分支 B: ShipsEar ---
                elif 'Filename' in df.columns and 'prompt_en' in df.columns:
                    print("✅ 检测到 ShipsEar 格式元数据")
                    for _, row in df.iterrows():
                        fname_csv = str(row['Filename']).strip()
                        prompt = str(row['prompt_en']).strip()
                        temp_dict[fname_csv] = prompt
                        if not fname_csv.lower().endswith('.wav'):
                            temp_dict[f"{fname_csv}.wav"] = prompt
                        else:
                             temp_dict[os.path.splitext(fname_csv)[0]] = prompt

                    # 🌟 存入 source_path 标记
                    _METADATA_CACHE = {
                        "source_path": metadata_path,
                        "type": "shipsear", 
                        "data": temp_dict
                    }
                
                else:
                    print("⚠️ 未识别的元数据格式。")
                    _METADATA_CACHE = {"source_path": metadata_path, "data": {}}

            except Exception as e:
                print(f"⚠️ 元数据加载失败: {e}")
                return ""

        # 3. 执行查找
        cache_data = _METADATA_CACHE.get("data", {})
        
        if key_full in cache_data:
            return cache_data[key_full]
        
        if key_stem in cache_data:
            return cache_data[key_stem]
            
        return ""

    def extract(
        self, 
        filename: str, 
        audio_base_dir: str, 
        text_base_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Agent 调用的统一入口
        Args:
            text_base_dir: 这里传入 Excel/CSV 文件的完整路径
        """
        # A. 处理音频
        audio_path = os.path.join(audio_base_dir, filename)
        features = self.process_audio(audio_path)
        
        # B. 处理文本
        text_content = ""
        if text_base_dir:
            # 判断 text_base_dir 是文件夹还是具体的文件
            if os.path.isfile(text_base_dir):
                # 如果是文件，说明是 Excel/CSV 表格，走查找逻辑
                text_content = self._get_text_from_metadata(filename, text_base_dir)
        
        if not text_content:
            text_content = "Unknown underwater signal"

        return {
            "mel_spectrogram": features["mel"],
            "mfcc": features["mfcc"],
            "text_raw": text_content,
            "file_info": {
                "audio_path": audio_path,
                "segments_count": features["num_segments"]
            }
        }

if __name__ == "__main__":
    # 1. 设置音频文件的完整路径
    TEST_AUDIO_PATH = r"X:\数据集\DeepShip\data_preprocessing\data_audio_rename\Cargo\0_1.wav"
    # 2. 设置标注文件所在的文件夹路径 
    TEST_TEXT_DIR = r"X:\数据集\DeepShip\data_preprocessing\annotation\DeepShip_segments_3s_0%_16kHz.csv" 

    if not os.path.exists(TEST_AUDIO_PATH):
        print(f"❌ 错误：找不到音频文件: {TEST_AUDIO_PATH}")
        exit()
    
    print(f"🚀 开始测试预处理...")
    print(f"📂 音频: {TEST_AUDIO_PATH}")
    print(f"📂 标注文件: {TEST_TEXT_DIR}")

    audio_dir = os.path.dirname(TEST_AUDIO_PATH)
    filename = os.path.basename(TEST_AUDIO_PATH)

    processor = UATRPreprocessor()

    try:
        print("\n⚙️ 正在提取特征 (降噪->分帧->Mel/MFCC)...")
        result = processor.extract(
            filename=filename,
            audio_base_dir=audio_dir,
            text_base_dir=TEST_TEXT_DIR
        )

        print("\n✅ 处理成功！结果如下：")
        print("-" * 40)
        print(f"🔹 [Mel Tensor]  Shape: {result['mel_spectrogram'].shape} (Batch, 1, 128, Time)")
        print(f"🔹 [MFCC Tensor] Shape: {result['mfcc'].shape} (Batch, 1, 40, Time)")
        print(f"🔹 [切片数量]    Count: {result['file_info']['segments_count']}")

        text_preview = result['text_raw'][:50] + "..." if len(result['text_raw']) > 50 else result['text_raw']
        if text_preview:
            print(f"🔹 [标注文本]    Content: \"{text_preview}\"")
        else:
            print(f"🔸 [标注文本]    未找到对应的 .txt/.json 文件")
        print("-" * 40)

    except Exception as e:
        print(f"\n❌ 处理过程中发生错误: {e}")
        traceback.print_exc()