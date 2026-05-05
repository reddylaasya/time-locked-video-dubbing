"""
Elder-Friendly Time-Locked Dubbing Pipeline — Option A  v6
===========================================================
Hindi -> English  |  Mac + Python 3.11  |  Run directly in PyCharm

KEY CHANGE IN v6:
  - REPLACED Silero VAD with Whisper's own word-level timestamps for
    segmentation. Whisper handles noisy/musical/multi-speaker audio
    far better than VAD, which was missing 30%+ of speech.
  - Whisper transcribes the full audio in one pass, returns word-level
    timestamps, and we group words into ~3-8 second segments based on
    natural pause boundaries.
  - This produces denser, more accurate coverage.
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import torch
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =============================================================================
#  CONFIG  — edit these before running
# =============================================================================
INPUT_VIDEO   = "/Users/laasyareddydendi/PycharmProjects/dubbing_claude(xtts)/input.mp4"
TARGET_LANG   = "en"
OUTPUT_DIR    = "./output"
SPEAKER_WAV   = None
WHISPER_MODEL = "medium"
N_CANDIDATES  = 6
SKIP_DEMUCS   = False
ELDER_SPEED   = 0.85
SYNC_TOL_S    = 0.200
LOAD_CACHE    = False         # set True after first successful run
# =============================================================================

import json
import logging
import pickle
import re
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

FLORES_MAP = {
    "hi": "hin_Deva", "en": "eng_Latn", "fr": "fra_Latn",
    "de": "deu_Latn", "es": "spa_Latn", "ta": "tam_Taml",
    "te": "tel_Telu",  "mr": "mar_Deva", "ur": "urd_Arab",
    "zh": "zho_Hans",  "ar": "ara_Arab", "ru": "rus_Cyrl",
    "pt": "por_Latn",  "bn": "ben_Beng", "ja": "jpn_Jpan",
    "ko": "kor_Hang",  "it": "ita_Latn", "nl": "nld_Latn",
    "gu": "guj_Gujr",  "pa": "pan_Guru", "kn": "kan_Knda",
    "ml": "mal_Mlym",
}

XTTS_LANG_MAP = {
    "en": "en", "hi": "hi", "fr": "fr", "de": "de", "es": "es",
    "it": "it", "pt": "pt", "ru": "ru", "zh": "zh-cn", "ja": "ja",
    "ko": "ko", "ar": "ar", "nl": "nl", "tr": "tr", "cs": "cs", "pl": "pl",
}

FILLERS = {"en": "Well, ", "hi": "तो, "}


@dataclass
class Segment:
    idx: int
    start: float
    end: float
    duration: float = 0.0
    source_text: str = ""
    source_lang: str = "hi"
    translated_text: str = ""
    selected_candidate: str = ""
    tts_audio: Optional[np.ndarray] = None
    tts_sr: int = 24000
    tts_duration: float = 0.0
    sync_error: float = 0.0
    skipped: bool = False

    def __post_init__(self):
        self.duration = round(self.end - self.start, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Audio helpers
# ─────────────────────────────────────────────────────────────────────────────

def safe_resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)

def is_silent(audio: np.ndarray, threshold: float = 0.001) -> bool:
    return float(np.abs(audio).max()) < threshold

def normalise(audio: np.ndarray, target_dbfs: float = -3.0) -> np.ndarray:
    peak = np.abs(audio).max()
    if peak < 1e-6:
        return audio
    return (audio / peak * (10 ** (target_dbfs / 20.0))).astype(np.float32)

def clean_translation(text: str) -> str:
    if not text:
        return text
    words = text.split()
    if not words:
        return text
    cleaned = [words[0]]
    for i in range(1, len(words)):
        if words[i] == words[i-1] and i >= 2 and words[i] == words[i-2]:
            continue
        cleaned.append(words[i])
    return " ".join(cleaned)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Audio Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_audio(video_path: str, out_wav: str, sample_rate: int = 16000) -> str:
    log.info(f"[FFmpeg] Extracting audio -> {out_wav}")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", str(sample_rate),
        "-vn", "-acodec", "pcm_s16le", out_wav,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{r.stderr}")
    return out_wav


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 + 3 — Whisper-based segmentation + transcription (combined)
# This replaces Silero VAD entirely. Whisper handles noisy audio much better.
# ─────────────────────────────────────────────────────────────────────────────

def whisper_segment_and_transcribe(wav_path: str, model_size: str = "medium",
                                     min_seg_s: float = 1.0,
                                     max_seg_s: float = 8.0,
                                     pause_threshold_s: float = 0.6
                                     ) -> List[Segment]:
    """
    Run Whisper on the full audio. Use its sentence-level timestamps directly,
    then split overly long segments at natural pause boundaries.
    Returns a list of populated Segment objects (with source_text already filled).
    """
    import whisper

    log.info(f"[Whisper] Loading model ({model_size}) for segmentation+ASR …")
    model = whisper.load_model(model_size)

    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    log.info(f"[Whisper] Transcribing full audio with word timestamps … (this can take a while)")
    result = model.transcribe(
        audio,
        language="hi",
        task="transcribe",
        word_timestamps=True,
        temperature=0.0,
        condition_on_previous_text=False,
        fp16=torch.cuda.is_available(),
        verbose=False,
    )

    raw_segments = result.get("segments", [])
    log.info(f"[Whisper] Got {len(raw_segments)} raw segments. Refining …")

    # collect all words with timestamps
    words = []
    for seg in raw_segments:
        for w in seg.get("words", []):
            if w.get("word") and w.get("start") is not None and w.get("end") is not None:
                words.append({
                    "word":  w["word"].strip(),
                    "start": float(w["start"]),
                    "end":   float(w["end"]),
                })

    if not words:
        # fallback: use raw segments without word splits
        log.warning("[Whisper] No word-level timestamps. Using sentence-level.")
        segments = []
        for i, seg in enumerate(raw_segments):
            text = seg.get("text", "").strip()
            if text:
                segments.append(Segment(
                    idx=i,
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    source_text=text,
                ))
        return segments

    # group words into segments based on pauses + max length
    final_segments: List[Segment] = []
    current_words: List[dict] = []
    seg_start = words[0]["start"]
    idx = 0

    for i, w in enumerate(words):
        # gap from previous word
        if current_words:
            gap = w["start"] - current_words[-1]["end"]
        else:
            gap = 0.0

        seg_so_far = (current_words[-1]["end"] - seg_start) if current_words else 0.0

        # decide whether to flush current segment
        should_flush = False
        if current_words and gap >= pause_threshold_s and seg_so_far >= min_seg_s:
            should_flush = True
        elif seg_so_far >= max_seg_s:
            should_flush = True

        if should_flush:
            text = " ".join(cw["word"] for cw in current_words).strip()
            if text:
                final_segments.append(Segment(
                    idx=idx,
                    start=seg_start,
                    end=current_words[-1]["end"],
                    source_text=text,
                ))
                idx += 1
            current_words = [w]
            seg_start = w["start"]
        else:
            current_words.append(w)

    # flush remaining
    if current_words:
        text = " ".join(cw["word"] for cw in current_words).strip()
        if text:
            final_segments.append(Segment(
                idx=idx,
                start=seg_start,
                end=current_words[-1]["end"],
                source_text=text,
            ))

    log.info(f"[Whisper] Final segment count: {len(final_segments)}")
    if final_segments:
        total = sum(s.duration for s in final_segments)
        log.info(f"[Whisper] Total speech time covered: {total:.1f}s")
    return final_segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Translation (NLLB-200-distilled-1.3B)
# ─────────────────────────────────────────────────────────────────────────────

def translate_segments(segments: List[Segment], target_lang: str = "en",
                        batch_size: int = 8) -> List[Segment]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "facebook/nllb-200-distilled-1.3B"
    tgt_flores  = FLORES_MAP.get(target_lang, "eng_Latn")
    src_flores  = FLORES_MAP["hi"]

    log.info(f"[NLLB] Loading {model_name} …")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    nllb      = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    nllb      = nllb.to(device).eval()

    active_idxs = [s.idx for s in segments if s.source_text.strip()]
    by_idx      = {s.idx: s for s in segments}

    log.info(f"[NLLB] Translating {len(active_idxs)} segments: {src_flores} -> {tgt_flores}")
    for i in range(0, len(active_idxs), batch_size):
        batch_idxs = active_idxs[i: i + batch_size]
        texts = [by_idx[idx].source_text for idx in batch_idxs]

        tokenizer.src_lang = src_flores
        inputs = tokenizer(texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(device)
        forced_bos = tokenizer.convert_tokens_to_ids(tgt_flores)
        with torch.no_grad():
            outputs = nllb.generate(
                **inputs, forced_bos_token_id=forced_bos,
                num_beams=5, max_length=512,
                no_repeat_ngram_size=3, repetition_penalty=1.3,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for idx, text in zip(batch_idxs, decoded):
            by_idx[idx].translated_text = clean_translation(text.strip())

    for seg in segments:
        if not seg.source_text.strip():
            seg.skipped = True
            seg.translated_text = ""

    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 5+6 — Duration prediction + candidate rewriting
# ─────────────────────────────────────────────────────────────────────────────

def count_syllables(text: str, lang: str) -> int:
    if lang in ("hi", "mr"):
        syl = 0
        for ch in text:
            if "DEVANAGARI LETTER" in unicodedata.name(ch, ""):
                syl += 1
            elif ch == "\u094D":
                syl = max(syl - 1, 0)
        return max(syl, 1)
    groups   = re.findall(r"[aeiou]+", text.lower())
    silent_e = len(re.findall(r"[^aeiou]e\b", text.lower()))
    return max(len(groups) - silent_e, 1)


def predict_dur(text: str, lang: str, rate: float = 4.0) -> float:
    return count_syllables(text, lang) / rate


def generate_candidates(text: str, target_dur: float, lang: str, n: int = 6) -> List[str]:
    if not text.strip():
        return [text]
    candidates = [text]
    if predict_dur(text, lang) < target_dur * 0.85:
        candidates.append(FILLERS.get(lang, "Well, ") + text)
    for r in [0.92, 0.82, 0.72, 0.62, 0.50]:
        s = " ".join(text.split()[:max(1, round(len(text.split()) * r))])
        if s not in candidates:
            candidates.append(s)
        if len(candidates) >= n:
            break
    return candidates[:n]


def select_best(candidates: List[str], target_dur: float, lang: str) -> str:
    return max(candidates,
               key=lambda t: -abs(predict_dur(t, lang) - target_dur) + 0.3 * len(t.split()))


def rewrite_segments(segments: List[Segment], target_lang: str, n: int = 6) -> List[Segment]:
    log.info("[Rewrite] Selecting best candidates …")
    for seg in tqdm(segments, desc="[Rewrite]"):
        if seg.skipped or not seg.translated_text.strip():
            seg.selected_candidate = ""
            continue
        cands = generate_candidates(seg.translated_text, seg.duration, target_lang, n)
        seg.selected_candidate = select_best(cands, seg.duration, target_lang)
    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — TTS (XTTS-v2)
# ─────────────────────────────────────────────────────────────────────────────

def load_xtts(target_lang: str, speaker_wav: Optional[str] = None):
    from TTS.api import TTS

    log.info("[XTTS] Loading XTTS-v2 …")
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    tts       = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    lang_code = XTTS_LANG_MAP.get(target_lang, "en")

    fallback_speaker = "Claribel Dervla"
    built_in = getattr(tts.synthesizer.tts_model, "speaker_manager", None)
    if built_in and hasattr(built_in, "speaker_names"):
        names = list(built_in.speaker_names)
        if names:
            fallback_speaker = names[0]

    log.info(f"[XTTS] Using built-in speaker: {fallback_speaker}")

    def synthesize(text: str) -> Tuple[np.ndarray, int]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            out_path = f.name
        try:
            tts.tts_to_file(
                text=text, file_path=out_path,
                speaker=fallback_speaker,
                language=lang_code, speed=ELDER_SPEED,
            )
            audio, sr = sf.read(out_path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio.astype(np.float32)
            return normalise(audio, target_dbfs=-3.0), int(sr)
        finally:
            if os.path.exists(out_path):
                os.unlink(out_path)

    return synthesize


def synthesize_segments(segments: List[Segment], target_lang: str,
                         speaker_wav: Optional[str] = None) -> List[Segment]:
    synthesize = load_xtts(target_lang, speaker_wav)
    for seg in tqdm(segments, desc="[XTTS TTS]"):
        if seg.skipped or not seg.selected_candidate.strip():
            seg.tts_audio    = np.zeros(int(seg.duration * 24000), dtype=np.float32)
            seg.tts_sr       = 24000
            seg.tts_duration = seg.duration
            continue
        try:
            audio, sr        = synthesize(seg.selected_candidate)
            seg.tts_audio    = audio
            seg.tts_sr       = sr
            seg.tts_duration = len(audio) / sr
            seg.sync_error   = abs(seg.tts_duration - seg.duration)
        except Exception as e:
            log.warning(f"  Seg {seg.idx} failed: {e}. Using silence.")
            seg.tts_audio    = np.zeros(int(seg.duration * 24000), dtype=np.float32)
            seg.tts_sr       = 24000
            seg.tts_duration = seg.duration
    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Time-stretch
# ─────────────────────────────────────────────────────────────────────────────

def time_stretch_segment(seg: Segment) -> Segment:
    if seg.tts_audio is None or seg.tts_duration == 0:
        return seg
    if abs(seg.tts_duration - seg.duration) <= SYNC_TOL_S:
        return seg

    target_samples = int(seg.duration * seg.tts_sr)
    current_len    = len(seg.tts_audio)
    if current_len == 0:
        return seg

    ratio = target_samples / current_len
    if 0.80 <= ratio <= 1.25:
        try:
            stretched = librosa.effects.time_stretch(seg.tts_audio, rate=1.0 / ratio)
            if len(stretched) > target_samples:
                stretched = stretched[:target_samples]
            else:
                stretched = np.pad(stretched, (0, target_samples - len(stretched)))
            seg.tts_audio = normalise(stretched)
        except Exception:
            seg.tts_audio = safe_resample(seg.tts_audio, current_len, target_samples)
    elif target_samples > current_len:
        seg.tts_audio = np.pad(seg.tts_audio, (0, target_samples - current_len))
    else:
        seg.tts_audio = seg.tts_audio[:target_samples]

    seg.tts_duration = len(seg.tts_audio) / seg.tts_sr
    seg.sync_error   = abs(seg.tts_duration - seg.duration)
    return seg


# ─────────────────────────────────────────────────────────────────────────────
# Step 9 — Background separation (Demucs)
# ─────────────────────────────────────────────────────────────────────────────

def separate_background(wav_path: str, output_dir: str) -> Optional[str]:
    log.info("[Demucs] Separating background …")
    cmd = ["python", "-m", "demucs", "--two-stems", "vocals", "-o", output_dir, wav_path]
    r   = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log.warning(f"[Demucs] Failed:\n{r.stderr[:400]}")
        return None
    bg = Path(output_dir) / "htdemucs" / Path(wav_path).stem / "no_vocals.wav"
    if not bg.exists():
        return None
    audio, _ = sf.read(str(bg))
    if is_silent(audio, threshold=0.001):
        return None
    log.info(f"[Demucs] Background -> {bg}")
    return str(bg)


# ─────────────────────────────────────────────────────────────────────────────
# Step 10 — Assembly + remix + remux
# ─────────────────────────────────────────────────────────────────────────────

def assemble_dub_track(segments: List[Segment], total_duration: float,
                        target_sr: int = 24000) -> np.ndarray:
    total_samples = int(total_duration * target_sr) + target_sr
    dub_track     = np.zeros(total_samples, dtype=np.float32)
    placed = 0
    for seg in segments:
        if seg.tts_audio is None or is_silent(seg.tts_audio):
            continue
        audio = seg.tts_audio.copy()
        if seg.tts_sr != target_sr:
            audio = safe_resample(audio, seg.tts_sr, target_sr)

        fade = min(int(0.01 * target_sr), len(audio) // 4)
        if fade > 0:
            audio[:fade]  *= np.linspace(0, 1, fade)
            audio[-fade:] *= np.linspace(1, 0, fade)

        start = int(seg.start * target_sr)
        end   = start + len(audio)
        if start >= total_samples:
            continue
        if end > total_samples:
            audio = audio[:total_samples - start]
            end   = total_samples
        dub_track[start:end] += audio
        placed += 1

    log.info(f"[Assemble] Placed {placed}/{len(segments)}. Peak: {np.abs(dub_track).max():.4f}")
    if is_silent(dub_track):
        raise RuntimeError("FATAL: dub track is silent.")
    return normalise(dub_track, target_dbfs=-3.0)


def remix_audio(dub_track: np.ndarray, bg_path: Optional[str],
                dub_sr: int, output_wav: str,
                dub_level: float = 0.85, bg_level: float = 0.25) -> str:
    if bg_path and Path(bg_path).exists():
        log.info("[Remix] Mixing with background …")
        bg, bg_sr = sf.read(bg_path)
        if bg.ndim > 1:
            bg = bg.mean(axis=1)
        bg = bg.astype(np.float32)
        if bg_sr != dub_sr:
            bg = safe_resample(bg, bg_sr, dub_sr)
        min_len = min(len(dub_track), len(bg))
        mixed   = dub_track[:min_len] * dub_level + bg[:min_len] * bg_level
        mixed   = normalise(mixed, target_dbfs=-3.0)
    else:
        mixed = dub_track
    sf.write(output_wav, mixed, dub_sr, subtype="PCM_16")
    check, _ = sf.read(output_wav)
    log.info(f"[Remix] Output peak: {np.abs(check).max():.4f}  -> {output_wav}")
    if is_silent(check):
        raise RuntimeError("FATAL: mixed WAV is silent.")
    return output_wav


def remux_video(video_path: str, audio_path: str, output_mp4: str) -> str:
    log.info(f"[FFmpeg] Remuxing -> {output_mp4}")
    cmd = [
        "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_mp4,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg remux failed:\n{r.stderr}")
    return output_mp4


# ─────────────────────────────────────────────────────────────────────────────
# Step 11 — Timing report
# ─────────────────────────────────────────────────────────────────────────────

def save_timing_report(segments: List[Segment], target_lang: str, out_path: str) -> None:
    active    = [s for s in segments if not s.skipped and s.tts_duration > 0]
    errors_ms = [s.sync_error * 1000 for s in active]
    tol       = SYNC_TOL_S * 1000
    within    = sum(1 for e in errors_ms if e <= tol)

    report = {
        "target_language":   target_lang,
        "total_segments":    len(segments),
        "active_segments":   len(active),
        "skipped_segments":  len(segments) - len(active),
        "sync_tolerance_ms": tol,
        "within_tolerance":  within,
        "mean_error_ms":     round(float(np.mean(errors_ms)), 1) if errors_ms else 0,
        "median_error_ms":   round(float(np.median(errors_ms)), 1) if errors_ms else 0,
        "p95_error_ms":      round(float(np.percentile(errors_ms, 95)), 1) if errors_ms else 0,
        "max_error_ms":      round(float(np.max(errors_ms)), 1) if errors_ms else 0,
        "segments": [{
            "idx": s.idx, "start_s": round(s.start, 3), "end_s": round(s.end, 3),
            "duration_s": round(s.duration, 3), "source_lang": s.source_lang,
            "source_text": s.source_text, "translated_text": s.translated_text,
            "selected_candidate": s.selected_candidate,
            "tts_duration_s": round(s.tts_duration, 3),
            "sync_error_ms": round(s.sync_error * 1000, 1),
            "within_tolerance": s.sync_error * 1000 <= tol,
            "skipped": s.skipped,
        } for s in segments],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    log.info("\n" + "=" * 55)
    log.info(f"  TIMING REPORT — {target_lang.upper()}")
    log.info(f"  Segments: {len(segments)} total, {len(active)} active")
    log.info(f"  Within ±200ms: {within}/{len(active)} ({100*within/max(len(active),1):.1f}%)")
    log.info(f"  Mean / Median: {report['mean_error_ms']} / {report['median_error_ms']} ms")
    log.info(f"  Saved -> {out_path}")
    log.info("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    video_path: str    = INPUT_VIDEO,
    target_lang: str   = TARGET_LANG,
    output_dir: str    = OUTPUT_DIR,
    speaker_wav        = SPEAKER_WAV,
    whisper_model: str = WHISPER_MODEL,
    n_candidates: int  = N_CANDIDATES,
    skip_demucs: bool  = SKIP_DEMUCS,
    load_cache: bool   = LOAD_CACHE,
) -> Tuple[str, str]:

    os.makedirs(output_dir, exist_ok=True)
    base = Path(video_path).stem
    t0   = time.time()

    raw_wav = os.path.join(output_dir, f"{base}_raw.wav")
    extract_audio(video_path, raw_wav)

    cache_path = os.path.join(output_dir, "segments_cache.pkl")
    if load_cache and os.path.exists(cache_path):
        log.info("[Cache] Loading segments …")
        with open(cache_path, "rb") as f:
            segments = pickle.load(f)
        log.info(f"[Cache] {len(segments)} segments loaded.")
    else:
        # Whisper does both segmentation and transcription in one pass
        segments = whisper_segment_and_transcribe(raw_wav, model_size=whisper_model)
        if not segments:
            raise RuntimeError("No speech detected.")
        segments = translate_segments(segments, target_lang=target_lang)
        with open(cache_path, "wb") as f:
            pickle.dump(segments, f)
        log.info(f"[Cache] Saved -> {cache_path}")

    segments = rewrite_segments(segments, target_lang=target_lang, n=n_candidates)
    segments = synthesize_segments(segments, target_lang=target_lang, speaker_wav=speaker_wav)

    log.info("[Stretch] Adjusting out-of-tolerance segments …")
    for i, seg in enumerate(segments):
        segments[i] = time_stretch_segment(seg)

    bg_path: Optional[str] = None
    if not skip_demucs:
        bg_path = separate_background(raw_wav, os.path.join(output_dir, "demucs"))
    log.info(f"[BG] Background path: {bg_path}")

    audio_full, raw_sr = sf.read(raw_wav)
    total_duration = len(audio_full) / raw_sr
    dub_sr    = segments[0].tts_sr if segments and segments[0].tts_sr else 24000
    dub_track = assemble_dub_track(segments, total_duration, target_sr=dub_sr)

    mixed_wav  = os.path.join(output_dir, f"{base}_dub_{target_lang}.wav")
    remix_audio(dub_track, bg_path, dub_sr, mixed_wav)

    output_mp4 = os.path.join(output_dir, f"output_{target_lang}.mp4")
    remux_video(video_path, mixed_wav, output_mp4)

    report_path = os.path.join(output_dir, "timing_report.json")
    save_timing_report(segments, target_lang, report_path)

    log.info(f"\n✅  Done in {(time.time()-t0)/60:.1f} min")
    log.info(f"    Video  -> {output_mp4}")
    log.info(f"    Report -> {report_path}")
    return output_mp4, report_path


if __name__ == "__main__":
    out_video, out_report = run_pipeline()
    print(f"\nDubbed video   -> {out_video}")
    print(f"Timing report  -> {out_report}")
