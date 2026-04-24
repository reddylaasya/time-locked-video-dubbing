# 🎙️ Time-Locked Video Dubbing for Elder-Friendly Viewing

An AI-powered system that converts multilingual videos into a single-language (Hindi/English) dubbed version with **time-locked speech synchronization**, ensuring a natural and comfortable viewing experience for elderly users.

---

## Project Overview

Many elderly viewers struggle with:
- Multilingual audio
- Fast or unnatural dubbing

This project solves that by generating **single-language dubbed videos** where:
- Speech is **clear and easy to follow**
- Audio is **naturally paced**
- Dubbed speech **ends at the same time** as the original speaker (±200 ms)

---

##  Key Features

-  Single-language dubbing (Hindi / English)
-  Time-locked speech synchronization (±200 ms)
-  Intelligent rewriting to match duration
-  Natural-sounding speech synthesis
-  Background audio preservation
-  Designed for elderly-friendly viewing experience

---

##  Pipeline Architecture

### 1. Audio Extraction
- FFmpeg extracts audio from video

### 2. Speech Segmentation
- Silero VAD splits audio into speech segments

### 3. Speech Recognition (ASR)
- Whisper transcribes multilingual speech

### 4. Translation
- NLLB-200 (distilled) translates segment-wise

### 5. Duration Prediction
- Uses phoneme/syllable count + regression model

### 6. Duration-Constrained Rewriting  (Core Contribution)
- Generates multiple candidate sentences
- Selects best based on duration + fluency

### 7. Text-to-Speech (TTS)
- MMS-TTS generates Hindi/English speech

### 8. Background Preservation (Optional)
- Demucs separates background audio
- Re-mixes with generated speech

### 9. Video Remuxing
- FFmpeg combines video + new dubbed audio

---

##  Output

-  `output_hi.mp4` / `output_en.mp4`
-  `timing_report.json`
  - Segment-wise timing error
  - Mean / Median / 95th percentile sync error

---

##  Option B: Real-Time Streaming (Extension)

- Live dubbing with 1–3 second latency
- Streaming ASR (faster-whisper / whisper.cpp)
- Low-latency TTS
- HLS / RTSP streaming output

---

##  Tech Stack

- Python
- FFmpeg
- Silero VAD
- Whisper / faster-whisper
- NLLB-200 (Transformers)
- MMS-TTS
- Demucs
- PyTorch / Hugging Face
