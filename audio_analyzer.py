"""
MindSculpt - Real-time Emotional Sculpting App
Audio Analyzer using librosa for voice analysis
"""

import numpy as np
from collections import deque
from typing import Dict, Optional
import threading
import time

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

# Try to import librosa and sounddevice, fall back to simpler approach
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("Warning: librosa not available, using fallback audio analysis")

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False
    print("Warning: sounddevice not available, audio input disabled")


class AudioAnalyzer:
    """Analyzes audio input to extract emotional features."""
    
    # Audio buffer settings
    SAMPLE_RATE = 22050
    BUFFER_DURATION = 0.1  # 100ms buffer for real-time processing
    FRAME_LENGTH = 2048
    HOP_LENGTH = 512
    PROCESS_INTERVAL = 0.18
    
    # Feature smoothing
    FEATURE_HISTORY_SIZE = 10
    
    def __init__(self):
        self.sample_rate = self.SAMPLE_RATE
        self.buffer = []
        self.buffer_lock = threading.Lock()
        self.use_librosa = LIBROSA_AVAILABLE
        self.use_sounddevice = SOUNDDEVICE_AVAILABLE
        
        # Feature history for smoothing
        self.pitch_history = deque(maxlen=self.FEATURE_HISTORY_SIZE)
        self.energy_history = deque(maxlen=self.FEATURE_HISTORY_SIZE)
        self.speech_rate_history = deque(maxlen=self.FEATURE_HISTORY_SIZE)
        self.silence_history = deque(maxlen=self.FEATURE_HISTORY_SIZE)
        self.mfcc_history = deque(maxlen=self.FEATURE_HISTORY_SIZE)
        
        # Audio stream
        self.stream = None
        self.is_recording = False
        
        # For speech rate calculation
        self.energy_threshold = 0.01
        self.consonant_frames = deque(maxlen=20)
        self.last_speech_time = None
        self.last_snap_time = 0.0
        self.last_process_time = 0.0
        self.last_features = None
        
    def start(self):
        """Start audio capture."""
        self.is_recording = True
        
        if not self.use_sounddevice:
            print("Warning: sounddevice not available, audio input disabled")
            return
            
        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"Audio callback status: {status}")
            if self.is_recording:
                with self.buffer_lock:
                    self.buffer.append(indata.copy())
                    
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            callback=audio_callback,
            blocksize=self.FRAME_LENGTH
        )
        try:
            self.stream.start()
        except Exception as e:
            print(f"Warning: could not start audio input: {e}")
            self.stream = None
            self.is_recording = False
        
    def stop(self):
        """Stop audio capture."""
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            
    def process_audio(self) -> Optional[Dict[str, float]]:
        """
        Process accumulated audio buffer and extract features.
        
        Returns:
            Dictionary with 4 audio features + 10 MFCCs or None if no audio
        """
        with self.buffer_lock:
            if not self.buffer:
                return self.last_features
                
            # Combine buffer
            audio_data = np.concatenate(self.buffer, axis=0).flatten()
            now = time.time()
            if now - self.last_process_time < self.PROCESS_INTERVAL:
                return self.last_features
            self.buffer.clear()
            
        if len(audio_data) < self.FRAME_LENGTH:
            return self.last_features
            
        # Extract features
        features = self._extract_features(audio_data)
        
        # Update history
        self.pitch_history.append(features['pitch_variance'])
        self.energy_history.append(features['energy'])
        self.speech_rate_history.append(features['speech_rate'])
        self.silence_history.append(features['silence_ratio'])
        self.mfcc_history.append(features['mfccs'])
        self.last_process_time = time.time()
        self.last_features = features
        
        return features
        
    def _extract_features(self, audio: np.ndarray) -> Dict[str, float]:
        """Extract all audio features from a segment."""
        
        if self.use_librosa:
            # Feature 1: Pitch variance
            pitch_variance = self._calculate_pitch_variance(audio)
            
            # Feature 2: Energy (RMS)
            energy = self._calculate_energy(audio)
        else:
            # Fallback: Simple audio analysis without librosa
            pitch_variance = self._calculate_energy(audio) * 0.5
            energy = self._calculate_energy(audio)
        
        # Feature 3: Speech rate estimation
        speech_rate = self._calculate_speech_rate(audio)
        
        # Feature 4: Silence ratio
        silence_ratio = self._calculate_silence_ratio(audio)
        
        # MFCC coefficients
        if self.use_librosa:
            mfccs = self._calculate_mfccs(audio)
        else:
            mfccs = np.zeros(10)

        snap_strength = self._calculate_snap_strength(audio, energy)
        is_snap = False
        now = time.time()
        if snap_strength > 0.72 and now - self.last_snap_time > 0.8:
            is_snap = True
            self.last_snap_time = now
        
        return {
            'pitch_variance': pitch_variance,
            'energy': energy,
            'speech_rate': speech_rate,
            'silence_ratio': silence_ratio,
            'mfccs': mfccs,
            'snap_strength': snap_strength,
            'is_snap': is_snap,
        }
        
    def _calculate_pitch_variance_fallback(self, audio: np.ndarray) -> float:
        """Fallback pitch calculation without librosa."""
        # Use zero-crossing rate as a proxy for pitch variation
        zero_crossings = np.sum(np.abs(np.diff(np.sign(audio)))) / len(audio)
        return min(zero_crossings * 2, 1.0)
        
        # Feature 3: Speech rate estimation
        speech_rate = self._calculate_speech_rate(audio)
        
        # Feature 4: Silence ratio
        silence_ratio = self._calculate_silence_ratio(audio)
        
        # MFCC coefficients
        mfccs = self._calculate_mfccs(audio)
        
        return {
            'pitch_variance': pitch_variance,
            'energy': energy,
            'speech_rate': speech_rate,
            'silence_ratio': silence_ratio,
            'mfccs': mfccs
        }
        
    def _calculate_pitch_variance(self, audio: np.ndarray) -> float:
        """Calculate pitch variance (normalized 0-1)."""
        # Extract pitch using librosa's pitch tracking
        try:
            pitches, magnitudes = librosa.piptrack(
                y=audio,
                sr=self.sample_rate,
                hop_length=self.HOP_LENGTH
            )
            
            # Get pitch values above threshold
            pitch_values = []
            for i in range(pitches.shape[1]):
                pitch = pitches[:, i].max()
                if pitch > 0:
                    pitch_values.append(pitch)
                    
            if len(pitch_values) < 2:
                return 0.0
                
            # Calculate variance
            variance = np.var(pitch_values)
            
            # Normalize (typical max variance ~5000 for speech)
            return min(variance / 5000, 1.0)
            
        except Exception:
            return 0.0
            
    def _calculate_energy(self, audio: np.ndarray) -> float:
        """Calculate RMS energy (normalized 0-1)."""
        rms = np.sqrt(np.mean(audio ** 2))
        
        # Normalize (typical max RMS ~0.5 for speech)
        return min(rms / 0.5, 1.0)
        
    def _calculate_speech_rate(self, audio: np.ndarray) -> float:
        """Estimate speech rate based on energy changes."""
        # Calculate frame energies
        energies = []
        for i in range(0, len(audio) - self.FRAME_LENGTH, self.HOP_LENGTH):
            frame = audio[i:i + self.FRAME_LENGTH]
            energy = np.sqrt(np.mean(frame ** 2))
            energies.append(energy)
            
        if len(energies) < 2:
            return 0.0
            
        # Count energy peaks (potential syllable boundaries)
        energies = np.array(energies)
        threshold = np.mean(energies) * 1.5
        
        # Find peaks
        peaks = []
        for i in range(1, len(energies) - 1):
            if energies[i] > threshold:
                if energies[i] > energies[i-1] and energies[i] > energies[i+1]:
                    peaks.append(i)
                    
        # Estimate speech rate (peaks per second)
        duration = len(audio) / self.sample_rate
        speech_rate = len(peaks) / duration if duration > 0 else 0
        
        # Normalize (typical max ~10 syllables/second)
        return min(speech_rate / 10, 1.0)
        
    def _calculate_silence_ratio(self, audio: np.ndarray) -> float:
        """Calculate ratio of silence to speech."""
        # Calculate frame energies
        energies = []
        for i in range(0, len(audio) - self.FRAME_LENGTH, self.HOP_LENGTH):
            frame = audio[i:i + self.FRAME_LENGTH]
            energy = np.sqrt(np.mean(frame ** 2))
            energies.append(energy)
            
        if len(energies) == 0:
            return 1.0
            
        # Count frames below threshold
        silent_frames = sum(1 for e in energies if e < self.energy_threshold)
        
        return silent_frames / len(energies)
        
    def _calculate_mfccs(self, audio: np.ndarray) -> np.ndarray:
        """Calculate 10 MFCC coefficients."""
        try:
            mfccs = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=10,
                hop_length=self.HOP_LENGTH
            )
            
            # Return mean MFCCs
            return np.mean(mfccs, axis=1)
            
        except Exception:
            return np.zeros(10)

    def _calculate_snap_strength(self, audio: np.ndarray, energy: float) -> float:
        """Estimate whether the buffer contains a finger snap or clap transient."""
        peak = float(np.max(np.abs(audio)))
        crest = peak / (float(np.sqrt(np.mean(audio ** 2))) + 1e-6)
        zero_crossings = float(np.mean(np.abs(np.diff(np.sign(audio)))) * 0.5)

        highpass = np.diff(audio, prepend=audio[0])
        transient = float(np.max(np.abs(highpass)))

        normalized_peak = np.clip(peak / 0.4, 0.0, 1.0)
        normalized_crest = np.clip((crest - 2.5) / 7.5, 0.0, 1.0)
        normalized_zcr = np.clip((zero_crossings - 0.03) / 0.22, 0.0, 1.0)
        normalized_transient = np.clip(transient / 0.25, 0.0, 1.0)
        normalized_energy = np.clip(energy / 0.25, 0.0, 1.0)

        return float(
            0.34 * normalized_peak
            + 0.24 * normalized_crest
            + 0.18 * normalized_transient
            + 0.14 * normalized_zcr
            + 0.10 * normalized_energy
        )
            
    def get_smoothed_features(self) -> Dict[str, float]:
        """Get smoothed features using temporal averaging."""
        if not self.pitch_history:
            return {
                'pitch_variance': 0.0,
                'energy': 0.0,
                'speech_rate': 0.0,
                'silence_ratio': 1.0,
                'mfccs': np.zeros(10),
                'snap_strength': 0.0,
                'is_snap': False,
            }
            
        mfccs = np.mean(np.stack(self.mfcc_history), axis=0) if self.mfcc_history else np.zeros(10)
        
        return {
            'pitch_variance': np.mean(list(self.pitch_history)),
            'energy': np.mean(list(self.energy_history)),
            'speech_rate': np.mean(list(self.speech_rate_history)),
            'silence_ratio': np.mean(list(self.silence_history)),
            'mfccs': mfccs,
            'snap_strength': 0.0,
            'is_snap': False,
        }
        
    def reset(self):
        """Reset the analyzer state."""
        with self.buffer_lock:
            self.buffer.clear()
            
        self.pitch_history.clear()
        self.energy_history.clear()
        self.speech_rate_history.clear()
        self.silence_history.clear()
        self.mfcc_history.clear()
        self.consonant_frames.clear()
        self.last_speech_time = None
        self.last_snap_time = 0.0
        self.last_process_time = 0.0
        self.last_features = None
