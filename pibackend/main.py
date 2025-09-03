import wave
import tempfile
import os


# Standard
import threading
import time
import requests
import numpy as np
from collections import deque
import urllib3
import socket
import json
import os
import io
from PIL import Image, ImageTk
import base64

# Audio
import speech_recognition as sr
import pyaudio
import numpy as np
from collections import deque
import threading
import queue

# Flask
from flask import Flask, jsonify, request, send_from_directory, Response
from flask_cors import CORS

# Scientific computing imports
from scipy.signal import hilbert, filtfilt, butter, find_peaks, welch
from scipy.interpolate import interp1d
from scipy.stats import median_abs_deviation, skew
from scipy import signal
import pywt
import joblib
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Sensor imports
import max30105
import board
import busio
import adafruit_mlx90614
import cv2

# Communication imports
import socketio

# AI API imports
import anthropic

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Server configuration
SERVER_IP = "replace with lambda server ip"
CLAUDE_API_KEY = "replace with claude api key"

# API endpoints
VITALS_API_URL = f"http://{SERVER_IP}:5000/api/vitals"
TEMPERATURE_API_URL = f"http://{SERVER_IP}:5000/api/temperature"
VISION_API_URL = f"http://{SERVER_IP}:5000/api/vision"

# Initialize AI clients
claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

# Signal processing parameters
SAMPLE_RATE = 25  # Hz
MEASUREMENT_DURATION = 30  # seconds
MAX_DATA_POINTS = 3000

MIC_DEVICE_INDEX = 1

def get_local_ip():
    """Get local IP address"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("8.8.8.8", 80))
    local_ip = s.getsockname()[0]
    s.close()
    return local_ip

LOCAL_IP = get_local_ip()

class SignalProcessor:
    """Advanced signal processing for vital signs (enhanced from original)"""
    
    @staticmethod
    def linear_regression_detrend(signal):
        """Remove linear trends from signal using linear regression"""
        if len(signal) < 10:
            return np.array(signal)
            
        x = np.arange(len(signal))
        coeffs = np.polyfit(x, signal, 1)
        trend = np.polyval(coeffs, x)
        return signal - trend
    
    @staticmethod
    def bandpass_filter(signal, lowcut, highcut, fs, order=4):
        """Apply bandpass filter to signal"""
        if len(signal) < 10:
            return signal
            
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        
        if low >= 1.0 or high >= 1.0 or low <= 0 or high <= low:
            return signal
            
        try:
            b, a = butter(order, [low, high], btype='band')
            return filtfilt(b, a, signal)
        except:
            return signal
    
    @staticmethod
    def peak_enhancement(signal, rb=1024, l_lt=0):
        """Peak enhancement algorithm from research paper"""
        signal = np.array(signal)
        if len(signal) == 0:
            return signal
            
        signal_range = np.max(signal) - np.min(signal)
        if signal_range == 0:
            return signal
            
        # Peak enhancement formula: P_enh = (x - l_lt) * rb / range(x)
        enhanced = (signal - l_lt) * rb / signal_range
        return enhanced
    
    @staticmethod
    def hampel_filter(signal, window_size=6, threshold=3):
        """Hampel filter for outlier detection and removal"""
        signal = np.array(signal, dtype=float)
        n = len(signal)
        if n < window_size:
            return signal
            
        # Pad signal at the end with mean values
        padding_size = window_size // 2
        mean_val = np.mean(signal)
        padded_signal = np.concatenate([signal, np.full(padding_size, mean_val)])
        
        filtered_signal = signal.copy()
        
        for i in range(n):
            # Define window bounds
            start_idx = max(0, i - padding_size)
            end_idx = min(len(padded_signal), i + padding_size + 1)
            
            window = padded_signal[start_idx:end_idx]
            median_val = np.median(window)
            mad = median_abs_deviation(window, scale='normal')
            
            # Check if current point is an outlier
            if abs(signal[i] - median_val) > threshold * mad:
                filtered_signal[i] = median_val
                
        return filtered_signal
    
    @staticmethod
    def welch_respiratory_rate_from_hrv(rr_intervals):
        """Apply Welch's method to R-R intervals for HRV-based respiratory rate"""
        print(f"🔍 Welch HRV: Input R-R intervals: {rr_intervals}")
        
        # Step 1: Create time series from R-R intervals
        time_points = np.cumsum(np.concatenate([[0], rr_intervals]))
        total_time = time_points[-1]
        
        # Step 2: Resample to 125 Hz (paper specification)
        sample_rate = 125.0
        uniform_time = np.arange(0, total_time, 1.0/sample_rate)
        
        # Step 3: Interpolate R-R intervals to uniform grid
        interp_func = interp1d(time_points[:-1], rr_intervals, kind='linear', 
                          bounds_error=False, fill_value='extrapolate')
        uniform_rr_signal = interp_func(uniform_time)
        
        # Remove NaN values
        valid_mask = ~np.isnan(uniform_rr_signal)
        uniform_rr_signal = uniform_rr_signal[valid_mask]
        
        print(f"🔍 Welch HRV: Uniform signal length: {len(uniform_rr_signal)}")
        
        if len(uniform_rr_signal) < 100:
            print("❌ Welch HRV: Insufficient data after interpolation")
            return None
        
        # Step 4: Apply Welch method with paper parameters
        nperseg = len(uniform_rr_signal)  # Length of data
        noverlap = int(nperseg * 0.5)     # 50% overlap
        
        frequencies, psd = welch(
            uniform_rr_signal,
            fs=sample_rate,        # 125 Hz
            window='hann',         # Hann Window
            nperseg=nperseg,       # Length of FFT = Length of data
            noverlap=noverlap,     # 50% overlapping points
            scaling='density'      # Density scaling
        )
        
        print(f"🔍 Welch HRV: Frequency resolution: {frequencies[1] - frequencies[0]:.4f} Hz")
        
        # Step 5: Find respiratory frequency (0.1-0.4 Hz range)
        resp_mask = (frequencies >= 0.1) & (frequencies <= 0.4)
        resp_frequencies = frequencies[resp_mask]
        resp_psd = psd[resp_mask]
        
        if len(resp_psd) == 0:
            print("❌ Welch HRV: No frequencies in respiratory range")
            return None
        
        # Debug: Print PSD values
        print("🔍 Welch HRV: PSD values:")
        for freq, power in zip(resp_frequencies[:10], resp_psd[:10]):  # First 10 values
            print(f"  {freq:.4f} Hz: {power:.6f}")
        
        # Step 6: Find dominant frequency (argmax P(i))
        max_idx = np.argmax(resp_psd)
        dominant_freq = resp_frequencies[max_idx]
        
        print(f"🔍 Welch HRV: Dominant frequency: {dominant_freq:.4f} Hz")
        
        # Step 7: Convert to breaths per minute (f × argmax P(i) × 60)
        respiratory_rate = dominant_freq * 60
        
        print(f"🔍 Welch HRV: Calculated RR: {respiratory_rate:.1f} breaths/min")
        
        # Step 8: Physiological validation
        if 8 <= respiratory_rate <= 25:
            return int(round(respiratory_rate))
        else:
            print(f"❌ Welch HRV: RR out of physiological range: {respiratory_rate}")
            return None

class PPGPredictor:
    """Lightweight PPG predictor for live blood pressure measurement"""
    
    def __init__(self):
        self.sampling_rate = 1000
        self.sbp_model = None
        self.dbp_model = None
        self.sbp_features = None
        self.dbp_features = None
        self.model_loaded = False
        
    def load_models(self):
        """Load pre-trained blood pressure models"""
        try:
            self.sbp_model = joblib.load('/home/jerryhuang/sbp_random_forest.pkl')
            self.sbp_features = joblib.load('/home/jerryhuang/sbp_features.pkl')
            self.dbp_model = joblib.load('/home/jerryhuang/dbp_random_forest.pkl')
            self.dbp_features = joblib.load('/home/jerryhuang/dbp_features.pkl')
            self.model_loaded = True
            print("✅ Blood pressure models loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load BP models: {e}")
            self.model_loaded = False
            return False
    
    def preprocess_segment(self, segment: np.ndarray) -> np.ndarray:
        """Preprocess PPG segment for BP prediction"""
        # Bandpass filter
        nyquist = self.sampling_rate / 2
        low = max(0.001, min(0.5 / nyquist, 0.99))
        high = max(low + 0.001, min(5.0 / nyquist, 0.99))
        
        b, a = signal.butter(6, [low, high], btype='band')
        filtered_segment = signal.filtfilt(b, a, segment)
        
        # Normalize
        normalized = filtered_segment - np.mean(filtered_segment)
        std_val = np.std(normalized)
        if std_val > 0:
            normalized = normalized / std_val
        
        # Scale to 0-1
        min_val = np.min(normalized)
        max_val = np.max(normalized)
        if max_val > min_val:
            normalized = (normalized - min_val) / (max_val - min_val)
        
        return normalized
    
    def calculate_quality_score(self, segment: np.ndarray) -> float:
        """Calculate signal quality score for BP prediction"""
        segment_clean = segment[np.isfinite(segment)]
        segment_skewness = abs(skew(segment_clean))
        signal_std = np.std(segment_clean)
        signal_range = np.max(segment_clean) - np.min(segment_clean)
        
        if 0.5 <= segment_skewness <= 2.0 and signal_std > 0.05 and signal_range > 0.3:
            return 0.8
        elif signal_std > 0.02 and signal_range > 0.1:
            return 0.6
        else:
            return 0.3
    
    def extract_features(self, segment: np.ndarray, age: float, weight: float, height: float, gender: int) -> dict:
        """Extract all features needed for BP prediction"""
        features = {}
        
        # Demographics
        features.update({
            'age': age,
            'height': height,
            'weight': weight,
            'BMI': weight / (height / 100) ** 2,
            'gender': gender
        })
        
        # Time domain features
        features['mean'] = np.mean(segment)
        features['std'] = np.std(segment)
        features['RMS'] = np.sqrt(np.mean(segment**2))
        
        # Find peaks and valleys
        peaks, _ = signal.find_peaks(segment, distance=200, height=np.mean(segment))
        valleys, _ = signal.find_peaks(-segment, distance=200, height=-np.mean(segment))
        
        if len(peaks) > 1:
            features['period'] = np.mean(np.diff(peaks))
        else:
            features['period'] = len(segment) / 3
        
        if len(valleys) > 0:
            features['dia_peak_idx'] = valleys[0]
        else:
            features['dia_peak_idx'] = len(segment) // 4
        
        # Maximum slope
        gradient = np.gradient(segment)
        features['max_slope_value'] = gradient[np.argmax(np.abs(gradient))]
        
        # Morphological features
        max_val = np.max(segment)
        min_val = np.min(segment)
        
        for pct in [25, 50, 75]:
            if max_val != min_val:
                threshold = min_val + (max_val - min_val) * (pct / 100)
                
                above = segment > threshold
                below = segment < threshold
                
                if np.any(above):
                    diff = np.diff(np.concatenate(([False], above, [False])).astype(int))
                    starts = np.where(diff == 1)[0]
                    ends = np.where(diff == -1)[0]
                    features[f'SW{pct}'] = np.mean(ends - starts) if len(starts) > 0 and len(ends) > 0 else len(segment) / 10
                else:
                    features[f'SW{pct}'] = len(segment) / 10
                
                if np.any(below):
                    diff = np.diff(np.concatenate(([False], below, [False])).astype(int))
                    starts = np.where(diff == 1)[0]
                    ends = np.where(diff == -1)[0]
                    features[f'DW{pct}'] = np.mean(ends - starts) if len(starts) > 0 and len(ends) > 0 else len(segment) / 10
                else:
                    features[f'DW{pct}'] = len(segment) / 10
                
                features[f'DW{pct}_SW{pct}'] = features[f'DW{pct}'] / features[f'SW{pct}'] if features[f'SW{pct}'] > 0 else 1.0
            else:
                features[f'SW{pct}'] = len(segment) / 10
                features[f'DW{pct}'] = len(segment) / 10
                features[f'DW{pct}_SW{pct}'] = 1.0
        
        # LASI
        if len(peaks) > 0 and len(valleys) > 0:
            features['LASI'] = abs(peaks[0] - valleys[0]) / self.sampling_rate
        else:
            features['LASI'] = 0.1
        
        # Wavelet features
        coeffs = pywt.wavedec(segment, 'db4', level=4)
        level_names = ['cA4', 'cD4', 'cD3', 'cD2', 'cD1']
        
        for coeff, name in zip(coeffs, level_names):
            if len(coeff) > 0:
                features[f'{name}_max'] = np.max(coeff)
                features[f'{name}_min'] = np.min(coeff)
                features[f'{name}_mean'] = np.mean(coeff)
                features[f'{name}_std'] = np.std(coeff)
            else:
                for stat in ['max', 'min', 'mean', 'std']:
                    features[f'{name}_{stat}'] = 0
        
        # Amplitude features
        features['fisher'] = skew(segment)
        if np.isnan(features['fisher']) or np.isinf(features['fisher']):
            features['fisher'] = 0.0
        
        # s1-s4 areas
        quarter_length = len(segment) // 4
        total_area = np.sum(np.abs(segment))
        for i in range(4):
            start_idx = i * quarter_length
            end_idx = (i + 1) * quarter_length if i < 3 else len(segment)
            region_area = np.sum(np.abs(segment[start_idx:end_idx]))
            features[f's{i+1}'] = region_area / total_area if total_area > 0 else 0.25
        
        return features
    
    def predict_blood_pressure(self, ppg_segment: np.ndarray, age: float, weight: float, height: float, gender: int):
        """Predict blood pressure from PPG segment"""
        if not self.model_loaded:
            return None, None, 0.0
            
        try:
            processed_segment = self.preprocess_segment(ppg_segment)
            quality = self.calculate_quality_score(processed_segment)
            
            features = self.extract_features(processed_segment, age, weight, height, gender)
            
            sbp_features_df = pd.DataFrame([features])[self.sbp_features].fillna(0)
            dbp_features_df = pd.DataFrame([features])[self.dbp_features].fillna(0)
            
            sbp_pred = self.sbp_model.predict(sbp_features_df)[0]
            dbp_pred = self.dbp_model.predict(dbp_features_df)[0]
            
            return sbp_pred, dbp_pred, quality
        except Exception as e:
            print(f"❌ BP prediction error: {e}")
            return None, None, 0.0

class EnhancedSensorSuite:
    """Comprehensive sensor suite with advanced signal processing"""

    def __init__(self):
        self.recorded_audio = None

        self.bp_predictor = PPGPredictor()
        self.bp_available = False
        self.bp_buffer = deque(maxlen=10000)  # High-freq buffer for BP
        self.recent_bp_readings = deque(maxlen=5)
        
        # Audio
        self.speech_recognizer = None
        self.microphone = None
        self.audio_detector = AudioLevelDetector(threshold=500, silence_duration=5.0)
        self.speech_thread = None
        self.speech_queue = queue.Queue()
        self.is_listening = False
        
        # Sensor objects
        self.max30105_sensor = None
        self.mlx90614_sensor = None
        self.camera = None
        
        # Sensor availability
        self.camera_available = False
        
        # Advanced data storage
        self.red_data = deque(maxlen=MAX_DATA_POINTS)
        self.ir_data = deque(maxlen=MAX_DATA_POINTS)
        self.time_data = deque(maxlen=MAX_DATA_POINTS)
        
        # Finger detection tracking
        self.finger_start_time = None
        self.finger_start_index = None
        
        # Current measurements
        self.current_hr = 0
        self.current_spo2 = 0
        self.current_rr = 0
        self.current_temp = 0
        self.current_sbp = 0
        self.current_dbp = 0
        
        # Recent measurements for stability
        self.recent_hr_peaks = deque(maxlen=20)
        self.recent_rr_peaks = deque(maxlen=10)
        
        # Control variables
        self.sample_rate = SAMPLE_RATE
        self.measurement_duration = MEASUREMENT_DURATION
        self.is_running = False
        self.start_time = time.time()

        # Cameras
        self.camera = None               # General webcam (/dev/video4)
        self.dermatoscope_camera = None  # USB2.0_UVC_PC_Camera (/dev/video0) 
        self.otoscope_camera = None      # Integrated_Webcam_HD (/dev/video2)
        
        # Current camera mode
        self.current_camera_mode = "general"  # "general", "otoscope", "dermatoscope"
        
        # WebSocket and AI Doctor communication
        self.sio = None
        self.latest_doctor_message = None
        
        # Initialize sensors
        self.init_sensors()

        self.load_bp_models()

        # Speech Recognition Constants
        self.init_speech_recognition()
        
        # Setup WebSocket connection
        self.setup_websocket()

    def init_sensors(self):
        """Initialize all sensors"""
        self.init_max30105()
        self.init_mlx90614()
        self.init_camera()

    def init_max30105(self):
        """Initialize MAX30105 sensor for HR, SpO2, and RR"""
        try:
            self.max30105_sensor = max30105.MAX30105()
            self.max30105_sensor.setup()
            print("✅ MAX30105 sensor initialized (Advanced Signal Processing)")
        except Exception as e:
            print(f"❌ MAX30105 initialization failed: {e}")
            raise

    def init_mlx90614(self):
        """Initialize MLX90614 sensor for body temperature"""
        try:
            i2c = busio.I2C(board.SCL, board.SDA, frequency=100000)
            self.mlx90614_sensor = adafruit_mlx90614.MLX90614(i2c)
            print("✅ MLX90614 sensor initialized (Temperature)")
        except Exception as e:
            print(f"❌ MLX90614 initialization failed: {e}")
            raise

    def load_bp_models(self):
        """Load blood pressure prediction models"""
        self.bp_available = self.bp_predictor.load_models()
        if self.bp_available:
            print("✅ Blood pressure prediction enabled")
        else:
            print("⚠️ Blood pressure prediction not available")

    def get_bp_segment(self, duration_seconds=2.1):
        """Get latest segment for blood pressure prediction"""
        if not self.bp_available:
            return None
            
        # For BP we need higher frequency data (simulated 1000Hz from 25Hz)
        num_samples_needed = int(duration_seconds * 1000)  # 2100 samples for 2.1s at 1000Hz
        
        if len(self.bp_buffer) < 50:  # Need minimum data
            return None
        
        # Get available data and interpolate to 1000Hz
        available_data = np.array(list(self.bp_buffer))
        
        # Create time vectors
        original_time = np.linspace(0, len(available_data) / 25, len(available_data))  # 25Hz original
        target_time = np.linspace(0, duration_seconds, num_samples_needed)  # 1000Hz target
        
        # Interpolate to higher frequency
        try:
            from scipy.interpolate import interp1d
            interp_func = interp1d(original_time, available_data, kind='cubic', 
                                bounds_error=False, fill_value='extrapolate')
            interpolated_data = interp_func(target_time)
            
            # Remove any NaN values
            interpolated_data = interpolated_data[~np.isnan(interpolated_data)]
            
            if len(interpolated_data) >= num_samples_needed:
                return interpolated_data[-num_samples_needed:]
            else:
                return interpolated_data if len(interpolated_data) > 1000 else None
                
        except Exception as e:
            print(f"❌ BP interpolation error: {e}")
            return None

    def calculate_blood_pressure(self):
        """Calculate blood pressure using ML model with default demographics"""
        if not self.bp_available:
            return None, None
            
        bp_segment = self.get_bp_segment(duration_seconds=2.1)
        if bp_segment is None:
            return None, None
        
        try:
            # Use default demographics (you can modify these)
            age = 45
            weight = 70  # kg
            height = 170  # cm
            gender = 1  # 1=male, 0=female
            
            sbp, dbp, quality = self.bp_predictor.predict_blood_pressure(
                bp_segment, age, weight, height, gender
            )
            
            if sbp is not None and dbp is not None and quality > 0.3:
                # Add to history for smoothing
                self.recent_bp_readings.append((sbp, dbp))
                
                # Calculate smoothed values
                if len(self.recent_bp_readings) >= 2:
                    recent_sbp = [reading[0] for reading in self.recent_bp_readings]
                    recent_dbp = [reading[1] for reading in self.recent_bp_readings]
                    smoothed_sbp = np.mean(recent_sbp)
                    smoothed_dbp = np.mean(recent_dbp)
                    
                    return int(smoothed_sbp), int(smoothed_dbp)
                else:
                    return int(sbp), int(dbp)
            
        except Exception as e:
            print(f"❌ Blood pressure calculation error: {e}")
            
        return None, None

    def init_camera(self):
        """Initialize all camera devices"""
        try:
            # General webcam (/dev/video4) - L01_HD_Webcam
            self.camera = cv2.VideoCapture("/dev/video2")
            if self.camera.isOpened():
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.camera_available = True
                print("✅ General Webcam (/dev/video4) initialized")
            
            # Dermatoscope camera (/dev/video0) - USB2.0_UVC_PC_Camera
            self.dermatoscope_camera = cv2.VideoCapture("/dev/video4")
            if self.dermatoscope_camera.isOpened():
                print("✅ Dermatoscope Camera (/dev/video0) initialized")
            
            # Otoscope camera (/dev/video2) - Integrated_Webcam_HD
            self.otoscope_camera = cv2.VideoCapture("/dev/video0")
            if self.otoscope_camera.isOpened():
                print("✅ Otoscope Camera (/dev/video2) initialized")
                
        except Exception as e:
            print(f"❌ Camera initialization failed: {e}")
            raise

    def get_current_camera(self):
        """Get the current active camera based on mode"""
        if self.current_camera_mode == "dermatoscope" and self.dermatoscope_camera:
            return self.dermatoscope_camera
        elif self.current_camera_mode == "otoscope" and self.otoscope_camera:
            return self.otoscope_camera
        else:
            return self.camera

    def set_camera_mode(self, mode):
        """Set camera mode: 'general', 'otoscope', or 'dermatoscope'"""
        self.current_camera_mode = mode
        device_info = {
            "general": "General Webcam (/dev/video4)",
            "dermatoscope": "Dermatoscope (/dev/video0)", 
            "otoscope": "Otoscope (/dev/video2)"
        }
        print(f"📷 Camera mode set to: {mode} - {device_info.get(mode, mode)}")

    def detect_finger_presence(self):
        """Advanced finger detection based on signal levels and pulsatile characteristics"""
        if len(self.ir_data) < 5:
            return False

        recent_ir = list(self.ir_data)[-5:]
        recent_red = list(self.red_data)[-5:]
        
        ir_mean = np.mean(recent_ir)
        red_mean = np.mean(recent_red)
        ir_std = np.std(recent_ir)
        red_std = np.std(recent_red)

        # Enhanced detection criteria
        ir_valid = 10000 < ir_mean < 90000
        red_valid = 10000 < red_mean < 90000
        ir_pulsatile = ir_std > 50
        red_pulsatile = red_std > 50
        
        finger_present = ir_valid and red_valid and (ir_pulsatile or red_pulsatile)
        
        # Track when finger detection starts
        if finger_present and self.finger_start_time is None:
            self.finger_start_time = time.time()
            self.finger_start_index = len(self.ir_data) - 5
            print(f"✅ Finger detected! IR: {ir_mean:.0f}, Red: {red_mean:.0f}")
        elif not finger_present and self.finger_start_time is not None:
            print("❌ Finger removed")
            self.finger_start_time = None
            self.finger_start_index = None
            self.recent_hr_peaks.clear()
            self.recent_rr_peaks.clear()
        
        return finger_present

    def get_finger_session_data(self):
        """Get data from when finger was first detected"""
        if self.finger_start_index is None or len(self.red_data) < 50:
            return None, None, None
            
        start_idx = max(0, self.finger_start_index)
        red_session = np.array(list(self.red_data)[start_idx:])
        ir_session = np.array(list(self.ir_data)[start_idx:])
        time_session = np.array(list(self.time_data)[start_idx:])
        
        return red_session, ir_session, time_session

    def load_bp_models(self):
        """Load blood pressure prediction models"""
        self.bp_available = self.bp_predictor.load_models()
        if self.bp_available:
            print("✅ Blood pressure prediction enabled")
        else:
            print("⚠️ Blood pressure prediction not available")

    def get_bp_segment(self, duration_seconds=2.1):
        """Get latest segment for blood pressure prediction"""
        if not self.bp_available:
            return None
            
        # For BP we need higher frequency data (simulated 1000Hz from 25Hz)
        num_samples_needed = int(duration_seconds * 1000)  # 2100 samples for 2.1s at 1000Hz
        
        if len(self.bp_buffer) < 50:  # Need minimum data
            return None
        
        # Get available data and interpolate to 1000Hz
        available_data = np.array(list(self.bp_buffer))
        
        # Create time vectors
        original_time = np.linspace(0, len(available_data) / 25, len(available_data))  # 25Hz original
        target_time = np.linspace(0, duration_seconds, num_samples_needed)  # 1000Hz target
        
        # Interpolate to higher frequency
        try:
            from scipy.interpolate import interp1d
            interp_func = interp1d(original_time, available_data, kind='cubic', 
                                bounds_error=False, fill_value='extrapolate')
            interpolated_data = interp_func(target_time)
            
            # Remove any NaN values
            interpolated_data = interpolated_data[~np.isnan(interpolated_data)]
            
            if len(interpolated_data) >= num_samples_needed:
                return interpolated_data[-num_samples_needed:]
            else:
                return interpolated_data if len(interpolated_data) > 1000 else None
                
        except Exception as e:
            print(f"❌ BP interpolation error: {e}")
            return None

    def calculate_blood_pressure(self):
        """Calculate blood pressure using ML model with default demographics"""
        if not self.bp_available:
            return None, None
            
        bp_segment = self.get_bp_segment(duration_seconds=2.1)
        if bp_segment is None:
            return None, None
        
        try:
            # Use default demographics (you can modify these)
            age = 45
            weight = 70  # kg
            height = 170  # cm
            gender = 1  # 1=male, 0=female
            
            sbp, dbp, quality = self.bp_predictor.predict_blood_pressure(
                bp_segment, age, weight, height, gender
            )
            
            if sbp is not None and dbp is not None and quality > 0.3:
                # Add to history for smoothing
                self.recent_bp_readings.append((sbp, dbp))
                
                # Calculate smoothed values
                if len(self.recent_bp_readings) >= 2:
                    recent_sbp = [reading[0] for reading in self.recent_bp_readings]
                    recent_dbp = [reading[1] for reading in self.recent_bp_readings]
                    smoothed_sbp = np.mean(recent_sbp)
                    smoothed_dbp = np.mean(recent_dbp)
                    
                    return int(smoothed_sbp), int(smoothed_dbp)
                else:
                    return int(sbp), int(dbp)
            
        except Exception as e:
            print(f"❌ Blood pressure calculation error: {e}")
            
        return None, None

    def read_max30105_data(self):
        """Read data from MAX30105 sensor and store in both regular and BP buffers"""
        try:
            samples = self.max30105_sensor.get_samples()
            if samples and len(samples) > 0:
                red = samples[-1][0] if isinstance(samples[-1], (list, tuple)) else samples[0]
                ir = samples[-1][1] if isinstance(samples[-1], (list, tuple)) else samples[1] if len(samples) > 1 else 0
            else:
                red = 0
                ir = 0

            current_time = time.time() - self.start_time
            
            # Store in regular buffers for HR/SpO2/RR
            self.red_data.append(red)
            self.ir_data.append(ir)
            self.time_data.append(current_time)
            
            # Store IR in high-frequency buffer for BP prediction
            if ir > 0:
                self.bp_buffer.append(ir)

            return red, ir, current_time
        except Exception as e:
            print(f"❌ Sensor read error: {e}")
            return 0, 0, 0

    def run_vitals_measurement(self):
        """Run vitals measurement (HR, SpO2, RR only - no BP or temperature)"""
        self.is_running = True
        self.start_time = time.time()

        print("🔍 Starting vitals measurement (HR, SpO2, RR)")

        # Reset current vitals
        self.current_hr = 0
        self.current_spo2 = 0
        self.current_rr = 0

        print("Place finger on pulse sensor for vitals measurement")

        # Wait for finger detection
        finger_wait_start = time.time()
        finger_detected = False

        while self.is_running and (time.time() - finger_wait_start < 30):
            red, ir, timestamp = self.read_max30105_data()

            if self.detect_finger_presence():
                print("✅ Finger detected - starting vitals measurement")
                print("Measuring HR, SpO2, and RR...")
                finger_detected = True
                break

            time.sleep(0.04)  # 25Hz sampling rate

        if not finger_detected:
            print("⚠️ Finger detection timeout")
            print("No finger detected")
            print("🚀 Sending timeout completion signal...")
            timeout_success = self.send_vitals_completion_signal(success=False, reason="finger_timeout")
            print(f"🎯 Timeout completion signal result: {timeout_success}")
            return False

        # Clear data and start fresh measurement
        self.red_data.clear()
        self.ir_data.clear()
        self.time_data.clear()
        self.start_time = time.time()

        measurement_start_time = time.time()
        last_calc_time = 0

        while self.is_running:
            current_time = time.time()
            elapsed = current_time - measurement_start_time

            red, ir, timestamp = self.read_max30105_data()

            if current_time - last_calc_time >= 1.0:
                last_calc_time = current_time

                if elapsed >= 5.0:
                    hr = self.get_heart_rate()
                    if hr:
                        self.current_hr = hr

                    if elapsed >= 3.0:
                        spo2 = self.get_spo2()
                        if spo2:
                            self.current_spo2 = spo2

                    if elapsed >= 15.0:
                        rr = self.get_respiratory_rate()
                        if rr:
                            self.current_rr = rr
                    
                    if elapsed >= 10.0 and self.bp_available:
                        sbp, dbp = self.calculate_blood_pressure()
                        if sbp and dbp:
                            self.current_sbp = sbp
                            self.current_dbp = dbp

                remaining = self.measurement_duration - elapsed
                if remaining > 0:
                    print(f"Measuring vitals... {remaining:.0f}s")
                else:
                    break

            time.sleep(0.04)  # 25Hz sampling rate

        self.is_running = False
        print(f"✅ Vitals measurement complete - HR: {self.current_hr}, SpO2: {self.current_spo2}, RR: {self.current_rr}")

        # Send vitals data to backend (no demographics)
        vitals_data = {
            "heart_rate": self.current_hr,
            "spo2": self.current_spo2,
            "respiratory_rate": self.current_rr,
            "systolic_bp": self.current_sbp,  # CHANGED: Use actual BP
            "diastolic_bp": self.current_dbp,  # CHANGED: Use actual BP
            "timestamp": time.time(),
            "measurement_complete": True
        }
        self.send_vitals_async(vitals_data)
        print("📤 Basic vitals data sent to backend")

        print("🚀 Attempting to send vitals completion signal...")
        completion_success = self.send_vitals_completion_signal(success=True)
        print(f"🎯 Vitals completion signal result: {completion_success}")

        return True

    def send_vitals_completion_signal(self, success=True, reason=None):
        """Send vitals measurement completion signal to frontend"""
        try:
            print(f"🔄 Attempting to send vitals completion signal: success={success}")
            
            if hasattr(self, 'sio') and self.sio:
                print(f"📡 WebSocket object exists, connected: {self.sio.connected}")
                
                if self.sio.connected:
                    completion_data = {
                        'type': 'vitals_complete',
                        'success': success,
                        'vitals': {
                            'hr': self.current_hr,
                            'spo2': self.current_spo2,
                            'rr': self.current_rr,
                            'dbp': self.current_dbp,
                            'sbp': self.current_sbp,
                        }
                    }
                    if reason:
                        completion_data['reason'] = reason
                    
                    print(f"📤 Sending completion data: {completion_data}")
                    self.latest_doctor_message = completion_data
                    print("✅ Vitals completion signal stored for frontend polling")
                    return True
                else:
                    print("❌ Cannot send completion signal - WebSocket not connected")
                    return False
            else:
                print("❌ Cannot send completion signal - WebSocket object not available")
                return False
        except Exception as e:
            print(f"❌ Error sending vitals completion signal: {e}")
            return False

    def preprocess_signals_unified(self, red_data, ir_data, target_vital_sign):
        """Unified preprocessing that applies appropriate steps based on target vital sign"""
        try:
            # Step 1: Always apply detrending (beneficial for all vital signs)
            red_detrended = SignalProcessor.linear_regression_detrend(red_data)
            ir_detrended = SignalProcessor.linear_regression_detrend(ir_data) if ir_data is not None else None
            
            # Step 2: Apply vital-sign specific processing
            if target_vital_sign == "heart_rate":
                # HR-optimized pipeline: detrending + HR bandpass filter
                red_processed = SignalProcessor.bandpass_filter(red_detrended, 0.8, 3.5, self.sample_rate)
                ir_processed = SignalProcessor.bandpass_filter(ir_detrended, 0.8, 3.5, self.sample_rate) if ir_detrended is not None else None
                
                return {
                    'red_detrended': red_detrended,
                    'ir_detrended': ir_detrended,
                    'red_processed': red_processed,
                    'ir_processed': ir_processed,
                    'target': target_vital_sign
                }
                
            elif target_vital_sign == "respiratory_rate":
                # RR-optimized pipeline: research paper methodology
                # Apply bandpass filter for respiratory frequencies
                red_filtered = SignalProcessor.bandpass_filter(red_detrended, 0.1, 0.4, self.sample_rate, order=4)
                
                if red_filtered is None or len(red_filtered) < 10:
                    return None
                
                # Peak enhancement for respiratory signal
                enhanced_signal = SignalProcessor.peak_enhancement(red_filtered, rb=1024, l_lt=0)
                
                # Hampel filter for outlier removal
                cleaned_signal = SignalProcessor.hampel_filter(enhanced_signal, window_size=6, threshold=3)
                
                return {
                    'red_detrended': red_detrended,
                    'ir_detrended': ir_detrended,
                    'red_processed': cleaned_signal,
                    'filtered_signal': red_filtered,
                    'enhanced_signal': enhanced_signal,
                    'cleaned_signal': cleaned_signal,
                    'target': target_vital_sign
                }
                
            elif target_vital_sign == "spo2":
                # SpO2-optimized pipeline: just detrending (works with raw amplitude ratios)
                return {
                    'red_detrended': red_detrended,
                    'ir_detrended': ir_detrended,
                    'red_processed': red_detrended,
                    'ir_processed': ir_detrended,
                    'target': target_vital_sign
                }
                
            else:
                raise ValueError(f"Unknown target vital sign: {target_vital_sign}")
                
        except Exception as e:
            print(f"❌ Unified preprocessing error for {target_vital_sign}: {e}")
            return None

    def calculate_heart_rate(self, red_data, ir_data):
        """Calculate heart rate using unified preprocessing"""
        if len(red_data) < 125:  # Need at least 5 seconds
            return None
            
        # Use unified preprocessing for heart rate
        processed_signals = self.preprocess_signals_unified(red_data, ir_data, "heart_rate")
        
        if processed_signals is None:
            return None
        
        try:
            red_hr_filtered = processed_signals['red_processed']
            
            # Adaptive peak detection
            peak_threshold = np.mean(red_hr_filtered) + 0.6 * np.std(red_hr_filtered)
            min_distance = int(self.sample_rate * 0.4)  # Minimum 400ms between peaks
            
            peaks, _ = find_peaks(red_hr_filtered, height=peak_threshold, distance=min_distance)
            
            if len(peaks) < 3:
                return None
                
            # Calculate heart rate
            peak_intervals = np.diff(peaks) / self.sample_rate
            avg_interval = np.mean(peak_intervals)
            heart_rate = 60 / avg_interval
            
            # Validate heart rate
            if 45 <= heart_rate <= 200:
                self.recent_hr_peaks.append(int(heart_rate))
                if len(self.recent_hr_peaks) >= 3:
                    return int(np.mean(list(self.recent_hr_peaks)[-10:]))
                return int(heart_rate)
            
        except Exception as e:
            print(f"❌ Heart rate calculation error: {e}")
            return None

    def calculate_spo2(self, red_data, ir_data):
        """Calculate SpO2 using unified preprocessing"""
        if len(red_data) < 50 or len(ir_data) < 50:
            return None
        
        # Use unified preprocessing for SpO2
        processed_signals = self.preprocess_signals_unified(red_data, ir_data, "spo2")
        
        if processed_signals is None:
            return None
        
        try:
            red_detrended = processed_signals['red_detrended']
            ir_detrended = processed_signals['ir_detrended']
            
            # Calculate AC and DC components
            red_ac = np.std(red_detrended)
            red_dc = np.mean(red_data)
            ir_ac = np.std(ir_detrended)
            ir_dc = np.mean(ir_data)
            
            if red_dc < 100 or ir_dc < 100 or red_ac < 5 or ir_ac < 5:
                return None
            
            red_ratio = red_ac / red_dc
            ir_ratio = ir_ac / ir_dc
            
            if ir_ratio == 0:
                return None
                
            R = red_ratio / ir_ratio
            
            if 0.3 <= R <= 3.5:
                spo2 = 110 - 25 * R
                spo2 = max(80, min(100, int(spo2)))
                return spo2
            
        except Exception as e:
            print(f"❌ SpO2 calculation error: {e}")
            return None

    def calculate_respiratory_rate_hrv(self, red_data):
        """Calculate respiratory rate using HRV with CARDIAC preprocessing - ADVANCED METHOD"""
        if len(red_data) < 300:
            return None
        
        print(f"🔍 RR HRV: Starting HRV calculation with {len(red_data)} data points")
        
        # Use CARDIAC preprocessing to detect R-peaks
        cardiac_data = self.preprocess_signals_unified(red_data, None, "heart_rate")
        
        if cardiac_data is None:
            return None
        
        # Get the CARDIAC-filtered signal (0.8-3.5 Hz)
        processed_signal = cardiac_data['red_processed']
        print(f"🔍 RR HRV: Cardiac processed signal length: {len(processed_signal)}")
        print(f"🔍 RR HRV: Signal range: {np.min(processed_signal):.2f} to {np.max(processed_signal):.2f}")
        
        # Use scipy's find_peaks with cardiac parameters
        peak_threshold = np.mean(processed_signal) + 0.6 * np.std(processed_signal)
        min_distance = int(self.sample_rate * 0.4)  # 400ms minimum between beats
        
        r_peaks, _ = find_peaks(processed_signal, height=peak_threshold, distance=min_distance)
        
        print(f"🔍 RR HRV: Detected {len(r_peaks)} cardiac R-peaks")
        
        if len(r_peaks) < 10:
            print("❌ RR HRV: Not enough R-peaks for HRV analysis")
            return None
        
        # Calculate R-R intervals (time between HEART BEATS)
        rr_intervals = np.diff(r_peaks) / self.sample_rate
        print(f"🔍 RR HRV: R-R intervals: {rr_intervals}")
        print(f"🔍 RR HRV: Mean R-R interval: {np.mean(rr_intervals):.3f}s")
        print(f"🔍 RR HRV: Heart rate from R-R: {60/np.mean(rr_intervals):.1f} BPM")
        
        # Remove false peaks using paper's 30% threshold
        mean_rr = np.mean(rr_intervals)
        min_rr_threshold = 0.3 * mean_rr
        
        valid_rr_intervals = rr_intervals[rr_intervals >= min_rr_threshold]
        print(f"🔍 RR HRV: Valid R-R intervals after 30% filtering: {len(valid_rr_intervals)}")
        print(f"🔍 RR HRV: Valid intervals: {valid_rr_intervals}")
        
        if len(valid_rr_intervals) < 8:
            print("❌ RR HRV: Not enough valid R-R intervals")
            return None
        
        # Apply Welch's method to R-R intervals (HRV analysis)
        respiratory_rate = SignalProcessor.welch_respiratory_rate_from_hrv(valid_rr_intervals)
        
        if respiratory_rate is not None:
            print(f"✅ RR HRV: Final result: {respiratory_rate} breaths/min")
            return respiratory_rate
        else:
            print("❌ RR HRV: Welch HRV method returned None")
            return None

    def get_heart_rate(self):
        """Calculate heart rate using unified preprocessing from session data"""
        red_data, ir_data, time_data = self.get_finger_session_data()
        if red_data is None or len(red_data) < 125:  # Need at least 5 seconds
            return None
            
        # Calculate heart rate using the robust method
        hr = self.calculate_heart_rate(red_data, ir_data)
        return hr

    def get_spo2(self):
        """Calculate SpO2 using unified preprocessing from session data"""
        red_data, ir_data, time_data = self.get_finger_session_data()
        if red_data is None or ir_data is None or len(red_data) < 50:
            return None
        
        # Calculate SpO2 using the robust method
        spo2 = self.calculate_spo2(red_data, ir_data)
        return spo2

    def get_respiratory_rate(self):
        """Calculate respiratory rate using HRV method from session data"""
        red_data, ir_data, time_data = self.get_finger_session_data()
        if red_data is None or len(red_data) < 300:  # Need more data for HRV
            return None
            
        # Use the advanced HRV method for respiratory rate
        rr = self.calculate_respiratory_rate_hrv(red_data)
        
        if rr is not None:
            self.recent_rr_peaks.append(rr)
            if len(self.recent_rr_peaks) >= 2:
                return int(np.mean(list(self.recent_rr_peaks)[-3:]))
            return rr
        return None

    def read_temperature(self):
        """Read temperature from MLX90614 sensor"""
        try:
            object_temp = self.mlx90614_sensor.object_temperature
            
            # Use object temperature as body temperature
            body_temp_c = object_temp
            body_temp_f = (body_temp_c * 9/5) + 32
            
            if 30.0 <= body_temp_c <= 45.0:  # Reasonable temperature range
                self.current_temp = round(body_temp_f, 1)
                
                # Send temperature data to backend
                temp_data = {
                    "temperature": self.current_temp,
                    "timestamp": time.time(),
                    "measurement_complete": True
                }
                self.send_temperature_async(temp_data)
                print("📤 Temperature data sent to backend")
                
                print("🚀 Sending temperature completion signal...")
                self.send_temperature_completion_signal(success=True)
                
                return body_temp_f
            else:
                print(f"❌ Temperature out of range: {body_temp_c}°C")
                self.send_temperature_completion_signal(success=False, reason="out_of_range")
                return None
                
        except Exception as e:
            print(f"❌ Temperature reading error: {e}")
            self.send_temperature_completion_signal(success=False, reason="sensor_error")
            return None

    def send_temperature_completion_signal(self, success=True, reason=None):
        """Send temperature measurement completion signal to frontend"""
        try:
            print(f"🌡️ Sending temperature completion signal: success={success}")
            
            completion_data = {
                'type': 'temperature_complete',
                'success': success,
                'temperature': self.current_temp,
                'message': f'Temperature measurement {"complete" if success else "failed"}: {self.current_temp}°F' if success else f'Temperature measurement failed: {reason}'
            }
            
            if reason:
                completion_data['reason'] = reason
            
            # Store for frontend polling (same as vitals)
            self.latest_doctor_message = completion_data
            print("✅ Temperature completion signal stored for frontend polling")
            return True
            
        except Exception as e:
            print(f"❌ Error sending temperature completion signal: {e}")
            return False

    def capture_real_image(self):
        """Enhanced image capture with validation"""
        try:
            print("📷 Capturing image with USB camera...")
            
            current_camera = self.get_current_camera()
            if not current_camera or not current_camera.isOpened():
                raise Exception("Camera not available")
            
            # Capture with validation
            success_count = 0
            best_frame = None
            
            # Try multiple captures to get the best frame
            for attempt in range(10):
                ret, frame = current_camera.read()
                if ret and frame is not None:
                    # Validate frame
                    if (frame.shape[0] > 100 and frame.shape[1] > 100 and 
                        len(frame.shape) == 3 and frame.shape[2] == 3):
                        best_frame = frame
                        success_count += 1
                        if success_count >= 2:  # Got 2 good frames
                            break
                time.sleep(0.05)  # Small delay between captures
            
            if best_frame is None:
                raise Exception("Failed to capture valid frame after multiple attempts")
            
            print(f"📸 Valid frame captured: {best_frame.shape}")
            
            # Convert BGR to RGB (OpenCV uses BGR by default)
            frame_rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image with validation
            img = Image.fromarray(frame_rgb)
            
            # Validate PIL image
            if img.size[0] == 0 or img.size[1] == 0:
                raise Exception("Invalid image dimensions")
            
            print(f"📸 PIL Image created successfully: {img.size}, mode: {img.mode}")
            return img
            
        except Exception as e:
            print(f"❌ USB camera capture failed: {e}")
            raise Exception(f"Camera capture failed: {e}")
            
    def run_temperature_measurement(self):
        """Run temperature measurement and return success status"""
        try:
            temp_reading = self.read_temperature()
            if temp_reading:
                self.current_temp = temp_reading
                print(f"✅ Temperature measured: {self.current_temp:.1f}°F")
                return True
            else:
                print("❌ Temperature measurement failed - no valid reading")
                return False
        except Exception as e:
            print(f"❌ Temperature measurement error: {e}")
            return False
            
    def analyze_image_with_claude(self, img):
        """Robust Claude image analysis with comprehensive error handling"""
        medical_prompt = """You are a medical assistant specialized in clinical visual examination. Analyze this medical image and provide a structured report.

    Please provide:

    1. GENERAL DESCRIPTION
    - What you observe in the image
    - Body area/location if identifiable

    2. VISUAL FINDINGS
    - Shape, size, color, borders
    - Surface texture and characteristics
    - Number and distribution of any abnormalities

    3. CLINICAL ASSESSMENT
    - Potential conditions or findings
    - Recommendations for further evaluation
    - Any urgent concerns

    Keep the response concise and medically relevant."""

        try:
            print("🔄 Preparing image for Claude...")
            
            # Comprehensive image preparation with validation
            # Ensure image is in correct format
            if img.mode not in ['RGB', 'RGBA']:
                print(f"Converting image from {img.mode} to RGB")
                img = img.convert('RGB')
            
            # Resize if too large (Claude has size limits)
            max_size = 1024
            if max(img.size) > max_size:
                print(f"Resizing image from {img.size}")
                ratio = max_size / max(img.size)
                new_size = (int(img.width * ratio), int(img.height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                print(f"Resized to {img.size}")
            
            # Convert to bytes with error handling
            img_byte_arr = io.BytesIO()
            try:
                # Save as JPEG with high quality
                img.save(img_byte_arr, format='JPEG', quality=95, optimize=True)
                img_byte_arr.seek(0)
                image_data = img_byte_arr.getvalue()
                print(f"✅ Image encoded: {len(image_data)} bytes")
            except Exception as e:
                raise Exception(f"Image encoding failed: {e}")
            
            # Validate image data
            if len(image_data) == 0:
                raise Exception("Image data is empty")
            
            if len(image_data) > 20 * 1024 * 1024:  # 20MB limit
                raise Exception(f"Image too large: {len(image_data)} bytes")
            
            # Encode to base64
            try:
                image_b64 = base64.b64encode(image_data).decode('utf-8')
                print(f"✅ Base64 encoded: {len(image_b64)} characters")
            except Exception as e:
                raise Exception(f"Base64 encoding failed: {e}")
            
            # Robust Claude API call with timeout and retries
            print("🤖 Sending to Claude API...")
            
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    message = claude_client.messages.create(
                        model="claude-3-5-sonnet-20241022",
                        max_tokens=1500,
                        temperature=0.1,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/jpeg",
                                            "data": image_b64
                                        }
                                    },
                                    {
                                        "type": "text",
                                        "text": medical_prompt
                                    }
                                ]
                            }
                        ]
                    )
                    
                    # Extract response
                    if hasattr(message, 'content') and len(message.content) > 0:
                        analysis_result = message.content[0].text
                        print(f"✅ Claude analysis successful: {len(analysis_result)} characters")
                        return analysis_result
                    else:
                        raise Exception("Empty response from Claude")
                        
                except Exception as e:
                    print(f"❌ Claude API attempt {attempt + 1} failed: {e}")
                    if attempt == max_retries - 1:
                        raise Exception(f"Claude API failed after {max_retries} attempts: {e}")
                    time.sleep(1)  # Brief pause before retry
            
        except Exception as e:
            print(f"❌ Image analysis error: {e}")
            # Return a basic analysis instead of failing completely
            return f"Image analysis encountered an error: {str(e)}. Image was captured successfully with dimensions {img.size if 'img' in locals() else 'unknown'}. Please try again or consult with healthcare provider."

    def setup_websocket(self):
        """Setup WebSocket connection for backend communication"""
        try:
            self.sio = socketio.Client()
            
            @self.sio.event
            def connect():
                print("🔌 Connected to backend")
                
                # Register Pi client
                registration_data = {
                    'pi_id': f'pi_client_{LOCAL_IP}',
                    'ip_address': LOCAL_IP,
                    'auto_start': False
                }
                self.sio.emit('register_pi', registration_data)
            
            @self.sio.event
            def disconnect():
                print("🔌 Disconnected from backend")
            
            @self.sio.on('doctor_message')
            def on_doctor_message(data):
                print(f"📨 Received message: {data.get('type', 'unknown')}")
                # Store the message for the React frontend to fetch
                self.latest_doctor_message = data
                
                if data.get('type') == 'doctor_question':
                    print("🎤 Question received - React frontend will start speech recognition")
            
            @self.sio.on('measurement_ack')
            def on_measurement_ack(data):
                print(f"✅ Measurement acknowledged: {data.get('type', 'unknown')}")
            
            self.sio.connect(f'http://{SERVER_IP}:5000')
            return True
            
        except Exception as e:
            print(f"❌ WebSocket setup failed: {e}")
            return False

    def send_patient_response_to_doctor(self, response_text):
        """Send patient response via WebSocket"""
        try:
            if hasattr(self, 'sio') and self.sio.connected:
                self.sio.emit('patient_response', {'response': response_text})
                print("✅ Patient response sent")
                return True
            else:
                print("❌ Not connected to backend")
                return False
        except Exception as e:
            print(f"❌ Error sending patient response: {e}")
            return False

    def stop_measurement(self):
        """Stop current measurement"""
        self.is_running = False

    def send_vitals_async(self, vitals_data):
        """Send vitals data to backend"""
        def send_data():
            try:
                headers = {'Content-Type': 'application/json'}
                # Include completion flag in vitals data
                vitals_data['measurement_status'] = 'completed'
                vitals_data['source'] = 'pi_vitals_sensor'
                
                print(f"📤 Sending vitals data to backend: {vitals_data}")
                response = requests.post(VITALS_API_URL, json=vitals_data, headers=headers, timeout=15)
                if response.status_code == 200:
                    print("✅ Vitals data sent successfully to backend")
                    response_data = response.json()
                    print(f"📥 Backend response: {response_data}")
                else:
                    print(f"⚠️ Vitals server error: {response.status_code} - {response.text}")
            except Exception as e:
                print(f"❌ Vitals network error: {e}")

        threading.Thread(target=send_data, daemon=True).start()

    def send_temperature_async(self, temp_data):
        """Send temperature data to backend"""
        def send_data():
            try:
                headers = {'Content-Type': 'application/json'}
                response = requests.post(TEMPERATURE_API_URL, json=temp_data, headers=headers, timeout=15)
                if response.status_code == 200:
                    print("✅ Temperature data sent successfully")
                else:
                    print(f"⚠️ Temperature server error: {response.status_code}")
            except Exception as e:
                print(f"❌ Temperature network error: {e}")

        threading.Thread(target=send_data, daemon=True).start()

    def send_vision_analysis_async(self, analysis_data):
        """Send vision analysis to backend"""
        def send_data():
            try:
                headers = {'Content-Type': 'application/json'}
                response = requests.post(VISION_API_URL, json=analysis_data, headers=headers, timeout=15)
                if response.status_code == 200:
                    print("✅ Vision analysis sent successfully")
                else:
                    print(f"⚠️ Vision server error: {response.status_code}")
            except Exception as e:
                print(f"❌ Vision network error: {e}")

        threading.Thread(target=send_data, daemon=True).start()

    def init_speech_recognition(self):
        """Initialize speech recognition components with manual recording"""
        print("🎤 Initializing manual speech recognition...")
        try:
            self.speech_recognizer = sr.Recognizer()
            self.microphone = sr.Microphone(device_index=MIC_DEVICE_INDEX)
            
            # Conservative audio parameters to prevent memory issues
            self.audio_format = pyaudio.paInt16
            self.channels = 1
            self.rate = 44100  # Standard rate most mics support
            self.chunk_size = 1024  # Standard chunk size
            
            # Recording state with thread safety
            self.audio_frames = []
            self.audio_lock = threading.Lock()  # ADD thread safety
            self.pyaudio_instance = None
            self.audio_stream = None
            
            # Initialize PyAudio with error handling
            try:
                self.pyaudio_instance = pyaudio.PyAudio()
            except Exception as e:
                print(f"❌ PyAudio initialization failed: {e}")
                raise
            
            # Calibrate once for noise
            with self.microphone as source:
                self.speech_recognizer.adjust_for_ambient_noise(source, duration=1)
            
            print("✅ Manual speech recognition initialized with safe parameters")
        except Exception as e:
            print(f"❌ Speech recognition initialization failed: {e}")
            self.speech_recognizer = None
            self.microphone = None

    def start_speech_recognition(self):
        """Start manual audio recording with memory safety"""
        print("🎤 Starting safe manual recording...")
        
        if not self.speech_recognizer or not self.pyaudio_instance:
            print("❌ Speech recognition not available")
            return False
        
        if self.is_listening:
            print("⚠️ Already listening")
            return True
        
        try:
            # Reset audio frames with thread safety
            with self.audio_lock:
                self.audio_frames = []
            self.is_listening = True
            
            # More robust stream creation with error handling
            stream_params = {
                'format': self.audio_format,
                'channels': self.channels,
                'rate': self.rate,
                'input': True,
                'input_device_index': MIC_DEVICE_INDEX,
                'frames_per_buffer': self.chunk_size,
                'start': False  # Don't auto-start to prevent race conditions
            }
            
            self.audio_stream = self.pyaudio_instance.open(**stream_params)
            
            if not self.audio_stream:
                raise Exception("Failed to create audio stream")
            
            # Start the stream manually after creation
            self.audio_stream.start_stream()
            print("🎤 Audio stream opened and started safely")
            
            # Start recording thread with daemon=True for cleanup
            self.speech_thread = threading.Thread(
                target=self._safe_recording_worker, 
                daemon=True,
                name="SafeAudioRecorder"
            )
            self.speech_thread.start()
            
            print("✅ Safe manual recording started")
            return True
            
        except Exception as e:
            print(f"❌ Failed to start safe recording: {e}")
            self.is_listening = False
            self._cleanup_audio_stream()
            return False

    def _safe_recording_worker(self):
        """Memory-safe recording worker with proper error handling"""
        print("🎤 Safe recording worker started...")
        
        chunk_count = 0
        max_chunks = 30000  # Limit to prevent runaway memory usage (~15 minutes at 16kHz)
        
        try:
            while self.is_listening and self.audio_stream and chunk_count < max_chunks:
                try:
                    # Use non-blocking read with timeout
                    if self.audio_stream.get_read_available() >= self.chunk_size:
                        audio_chunk = self.audio_stream.read(
                            self.chunk_size, 
                            exception_on_overflow=False
                        )
                        
                        # Thread-safe append with validation
                        if audio_chunk and len(audio_chunk) == self.chunk_size * 2:  # 2 bytes per sample
                            with self.audio_lock:
                                self.audio_frames.append(audio_chunk)
                            chunk_count += 1
                            
                            # Progress indicator every 2 seconds
                            if chunk_count % (self.rate // self.chunk_size * 2) == 0:
                                duration = chunk_count * self.chunk_size / self.rate
                                print(f"🎤 Recording... {duration:.1f}s ({chunk_count} chunks)")
                        else:
                            print(f"⚠️ Invalid chunk size: {len(audio_chunk) if audio_chunk else 0}")
                    else:
                        # No data available, small sleep to prevent busy waiting
                        time.sleep(0.001)
                        
                except OSError as e:
                    if "Input overflowed" in str(e):
                        print("⚠️ Audio input buffer overflow - continuing...")
                        continue
                    else:
                        print(f"❌ Recording OSError: {e}")
                        break
                except Exception as e:
                    print(f"❌ Recording chunk error: {e}")
                    break
                    
        except Exception as e:
            print(f"❌ Recording worker error: {e}")
        finally:
            print(f"🎤 Safe recording worker finished ({chunk_count} chunks)")

    def stop_speech_recognition(self):
        """Stop recording with proper cleanup and memory safety"""
        print("🛑 Stopping safe recording...")
        
        if not self.is_listening:
            print("🛑 Not currently recording")
            return ""
        
        # Stop recording flag first
        self.is_listening = False
        
        # Proper stream cleanup
        self._cleanup_audio_stream()
        
        # Wait for recording thread with timeout
        if self.speech_thread and self.speech_thread.is_alive():
            print("🛑 Waiting for recording thread...")
            self.speech_thread.join(timeout=5)  # 5 second timeout
            if self.speech_thread.is_alive():
                print("⚠️ Recording thread didn't finish cleanly")
        
        # Thread-safe access to audio frames
        with self.audio_lock:
            audio_frames_copy = self.audio_frames.copy()
            frame_count = len(audio_frames_copy)
        
        if not audio_frames_copy:
            print("❌ No audio data recorded")
            return ""
        
        duration = frame_count * self.chunk_size / self.rate
        print(f"🛑 Processing {frame_count} chunks ({duration:.1f}s)")
        
        try:
            # Create WAV file with proper parameters
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_wav:
                temp_wav_path = temp_wav.name
            
            # Write WAV file with validation
            try:
                with wave.open(temp_wav_path, 'wb') as wav_file:
                    wav_file.setnchannels(self.channels)
                    wav_file.setsampwidth(2)  # 16-bit = 2 bytes
                    wav_file.setframerate(self.rate)
                    
                    # Write frames safely
                    audio_data = b''.join(audio_frames_copy)
                    wav_file.writeframes(audio_data)
                    
                print(f"🛑 WAV file created: {temp_wav_path} ({len(audio_data)} bytes)")
            except Exception as e:
                print(f"❌ WAV creation error: {e}")
                return ""
            
            # Load and transcribe
            try:
                with sr.AudioFile(temp_wav_path) as audio_file:
                    audio_data = self.speech_recognizer.record(audio_file)
                    print("🛑 Audio loaded for transcription")
                
                # Clean up temp file immediately
                try:
                    os.unlink(temp_wav_path)
                except:
                    pass
                
                # Transcribe with timeout
                print("🛑 Transcribing...")
                transcript = self.speech_recognizer.recognize_google(
                    audio_data, 
                    language='en-US'
                )
                print(f"✅ Transcription: '{transcript}'")
                return transcript.strip()
                
            except sr.UnknownValueError:
                print("❌ Could not understand audio")
                return ""
            except sr.RequestError as e:
                print(f"❌ Google Speech API error: {e}")
                return ""
            except Exception as e:
                print(f"❌ Transcription error: {e}")
                return ""
                
        finally:
            # Clear frames with thread safety
            with self.audio_lock:
                self.audio_frames = []

    def _cleanup_audio_stream(self):
        """Safely cleanup audio stream"""
        try:
            if self.audio_stream:
                if self.audio_stream.is_active():
                    self.audio_stream.stop_stream()
                self.audio_stream.close()
                self.audio_stream = None
                print("🧹 Audio stream cleaned up")
        except Exception as e:
            print(f"⚠️ Stream cleanup error: {e}")

    def cleanup_speech_resources(self):
        """Clean up all speech resources safely"""
        try:
            # Stop any active recording
            self.is_listening = False
            
            # Clean up stream
            self._cleanup_audio_stream()
            
            # Clean up PyAudio
            if hasattr(self, 'pyaudio_instance') and self.pyaudio_instance:
                self.pyaudio_instance.terminate()
                self.pyaudio_instance = None
            
            # Clear frames
            if hasattr(self, 'audio_lock'):
                with self.audio_lock:
                    self.audio_frames = []
            
            print("🧹 All speech resources cleaned up safely")
        except Exception as e:
            print(f"⚠️ Error cleaning up speech resources: {e}")

    def send_speech_response_to_doctor(self, transcript):
        """Send speech transcript via WebSocket"""
        try:
            if hasattr(self, 'sio') and self.sio.connected and transcript.strip():
                self.sio.emit('patient_response', {'response': transcript})
                print("✅ Speech response sent")
                return True
            else:
                print("❌ Cannot send speech response - not connected or empty transcript")
                return False
        except Exception as e:
            print(f"❌ Error sending speech response: {e}")
            return False

class AudioLevelDetector:
    """Enhanced audio recorder with better chunk handling"""
    
    def __init__(self, threshold=500, silence_duration=5.0):
        self.threshold = threshold
        self.silence_duration = silence_duration
        self.is_monitoring = False
        self.has_started_speaking = False
        
        # Enhanced recording state
        self.audio_frames = []
        self.all_recorded_audio = []  # Store actual AudioData objects
        print(f"🔊 Enhanced AudioDetector created")
        
    def start_monitoring(self):
        """Start recording"""
        print("🔊 Starting enhanced recording mode")
        self.is_monitoring = True
        self.has_started_speaking = False
        self.audio_frames = []
        self.all_recorded_audio = []
        
    def update_level(self, audio_data):
        """Store audio data"""
        if self.is_monitoring:
            self.audio_frames.append(audio_data.copy())
            if not self.has_started_speaking:
                self.has_started_speaking = True
                print(f"🗣️ Recording audio data...")
            return True, False
        return False, False
        
    def stop_monitoring(self):
        """Stop recording"""
        print("🔊 Stopping enhanced recording")
        self.is_monitoring = False
        
    def get_recorded_audio(self):
        """Get all recorded audio as one array (fallback method)"""
        if not self.audio_frames:
            return None
        return np.concatenate(self.audio_frames)

# =============================================================================
# FLASK API SERVER
# =============================================================================

app = Flask(__name__)
CORS(app)

# Global sensor suite instance
sensor_suite = None

@app.route('/')
def serve_react():
    return send_from_directory('build', 'index.html')

@app.route('/static/<path:filename>')  
def serve_static(filename):
    return send_from_directory('build/static', filename)

@app.route('/api/start-vitals', methods=['POST'])
def start_vitals():
    threading.Thread(target=sensor_suite.run_vitals_measurement, daemon=True).start()
    return jsonify({"status": "vitals measurement started"})

@app.route('/api/vitals', methods=['GET'])
def get_vitals():
    vitals_data = {
        "hr": int(sensor_suite.current_hr) if sensor_suite.current_hr else 0,
        "spo2": int(sensor_suite.current_spo2) if sensor_suite.current_spo2 else 0,
        "rr": int(sensor_suite.current_rr) if sensor_suite.current_rr else 0,
        "bp": f"{sensor_suite.current_sbp}/{sensor_suite.current_dbp}",
        "temp": float(sensor_suite.current_temp) if sensor_suite.current_temp else 0.0,
        "measurement_active": bool(sensor_suite.is_running) if sensor_suite else False,
        "timestamp": float(time.time())
    }
    print(f"🌐 API: Returning vitals: {vitals_data}")
    return jsonify(vitals_data)

@app.route('/api/start-temperature', methods=['POST'])
def start_temperature():
    success = sensor_suite.run_temperature_measurement()
    return jsonify({"success": success, "temperature": sensor_suite.current_temp})

@app.route('/api/capture-image', methods=['POST'])
def capture_image():
    data = request.json
    camera_mode = data.get('camera_mode', 'general')
    
    sensor_suite.set_camera_mode(camera_mode)
    img = sensor_suite.capture_real_image()
    analysis = sensor_suite.analyze_image_with_claude(img)
    
    analysis_data = {
        "analysis": analysis,
        "examination_type": camera_mode
    }
    sensor_suite.send_vision_analysis_async(analysis_data)
    
    return jsonify({"analysis": analysis})

@app.route('/api/doctor-message', methods=['GET'])
def get_doctor_message():
    """Get latest message from backend"""
    try:
        if hasattr(sensor_suite, 'latest_doctor_message') and sensor_suite.latest_doctor_message:
            message = sensor_suite.latest_doctor_message
            sensor_suite.latest_doctor_message = None  # Clear after reading
            print(f"🌐 API: Returning message: {message.get('type', 'unknown')}")
            return jsonify(message)
        else:
            return jsonify(None)
    except Exception as e:
        print(f"❌ Error in message API: {e}")
        return jsonify(None)

@app.route('/api/send-response', methods=['POST'])
def send_patient_response():
    """Send patient response to backend"""
    data = request.json
    response_text = data.get('response', '')
    
    if response_text:
        success = sensor_suite.send_patient_response_to_doctor(response_text)
        return jsonify({"success": success})
    else:
        return jsonify({"success": False, "error": "No response text provided"})

@app.route('/api/debug/trigger-vitals-complete', methods=['POST'])
def debug_trigger_vitals_complete():
    """Debug endpoint to manually trigger vitals completion"""
    print("🐛 DEBUG: Manually triggering vitals completion signal")
    success = sensor_suite.send_vitals_completion_signal(success=True)
    return jsonify({"triggered": True, "success": success})

@app.route('/api/camera-stream/<camera_mode>')
def camera_stream(camera_mode):
    """Stream live camera feed as MJPEG"""
    def generate():
        sensor_suite.set_camera_mode(camera_mode)
        camera = sensor_suite.get_current_camera()
        
        if not camera or not camera.isOpened():
            # Return placeholder frame if camera not available
            return
        
        while True:
            try:
                ret, frame = camera.read()
                if ret and frame is not None:
                    # Resize for streaming (smaller = faster)
                    frame = cv2.resize(frame, (640, 480))
                    
                    # Encode as JPEG
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_bytes = buffer.tobytes()
                    
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    time.sleep(0.1)
            except Exception as e:
                print(f"Stream error: {e}")
                break
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start-speech', methods=['POST'])
def start_speech_recognition_route():
    """Start speech recognition with DEBUG"""
    print("🌐 DEBUG: /api/start-speech endpoint called")
    success = sensor_suite.start_speech_recognition()
    result = {
        "success": success, 
        "status": "listening" if success else "failed",
        "debug": f"speech_available={sensor_suite.speech_recognizer is not None}, mic_available={sensor_suite.microphone is not None}"
    }
    print(f"🌐 DEBUG: /api/start-speech returning: {result}")
    return jsonify(result)

@app.route('/api/stop-speech', methods=['POST'])
def stop_speech_recognition_route():
    """Stop speech recognition with DEBUG"""
    print("🌐 DEBUG: /api/stop-speech endpoint called")
    transcript = sensor_suite.stop_speech_recognition()
    print(f"🌐 DEBUG: Got transcript: '{transcript}'")
    
    result = {"success": False, "transcript": "", "status": "no_speech_detected"}
    
    if transcript:
        print("🌐 DEBUG: Transcript not empty - sending to backend")
        success = sensor_suite.send_speech_response_to_doctor(transcript)
        result = {
            "success": success, 
            "transcript": transcript,
            "status": "sent" if success else "failed",
            "debug": f"transcript_length={len(transcript)}, send_success={success}"
        }
    else:
        print("🌐 DEBUG: Transcript is empty")
        result["debug"] = "empty_transcript"
    
    print(f"🌐 DEBUG: /api/stop-speech returning: {result}")
    return jsonify(result)

@app.route('/api/speech-status', methods=['GET'])
def get_speech_status():
    """Get speech status with DEBUG"""
    result = {
        "is_listening": sensor_suite.is_listening,
        "speech_available": sensor_suite.speech_recognizer is not None,
        "has_started_speaking": sensor_suite.audio_detector.has_started_speaking,
        "debug_info": f"queue_size={sensor_suite.speech_queue.qsize()}, thread_alive={sensor_suite.speech_thread.is_alive() if sensor_suite.speech_thread else 'None'}"
    }
    return jsonify(result)

@app.route('/api/websocket-status', methods=['GET'])
def get_websocket_status():
    """Get WebSocket connection status"""
    status = {
        "connected": hasattr(sensor_suite, 'sio') and sensor_suite.sio and sensor_suite.sio.connected,
        "has_sio": hasattr(sensor_suite, 'sio'),
        "sio_exists": sensor_suite.sio is not None if hasattr(sensor_suite, 'sio') else False,
        "latest_message_type": sensor_suite.latest_doctor_message.get('type') if sensor_suite.latest_doctor_message else None
    }
    return jsonify(status)

@app.route('/api/start-consultation', methods=['POST', 'OPTIONS'])
def start_consultation():
    """Frontend calls this to start consultation with proper CORS handling"""
    
    # Handle CORS preflight request
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'ok'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS')
        return response
    
    try:
        if hasattr(sensor_suite, 'sio') and sensor_suite.sio and sensor_suite.sio.connected:
            # Tell backend to start consultation via WebSocket
            sensor_suite.sio.emit('start_consultation', {
                'trigger': 'frontend_request',
                'pi_id': f'pi_client_{LOCAL_IP}'
            })
            
            return jsonify({
                "success": True,
                "message": "Consultation start request sent to backend"
            })
        else:
            return jsonify({
                "success": False, 
                "message": "Not connected to backend"
            }), 500
            
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Error: {e}"
        }), 500

def main():
    """Main function to start the medical assistant with Flask API"""
    global sensor_suite
    
    print("🏥 Starting Medical Assistant with Flask API...")
    
    try:
        # Initialize sensor suite
        sensor_suite = EnhancedSensorSuite()
        print("✅ Sensors initialized")
        
        # WebSocket connection status
        if hasattr(sensor_suite, 'sio') and sensor_suite.sio.connected:
            print("✅ WebSocket connected to backend")
        else:
            print("⚠️ WebSocket connection failed - some features may not work")
        
        # Start Flask server
        print("🌐 Starting Flask server on port 5000...")
        app.run(host='0.0.0.0', port=5000, debug=False)
        
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Fatal error: {e}")
    finally:
        # Cleanup speech resources FIRST
        if 'sensor_suite' in globals() and hasattr(sensor_suite, 'cleanup_speech_resources'):
            try:
                sensor_suite.cleanup_speech_resources()
                print("🧹 Speech resources cleanup complete")
            except Exception as cleanup_error:
                print(f"⚠️ Error during speech cleanup: {cleanup_error}")
        
        # Cleanup WebSocket connection
        if 'sensor_suite' in globals() and hasattr(sensor_suite, 'sio'):
            try:
                sensor_suite.sio.disconnect()
                print("🔌 WebSocket disconnected")
            except Exception as ws_error:
                print(f"⚠️ Error disconnecting WebSocket: {ws_error}")
        
        print("🏥 Medical Assistant terminated")

if __name__ == "__main__":
    main()