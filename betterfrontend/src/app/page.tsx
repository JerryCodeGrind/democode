'use client';

import React, { useState, useEffect, useRef, useCallback, memo } from 'react';

interface VitalSigns {
  hr: number;
  spo2: number;
  rr: number;
  bp: string;
  temp: number;
}

interface DoctorMessage {
  type: string;
  content?: string;
  message?: string;
  analysis_prompt?: string;
  vignette_summary?: string;
  temperature?: number;
  success?: boolean;
  reason?: string;
}

interface SpeechStatus {
  is_listening: boolean;
  speech_available: boolean;
  has_started_speaking: boolean;
  last_transcript?: string;
  debug_info?: string;
}

type ViewType = 'dashboard' | 'waiting_for_doctor' | 'doctor_interaction' | 'measuring_vitals' | 'measuring_temperature' | 'capturing_image' | 'consultation_complete';
type CameraMode = 'general' | 'dermatoscope' | 'otoscope';

/** ===== Helper Functions ===== */
const BASE_URL = 'replace with lambda server ip';

async function fetchJSON<T = any>(input: RequestInfo, init?: RequestInit): Promise<T> {
  const url = typeof input === 'string' ? `${BASE_URL}${input}` : input;
  console.log(`🌐 Fetching: ${url}`);
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`${res.status} ${res.statusText}${text ? ` — ${text}` : ''}`);
  }
  const result = await res.json();
  console.log(`✅ Response from ${url}:`, result);
  return result;
}

const useInterval = (cb: () => void, delay: number | null) => {
  const saved = useRef(cb);
  useEffect(() => {
    saved.current = cb;
  }, [cb]);
  useEffect(() => {
    if (delay === null) return;
    const id = setInterval(() => saved.current(), delay);
    return () => clearInterval(id);
  }, [delay]);
};

/** ===== Helper Components ===== */
function VitalTile({
  label,
  value,
  unit,
  color,
}: {
  label: string;
  value: number | string;
  unit: string;
  color: string;
}) {
  return (
    <div className={`${color} border rounded-2xl p-6 text-center hover:shadow-lg transition-all duration-200`}>
      <h3 className="font-medium text-sm mb-2 text-black">{label}</h3>
      <p className="text-3xl font-light text-black mb-1">{value}</p>
      <p className="text-xs text-gray-500 font-light">{unit}</p>
    </div>
  );
}

/** ===== Main Component ===== */
export default function MedicalAssistant() {
  // Current state and flow
  const [currentView, setCurrentView] = useState<ViewType>('dashboard');
  const [status, setStatus] = useState('AI Medical Assistant Ready');
  const [isLoading, setIsLoading] = useState(false);

  // Doctor interaction
  const [doctorMessage, setDoctorMessage] = useState<DoctorMessage | null>(null);
  const [conversationHistory, setConversationHistory] = useState<string[]>([]);

  // Pi Speech Recognition Status
  const [piSpeechStatus, setPiSpeechStatus] = useState<SpeechStatus>({
    is_listening: false,
    speech_available: false,
    has_started_speaking: false
  });
  const [speechPolling, setSpeechPolling] = useState(false);
  const [debugLog, setDebugLog] = useState<string[]>([]);

  // Backend connection
  const [backendConnected, setBackendConnected] = useState(false);
  const [pollActive, setPollActive] = useState(true);

  // Current vitals data
  const [vitals, setVitals] = useState<VitalSigns>({
    hr: 0,
    spo2: 0,
    rr: 0,
    bp: '0/0',
    temp: 0,
  });

  // Camera and measurements
  const [cameraMode, setCameraMode] = useState<CameraMode>('general');
  const [imageAnalysis, setImageAnalysis] = useState('');
  const [temperatureReading, setTemperatureReading] = useState(0);

  // Refs
  const vitalsPollingRef = useRef<NodeJS.Timeout | null>(null);
  const vitalsInFlight = useRef(false);
  const msgInFlight = useRef(false);

  // Cleanup effect
  useEffect(() => {
    return () => {
      if (vitalsPollingRef.current) {
        clearInterval(vitalsPollingRef.current);
        vitalsPollingRef.current = null;
      }
    };
  }, []);

  // Debug helper
  const addDebugLog = (message: string) => {
    const timestamp = new Date().toLocaleTimeString();
    const logEntry = `[${timestamp}] ${message}`;
    console.log(logEntry);
    setDebugLog(prev => [...prev.slice(-10), logEntry]);
  };

  /** ===== Pi Speech Recognition Functions ===== */
  const startPiSpeechRecognition = async () => {
    addDebugLog("🎤 Frontend: Starting Pi speech recognition...");
    try {
      const result = await fetchJSON<{ success: boolean; debug?: string }>('/api/start-speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      
      addDebugLog(`🎤 Pi Response: ${JSON.stringify(result)}`);
      
      if (result.success) {
        setStatus('Speech recognition started on Pi - speak into device microphone');
        setSpeechPolling(true);
        addDebugLog("✅ Successfully started Pi speech recognition");
      } else {
        setStatus('Failed to start Pi speech recognition');
        addDebugLog("❌ Failed to start Pi speech recognition");
      }
    } catch (error) {
      const errorMsg = `Error starting Pi speech: ${error}`;
      setStatus(errorMsg);
      addDebugLog(`❌ ${errorMsg}`);
    }
  };

  const stopPiSpeechRecognition = async () => {
    addDebugLog("🛑 Frontend: Stopping Pi speech recognition...");
    try {
      const result = await fetchJSON<{ 
        success: boolean; 
        transcript: string; 
        status: string;
        debug?: string;
      }>('/api/stop-speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      
      addDebugLog(`🛑 Stop Response: ${JSON.stringify(result)}`);
      
      if (result.success && result.transcript) {
        setStatus(`Response sent: "${result.transcript}"`);
        setCurrentView('waiting_for_doctor');
        setSpeechPolling(false);
        addDebugLog(`✅ Speech stopped and sent: ${result.transcript}`);
      } else {
        setStatus('No speech detected or failed to send response');
        setSpeechPolling(false);
        addDebugLog("❌ No speech detected");
      }
    } catch (error) {
      const errorMsg = `Error stopping Pi speech: ${error}`;
      setStatus(errorMsg);
      addDebugLog(`❌ ${errorMsg}`);
      setSpeechPolling(false);
    }
  };

  // Poll Pi speech status
  useInterval(
    async () => {
      if (!speechPolling || !backendConnected) return;
      
      try {
        const status = await fetchJSON<SpeechStatus>('/api/speech-status');
        setPiSpeechStatus(status);
        
        if (status.has_started_speaking && status.is_listening) {
          setStatus('Speaking detected on Pi - continue talking...');
        } else if (status.is_listening) {
          setStatus('Pi listening - waiting for speech...');
        } else if (!status.is_listening && speechPolling) {
          addDebugLog("🔇 Pi stopped listening automatically");
          setSpeechPolling(false);
          setStatus('Speech completed - processing response...');
          setTimeout(() => setCurrentView('waiting_for_doctor'), 1000);
        }
      } catch (e) {
        addDebugLog(`❌ Speech status poll error: ${e}`);
      }
    },
    speechPolling ? 1000 : null
  );

  /** ===== Backend Connection ===== */
  const checkConnection = useCallback(async () => {
    try {
      const res = await fetch(`${BASE_URL}/api/vitals`, { cache: 'no-store' });
      const ok = res.ok;
      setBackendConnected(ok);
      if (!ok) {
        setStatus('Backend disconnected — start the Flask server on port 5000');
      }
    } catch {
      setBackendConnected(false);
      setStatus('Backend not available — start the Flask server on port 5000');
    }
  }, []);

  useEffect(() => {
    checkConnection();
    const id = setInterval(checkConnection, 10_000);
    return () => clearInterval(id);
  }, [checkConnection]);

  /** ===== Doctor Message Polling ===== */
  useInterval(
    async () => {
      if (!pollActive || !backendConnected || msgInFlight.current) return;
      
      msgInFlight.current = true;
      try {
        const data = await fetchJSON<DoctorMessage | null>('/api/doctor-message');
        if (data) {
          addDebugLog(`📨 Received doctor message: ${data.type}`);
          setDoctorMessage(data);
          handleDoctorMessage(data);
          
          if ((data.type === 'vitals_complete' || data.type === 'doctor_question') && vitalsPollingRef.current) {
            clearInterval(vitalsPollingRef.current);
            vitalsPollingRef.current = null;
            addDebugLog("🛑 Cleared vitals polling due to completion signal");
          }
        }
      } catch (e) {
        addDebugLog(`❌ Doctor message poll error: ${e}`);
      } finally {
        msgInFlight.current = false;
      }
    },
    pollActive && backendConnected ? 1000 : null
  );

  /** ===== Handle Different Doctor Message Types ===== */
  const handleDoctorMessage = (message: DoctorMessage) => {
    const messageType = message.type;
    addDebugLog(`🏥 Handling doctor message: ${messageType}`);
    
    switch (messageType) {
      case 'doctor_question':
        addDebugLog("❓ Doctor question received - switching to interaction view");
        setCurrentView('doctor_interaction');
        setStatus('AI Doctor is asking a question - click Start Recording to respond');
        break;
        
      case 'request_vitals':
        addDebugLog("💓 Vitals requested");
        setCurrentView('measuring_vitals');
        setStatus('AI Doctor requests vitals measurement');
        startVitalsReading();
        break;

      case 'vitals_complete':
        addDebugLog("✅ Vitals measurement completed");
        setStatus('Vitals measurement complete - processing results...');
        setTimeout(() => {
          setCurrentView('waiting_for_doctor');
          setStatus('Waiting for AI Doctor analysis...');
        }, 2000);
        break;
        
      case 'request_temperature':
        addDebugLog("🌡️ Temperature requested");
        setCurrentView('measuring_temperature');
        setStatus('AI Doctor requests temperature measurement - click the button when ready');
        break;

      case 'temperature_complete':
        addDebugLog("✅ Temperature measurement completed");
        setStatus(`Temperature measurement complete: ${message.temperature}°F - processing results...`);
        setTimeout(() => {
          setCurrentView('waiting_for_doctor');
          setStatus('Waiting for AI Doctor analysis...');
        }, 2000);
        break;
        
      case 'request_image':
      case 'request_dermatoscope':
      case 'request_otoscope':
        const mode = messageType === 'request_dermatoscope' ? 'dermatoscope' : 
                    messageType === 'request_otoscope' ? 'otoscope' : 'general';
        addDebugLog(`📷 Image requested: ${mode}`);
        setCameraMode(mode);
        setCurrentView('capturing_image');
        setStatus(`AI Doctor requests ${mode} image - click the button when ready`);
        break;
        
      case 'vignette_summary':
        addDebugLog("📄 Consultation complete");
        setCurrentView('consultation_complete');
        setStatus('Consultation complete - Medical summary provided');
        break;
        
      case 'system':
        addDebugLog(`💻 System message: ${message.message}`);
        setStatus(message.message || 'System message received');
        break;
        
      default:
        addDebugLog(`❓ Unknown message type: ${messageType}`);
    }
  };

  /** ===== Start Consultation Directly ===== */
  const startConsultation = async () => {
    addDebugLog("🩺 Starting consultation directly...");
    setIsLoading(true);
    setCurrentView('waiting_for_doctor');
    setStatus('Starting consultation with AI Doctor...');
    
    try {
        // ACTUALLY TRIGGER THE BACKEND TO START
        const response = await fetchJSON('/api/start-consultation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
        });
        
        if (response.success) {
            setStatus('Waiting for AI Doctor to begin consultation...');
            addDebugLog("✅ Consultation triggered successfully");
        } else {
            throw new Error(response.message || 'Failed to start consultation');
        }
    } catch (error) {
        setStatus('Error starting consultation');
        addDebugLog(`❌ Consultation startup error: ${error}`);
        setCurrentView('dashboard');
    } finally {
        setIsLoading(false);
    }
  };

  /** ===== API Actions ===== */
  const startVitalsReading = async () => {
    addDebugLog("💓 Starting vitals measurement...");
    setIsLoading(true);
    
    try {
      const res = await fetch(`${BASE_URL}/api/start-vitals`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      
      if (res.ok) {
        setStatus('Vitals measurement started — place finger on sensor');
        pollVitalsData();
        addDebugLog("✅ Vitals measurement started - waiting for finger detection");
      } else {
        setStatus('Failed to start vitals measurement');
        addDebugLog("❌ Failed to start vitals measurement");
      }
    } catch (error) {
      setStatus('Error starting vitals measurement');
      addDebugLog(`❌ Vitals measurement error: ${error}`);
    } finally {
      setIsLoading(false);
    }
  };

  const pollVitalsData = () => {
    if (vitalsPollingRef.current) {
      clearInterval(vitalsPollingRef.current);
    }
    
    vitalsPollingRef.current = setInterval(async () => {
      try {
        const data = await fetchJSON<VitalSigns>('/api/vitals');
        setVitals(data);
        
        const hasBasicVitals = data.hr > 0 && data.spo2 > 0;
        const hasAdvancedVitals = data.rr > 0 && data.bp !== "0/0";
        
        if (hasBasicVitals && hasAdvancedVitals) {
          setStatus('All vitals detected — completing measurement...');
          addDebugLog("📊 All vitals detected - measurement progressing");
        } else if (hasBasicVitals) {
          setStatus('Basic vitals measured — continuing for respiratory rate and blood pressure...');
        } else {
          setStatus('Measuring vitals — place finger on sensor...');
        }
      } catch (e) {
        addDebugLog(`❌ Vitals poll error: ${e}`);
      }
    }, 2000);

    setTimeout(() => {
      if (vitalsPollingRef.current) {
        clearInterval(vitalsPollingRef.current);
        vitalsPollingRef.current = null;
        addDebugLog("⏰ Vitals measurement timeout - stopped polling");
      }
    }, 60000);
  };

  /** ===== View Components ===== */
  const DashboardView = memo(function DashboardView() {
    return (
      <div className="text-center space-y-12">
        <div className="space-y-6">
          <h2 className="text-6xl font-light text-black tracking-wide">
            Welcome
          </h2>
          <div className="w-24 h-1 bg-gradient-to-r from-blue-500 to-purple-500 rounded-full mx-auto"></div>
        </div>

        <div className="space-y-4">
          <div className={`inline-flex items-center space-x-2 px-4 py-2 rounded-full text-sm font-medium ${
            backendConnected 
              ? 'bg-green-100 text-green-800' 
              : 'bg-red-100 text-red-800'
          }`}>
            <div className={`w-2 h-2 rounded-full ${
              backendConnected ? 'bg-green-500' : 'bg-red-500'
            }`}></div>
            <span>{backendConnected ? 'Backend Connected' : 'Backend Disconnected'}</span>
          </div>
        </div>

        <button
          onClick={startConsultation}
          disabled={isLoading || !backendConnected}
          className="bg-gradient-to-r from-blue-500 to-purple-500 text-white text-2xl font-medium px-20 py-8 rounded-full shadow-2xl hover:shadow-3xl transform hover:scale-110 transition-all duration-500 disabled:opacity-50"
        >
          {isLoading ? (
            <div className="flex items-center space-x-3">
              <div className="w-6 h-6 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
              <span>Starting...</span>
            </div>
          ) : (
            'Start Consultation'
          )}
        </button>

        <div className="bg-white/80 backdrop-blur-xl rounded-xl p-4 max-w-2xl mx-auto">
          <p className="text-gray-600 font-medium">{status}</p>
        </div>

        {debugLog.length > 0 && (
          <div className="max-w-2xl mx-auto">
            <details className="bg-gray-100 rounded-lg p-4">
              <summary className="cursor-pointer font-medium">Debug Log ({debugLog.length})</summary>
              <div className="mt-2 text-xs font-mono space-y-1 max-h-40 overflow-y-auto">
                {debugLog.map((log, i) => (
                  <div key={i} className="text-gray-600">{log}</div>
                ))}
              </div>
            </details>
          </div>
        )}
      </div>
    );
  });

  const WaitingForDoctorView = memo(function WaitingForDoctorView() {
    return (
      <div className="text-center space-y-8">
        <div className="space-y-4">
          <h2 className="text-4xl font-light text-black">AI Doctor Analyzing</h2>
          <p className="text-gray-600">Please wait while the AI Doctor processes your information...</p>
        </div>
        <div className="w-24 h-24 mx-auto border-4 border-purple-500/30 border-t-purple-500 rounded-full animate-spin" />
        <div className="bg-white/80 backdrop-blur-xl rounded-xl p-4 max-w-xl mx-auto">
          <p className="text-gray-600">{status}</p>
        </div>
      </div>
    );
  });

  const DoctorInteractionView = memo(function DoctorInteractionView() {
    if (!doctorMessage) return <div>Loading...</div>;

    return (
      <div className="max-w-2xl mx-auto space-y-8">
        <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-8 border border-gray-200/50">
          <h3 className="text-xl font-medium text-black mb-4 flex items-center">
            <span className="text-2xl mr-2">🩺</span>
            AI Doctor
          </h3>
          <p className="text-gray-700 leading-relaxed text-lg font-light">
            {doctorMessage.content || doctorMessage.message}
          </p>
        </div>

        <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-8 border border-gray-200/50">
          <h4 className="text-lg font-medium text-black mb-6">Your Response</h4>
          
          <div className="text-center space-y-6">
            <div className="space-y-4">
              {!piSpeechStatus.is_listening ? (
                <button
                  onClick={startPiSpeechRecognition}
                  className="bg-green-500 hover:bg-green-600 text-white font-bold py-6 px-12 rounded-full text-xl transition-all duration-200"
                >
                  🎤 Start Recording
                </button>
              ) : (
                <button
                  onClick={stopPiSpeechRecognition}
                  className="bg-red-500 hover:bg-red-600 text-white font-bold py-6 px-12 rounded-full text-xl transition-all duration-200"
                >
                  🛑 Stop & Send
                </button>
              )}
            </div>
            
            {piSpeechStatus.is_listening && (
              <div className="text-sm text-gray-500">
                <p>🔴 Recording in progress - speak clearly into the device microphone</p>
                <p>Click "Stop & Send" when you're finished speaking</p>
              </div>
            )}
          </div>
        </div>
      </div>
    );
  });

  const MeasuringVitalsView = memo(function MeasuringVitalsView() {
    return (
      <div className="space-y-8">
        <div className="text-center">
          <h2 className="text-4xl font-light text-black mb-8">Measuring Vitals</h2>
          <p className="text-gray-600">Please place your finger on the sensor...</p>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-6 max-w-4xl mx-auto">
          <VitalTile label="Heart Rate" value={vitals.hr} unit="BPM" color="bg-red-100 border-red-300" />
          <VitalTile label="SpO2" value={vitals.spo2} unit="%" color="bg-blue-100 border-blue-300" />
          <VitalTile label="Respiratory" value={vitals.rr} unit="/min" color="bg-green-100 border-green-300" />
          <VitalTile label="Blood Pressure" value={vitals.bp} unit="mmHg" color="bg-purple-100 border-purple-300" />
        </div>
        
        <div className="text-center">
          {vitals.hr > 0 && vitals.spo2 > 0 && vitals.rr > 0 && vitals.bp !== "0/0" ? (
            <div className="bg-green-100 text-green-800 px-4 py-2 rounded-full inline-block">
              ✅ All vitals measured - processing results...
            </div>
          ) : vitals.hr > 0 || vitals.spo2 > 0 ? (
            <div className="bg-green-100 text-green-800 px-4 py-2 rounded-full inline-block">
              ✅ Vitals detected - measurement in progress...
            </div>
          ) : (
            <div className="bg-yellow-100 text-yellow-800 px-4 py-2 rounded-full inline-block">
              ⏳ Waiting for sensor data...
            </div>
          )}
        </div>
        
        <div className="bg-white/80 backdrop-blur-xl rounded-xl p-4 max-w-xl mx-auto text-center">
          <p className="text-gray-600">{status}</p>
        </div>
      </div>
    );
  });

  const MeasuringTemperatureView = memo(function MeasuringTemperatureView() {
    const [measuring, setMeasuring] = useState(false);
    const [hasResult, setHasResult] = useState(false);

    const handleMeasureTemperature = async () => {
      addDebugLog("🌡️ User clicked measure temperature button");
      setMeasuring(true);
      setStatus('Measuring temperature - please hold still...');
      
      try {
        const result = await fetchJSON<{ success: boolean; temperature: number }>(`/api/start-temperature`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
        });
        
        addDebugLog(`🌐 Temperature API response: ${JSON.stringify(result)}`);
        
        if (result.success && result.temperature) {
          setTemperatureReading(result.temperature);
          setHasResult(true);
          setStatus(`Temperature measured: ${result.temperature}°F — waiting for next instruction...`);
          addDebugLog(`✅ Temperature measured: ${result.temperature}°F`);
          
          setTimeout(() => {
            setCurrentView('waiting_for_doctor');
            setStatus('Waiting for AI Doctor analysis...');
          }, 3000);
        } else {
          setStatus('Failed to measure temperature - please try again');
          addDebugLog(`❌ Failed to measure temperature: ${JSON.stringify(result)}`);
          setMeasuring(false);
        }
      } catch (error) {
        const errorMsg = `Error measuring temperature: ${error}`;
        setStatus(errorMsg);
        addDebugLog(`❌ ${errorMsg}`);
        setMeasuring(false);
      }
    };

    return (
      <div className="text-center space-y-8">
        <div className="space-y-4">
          <h2 className="text-4xl font-light text-black">Temperature Measurement</h2>
          {!measuring && !hasResult && (
            <p className="text-gray-600">Click the button below when you're ready to measure your temperature</p>
          )}
          {measuring && (
            <p className="text-gray-600">Please hold still while we measure your temperature...</p>
          )}
          {hasResult && (
            <p className="text-green-600">Temperature measurement complete!</p>
          )}
        </div>
        
        <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-12 border border-orange-200 max-w-md mx-auto">
          <div className="text-6xl mb-4">🌡️</div>
          <div className="text-6xl font-light text-orange-500 mb-6">
            {temperatureReading || vitals.temp || '---'}°F
          </div>
          
          {!measuring && !hasResult && (
            <button
              onClick={handleMeasureTemperature}
              className="bg-orange-500 hover:bg-orange-600 text-white font-bold py-4 px-8 rounded-full text-xl transition-all duration-200"
            >
              📊 Measure Temperature
            </button>
          )}
          
          {measuring && (
            <div className="w-16 h-16 mx-auto border-4 border-orange-500/30 border-t-orange-500 rounded-full animate-spin" />
          )}
          
          {hasResult && (
            <div className="text-green-500 text-2xl">✅ Complete</div>
          )}
        </div>
        
        <div className="bg-white/80 backdrop-blur-xl rounded-xl p-4 max-w-xl mx-auto">
          <p className="text-gray-600">{status}</p>
        </div>
      </div>
    );
  });

  const CapturingImageView = memo(function CapturingImageView() {
    const [capturing, setCapturing] = useState(false);
    const [hasResult, setHasResult] = useState(false);

    const getModeIcon = () => {
      switch (cameraMode) {
        case 'dermatoscope': return '🔬';
        case 'otoscope': return '👂';
        default: return '📷';
      }
    };

    const getModeTitle = () => {
      switch (cameraMode) {
        case 'dermatoscope': return 'Dermatoscope Image';
        case 'otoscope': return 'Otoscope Image';
        default: return 'General Image';
      }
    };

    const handleCaptureImage = async () => {
      addDebugLog(`📷 User clicked capture ${cameraMode} image button`);
      setCapturing(true);
      setStatus(`Capturing ${cameraMode} image - please position yourself...`);
      
      try {
        const result = await fetchJSON<{ analysis?: string }>(`/api/capture-image`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ camera_mode: cameraMode }),
        });
        
        if (result.analysis) {
          setImageAnalysis(result.analysis);
          setHasResult(true);
          setStatus('Image captured and analyzed — waiting for next instruction...');
          addDebugLog("✅ Image captured and analyzed");
          
          setTimeout(() => {
            setCurrentView('waiting_for_doctor');
            setStatus('Waiting for AI Doctor analysis...');
          }, 3000);
        } else {
          setStatus('Failed to analyze captured image - please try again');
          addDebugLog("❌ Failed to analyze image");
          setCapturing(false);
        }
      } catch (error) {
        const errorMsg = `Error capturing image: ${error}`;
        setStatus(errorMsg);
        addDebugLog(`❌ ${errorMsg}`);
        setCapturing(false);
      }
    };

    return (
      <div className="text-center space-y-8">
        <div className="space-y-4">
          <h2 className="text-4xl font-light text-black">Capturing {getModeTitle()}</h2>
          {!capturing && !hasResult && (
            <p className="text-gray-600">Click the button below when you're ready to take the photo</p>
          )}
          {capturing && (
            <p className="text-gray-600">Please position yourself for the camera...</p>
          )}
          {hasResult && (
            <p className="text-green-600">Image capture complete!</p>
          )}
        </div>
        
        <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-12 border border-gray-200 max-w-md mx-auto">
          <div className="text-6xl mb-4">{getModeIcon()}</div>
          
          {!capturing && !hasResult && (
            <button
              onClick={handleCaptureImage}
              className="bg-blue-500 hover:bg-blue-600 text-white font-bold py-4 px-8 rounded-full text-xl transition-all duration-200"
            >
              📸 Capture {getModeTitle()}
            </button>
          )}
          
          {capturing && (
            <div className="w-16 h-16 mx-auto border-4 border-blue-500/30 border-t-blue-500 rounded-full animate-spin" />
          )}
          
          {hasResult && (
            <div className="text-green-500 text-2xl">✅ Complete</div>
          )}
        </div>
        
        {imageAnalysis && hasResult && (
          <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-6 border border-gray-200 max-w-2xl mx-auto">
            <h3 className="text-lg font-medium mb-3">Analysis Result:</h3>
            <p className="text-gray-700 leading-relaxed font-light">{imageAnalysis}</p>
          </div>
        )}
        
        <div className="bg-white/80 backdrop-blur-xl rounded-xl p-4 max-w-xl mx-auto">
          <p className="text-gray-600">{status}</p>
        </div>
      </div>
    );
  });

  const ConsultationCompleteView = memo(function ConsultationCompleteView() {
    return (
      <div className="space-y-8">
        <div className="text-center">
          <h2 className="text-4xl font-light text-green-600 mb-4">Consultation Complete</h2>
          <div className="text-6xl mb-4">✅</div>
          <p className="text-gray-600">Your medical consultation has been completed successfully.</p>
        </div>
        
        {(doctorMessage?.vignette_summary || doctorMessage?.message) && (
          <div className="bg-white/80 backdrop-blur-xl rounded-3xl p-8 border border-green-200 max-w-3xl mx-auto">
            <h3 className="text-xl font-medium text-green-700 mb-4">Medical Summary</h3>
            <div className="text-gray-700 leading-relaxed font-light text-lg whitespace-pre-wrap">
              {doctorMessage.vignette_summary || doctorMessage.message}
            </div>
          </div>
        )}

        <div className="text-center">
          <button
            onClick={() => {
              addDebugLog("🔄 Starting new consultation - resetting all state");
              setCurrentView('dashboard');
              setDoctorMessage(null);
              setConversationHistory([]);
              setPiSpeechStatus({
                is_listening: false,
                speech_available: false,
                has_started_speaking: false
              });
              setSpeechPolling(false);
              setVitals({
                hr: 0,
                spo2: 0,
                rr: 0,
                bp: '0/0',
                temp: 0,
              });
              setTemperatureReading(0);
              setImageAnalysis('');
              setStatus('AI Medical Assistant Ready');
              setDebugLog([]);
              if (vitalsPollingRef.current) {
                clearInterval(vitalsPollingRef.current);
                vitalsPollingRef.current = null;
              }
            }}
            className="bg-gradient-to-r from-blue-500 to-purple-500 text-white font-medium py-4 px-12 rounded-full hover:shadow-xl transform hover:scale-105 transition-all duration-200 text-lg"
          >
            Start New Consultation
          </button>
        </div>
      </div>
    );
  });

  /** ===== Main Render ===== */
  const renderCurrentView = () => {
    switch (currentView) {
      case 'dashboard':
        return <DashboardView />;
      case 'waiting_for_doctor':
        return <WaitingForDoctorView />;
      case 'doctor_interaction':
        return <DoctorInteractionView />;
      case 'measuring_vitals':
        return <MeasuringVitalsView />;
      case 'measuring_temperature':
        return <MeasuringTemperatureView />;
      case 'capturing_image':
        return <CapturingImageView />;
      case 'consultation_complete':
        return <ConsultationCompleteView />;
      default:
        return <DashboardView />;
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50 font-sans flex items-center justify-center p-8">
      <div className="w-full max-w-6xl">
        {renderCurrentView()}
      </div>
    </div>
  );
}