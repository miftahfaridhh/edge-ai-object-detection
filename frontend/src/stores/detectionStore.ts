import { create } from 'zustand'

interface Detection {
  id: string
  class_id: number
  class_name: string
  confidence: number
  bbox: {
    x1: number
    y1: number
    x2: number
    y2: number
  }
}

interface Metrics {
  fps: number
  preprocess_ms: number
  inference_ms: number
  postprocess_ms: number
  total_ms: number
}

interface DetectionState {
  // Connection state
  isConnected: boolean
  isStreaming: boolean
  error: string | null

  // Detection data
  detections: Detection[]
  frameId: number
  timestamp: number

  // Metrics
  metrics: Metrics | null
  fpsHistory: number[]

  // Configuration
  confThreshold: number
  iouThreshold: number
  selectedClasses: string[]

  // Actions
  setConnected: (connected: boolean) => void
  setStreaming: (streaming: boolean) => void
  setError: (error: string | null) => void
  setDetections: (detections: Detection[], frameId: number, timestamp: number) => void
  setMetrics: (metrics: Metrics) => void
  setConfThreshold: (threshold: number) => void
  setIouThreshold: (threshold: number) => void
  setSelectedClasses: (classes: string[]) => void
  reset: () => void
}

const initialState = {
  isConnected: false,
  isStreaming: false,
  error: null,
  detections: [],
  frameId: 0,
  timestamp: 0,
  metrics: null,
  fpsHistory: [],
  confThreshold: 0.25,
  iouThreshold: 0.45,
  selectedClasses: [],
}

export const useDetectionStore = create<DetectionState>((set) => ({
  ...initialState,

  setConnected: (connected) => set({ isConnected: connected }),

  setStreaming: (streaming) => set({ isStreaming: streaming }),

  setError: (error) => set({ error }),

  setDetections: (detections, frameId, timestamp) =>
    set({ detections, frameId, timestamp }),

  setMetrics: (metrics) =>
    set((state) => ({
      metrics,
      fpsHistory: [...state.fpsHistory.slice(-59), metrics.fps],
    })),

  setConfThreshold: (threshold) => set({ confThreshold: threshold }),

  setIouThreshold: (threshold) => set({ iouThreshold: threshold }),

  setSelectedClasses: (classes) => set({ selectedClasses: classes }),

  reset: () => set(initialState),
}))
