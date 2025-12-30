import { useState, useEffect, useRef, useCallback } from 'react'
import { Play, Pause, Settings, RefreshCw, Camera } from 'lucide-react'
import { useDetectionStore } from '../stores/detectionStore'
import { clsx } from 'clsx'

// Detection colors by class
const CLASS_COLORS: Record<string, string> = {
  person: '#ef4444',
  car: '#3b82f6',
  truck: '#8b5cf6',
  bus: '#f59e0b',
  motorcycle: '#10b981',
  bicycle: '#06b6d4',
  dog: '#ec4899',
  cat: '#f97316',
  default: '#22c55e',
}

function getColorForClass(className: string): string {
  return CLASS_COLORS[className] || CLASS_COLORS.default
}

export default function LiveStream() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const imgRef = useRef<HTMLImageElement | null>(null)

  const [showSettings, setShowSettings] = useState(false)
  const [source, setSource] = useState('0')

  const {
    isConnected,
    isStreaming,
    detections,
    metrics,
    fpsHistory,
    confThreshold,
    iouThreshold,
    setConnected,
    setStreaming,
    setDetections,
    setMetrics,
    setConfThreshold,
    setIouThreshold,
    setError,
  } = useDetectionStore()

  // Draw detections on canvas
  const drawDetections = useCallback((imageUrl: string) => {
    const canvas = canvasRef.current
    if (!canvas) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    // Create image from blob URL
    const img = new Image()
    img.onload = () => {
      // Set canvas size to match image
      canvas.width = img.width
      canvas.height = img.height

      // Draw image
      ctx.drawImage(img, 0, 0)

      // Draw detections
      detections.forEach((det) => {
        const { x1, y1, x2, y2 } = det.bbox
        const color = getColorForClass(det.class_name)

        // Draw box
        ctx.strokeStyle = color
        ctx.lineWidth = 2
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)

        // Draw label background
        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`
        ctx.font = '14px sans-serif'
        const textMetrics = ctx.measureText(label)
        const textHeight = 18

        ctx.fillStyle = color
        ctx.fillRect(x1, y1 - textHeight, textMetrics.width + 8, textHeight)

        // Draw label text
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, x1 + 4, y1 - 4)
      })

      // Revoke blob URL to free memory
      URL.revokeObjectURL(imageUrl)
    }
    img.src = imageUrl
  }, [detections])

  // Connect to WebSocket
  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return

    const wsUrl = `ws://localhost:8000/ws/stream?source=${source}&conf=${confThreshold}&iou=${iouThreshold}`
    const ws = new WebSocket(wsUrl)
    ws.binaryType = 'blob'
    wsRef.current = ws

    ws.onopen = () => {
      setConnected(true)
      setStreaming(true)
      setError(null)
    }

    ws.onclose = () => {
      setConnected(false)
      setStreaming(false)
    }

    ws.onerror = () => {
      setError('WebSocket connection failed')
      setConnected(false)
    }

    ws.onmessage = async (event) => {
      if (event.data instanceof Blob) {
        // Frame data
        const url = URL.createObjectURL(event.data)
        drawDetections(url)
      } else {
        // JSON message
        try {
          const msg = JSON.parse(event.data)
          if (msg.type === 'detections') {
            setDetections(msg.detections, msg.frame_id, msg.timestamp)
            setMetrics(msg.metrics)
          }
        } catch (e) {
          console.error('Failed to parse message:', e)
        }
      }
    }
  }, [source, confThreshold, iouThreshold, drawDetections, setConnected, setStreaming, setDetections, setMetrics, setError])

  // Disconnect
  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    setConnected(false)
    setStreaming(false)
  }, [setConnected, setStreaming])

  // Toggle stream
  const toggleStream = () => {
    if (isStreaming) {
      disconnect()
    } else {
      connect()
    }
  }

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      disconnect()
    }
  }, [disconnect])

  // Detection stats
  const classCounts = detections.reduce((acc, det) => {
    acc[det.class_name] = (acc[det.class_name] || 0) + 1
    return acc
  }, {} as Record<string, number>)

  return (
    <div className="h-full flex flex-col gap-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h2 className="text-2xl font-bold">Live Detection</h2>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowSettings(!showSettings)}
            className={clsx(
              'p-2 rounded-lg transition-colors',
              showSettings ? 'bg-primary-600' : 'bg-gray-700 hover:bg-gray-600'
            )}
          >
            <Settings size={20} />
          </button>
        </div>
      </div>

      {/* Settings panel */}
      {showSettings && (
        <div className="bg-gray-800 rounded-lg p-4 grid grid-cols-3 gap-4">
          <div>
            <label className="block text-sm text-gray-400 mb-1">Video Source</label>
            <input
              type="text"
              value={source}
              onChange={(e) => setSource(e.target.value)}
              className="w-full bg-gray-700 rounded px-3 py-2 text-white"
              placeholder="0 or rtsp://..."
            />
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1">
              Confidence: {confThreshold.toFixed(2)}
            </label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={confThreshold}
              onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <label className="block text-sm text-gray-400 mb-1">
              IoU Threshold: {iouThreshold.toFixed(2)}
            </label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={iouThreshold}
              onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
              className="w-full"
            />
          </div>
        </div>
      )}

      {/* Main content */}
      <div className="flex-1 flex gap-4">
        {/* Video canvas */}
        <div className="flex-1 bg-gray-800 rounded-lg overflow-hidden relative">
          <canvas
            ref={canvasRef}
            className="w-full h-full object-contain"
          />

          {/* Overlay controls */}
          <div className="absolute bottom-4 left-4 right-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <button
                onClick={toggleStream}
                className={clsx(
                  'p-3 rounded-full transition-colors',
                  isStreaming
                    ? 'bg-red-500 hover:bg-red-600'
                    : 'bg-green-500 hover:bg-green-600'
                )}
              >
                {isStreaming ? <Pause size={24} /> : <Play size={24} />}
              </button>

              {!isConnected && (
                <button
                  onClick={connect}
                  className="p-3 bg-gray-700 rounded-full hover:bg-gray-600"
                >
                  <RefreshCw size={24} />
                </button>
              )}
            </div>

            {/* Status */}
            <div className="flex items-center gap-4 bg-black/50 rounded-lg px-4 py-2">
              <div className="flex items-center gap-2">
                <div
                  className={clsx(
                    'w-2 h-2 rounded-full',
                    isConnected ? 'bg-green-500' : 'bg-red-500'
                  )}
                />
                <span className="text-sm">
                  {isConnected ? 'Connected' : 'Disconnected'}
                </span>
              </div>
              {metrics && (
                <>
                  <span className="text-sm text-gray-400">|</span>
                  <span className="text-sm font-mono">
                    {metrics.fps.toFixed(1)} FPS
                  </span>
                  <span className="text-sm text-gray-400">|</span>
                  <span className="text-sm font-mono">
                    {metrics.total_ms.toFixed(1)} ms
                  </span>
                </>
              )}
            </div>
          </div>

          {/* No stream placeholder */}
          {!isStreaming && (
            <div className="absolute inset-0 flex items-center justify-center bg-gray-900/80">
              <div className="text-center">
                <Camera size={48} className="mx-auto mb-4 text-gray-500" />
                <p className="text-gray-400">Click play to start detection</p>
              </div>
            </div>
          )}
        </div>

        {/* Sidebar - Detection stats */}
        <div className="w-64 flex flex-col gap-4">
          {/* Detection count */}
          <div className="bg-gray-800 rounded-lg p-4">
            <h3 className="text-sm text-gray-400 mb-2">Detections</h3>
            <p className="text-3xl font-bold">{detections.length}</p>
          </div>

          {/* Class breakdown */}
          <div className="bg-gray-800 rounded-lg p-4 flex-1">
            <h3 className="text-sm text-gray-400 mb-3">By Class</h3>
            <div className="space-y-2">
              {Object.entries(classCounts)
                .sort(([, a], [, b]) => b - a)
                .map(([className, count]) => (
                  <div key={className} className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <div
                        className="w-3 h-3 rounded"
                        style={{ backgroundColor: getColorForClass(className) }}
                      />
                      <span className="text-sm capitalize">{className}</span>
                    </div>
                    <span className="text-sm font-mono">{count}</span>
                  </div>
                ))}
              {Object.keys(classCounts).length === 0 && (
                <p className="text-sm text-gray-500">No detections</p>
              )}
            </div>
          </div>

          {/* FPS chart */}
          {fpsHistory.length > 0 && (
            <div className="bg-gray-800 rounded-lg p-4">
              <h3 className="text-sm text-gray-400 mb-2">FPS History</h3>
              <div className="h-16 flex items-end gap-0.5">
                {fpsHistory.slice(-30).map((fps, i) => (
                  <div
                    key={i}
                    className="flex-1 bg-primary-500 rounded-t"
                    style={{ height: `${Math.min(100, (fps / 30) * 100)}%` }}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
