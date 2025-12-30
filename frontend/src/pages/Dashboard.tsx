import { useState, useEffect } from 'react'
import { Activity, Cpu, Clock, Thermometer, HardDrive, Gauge } from 'lucide-react'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'

interface SystemInfo {
  platform: string
  cpu_percent: number
  memory_used_percent: number
  gpus?: Array<{
    name: string
    memory_used_percent: number
    temperature_c: number
    gpu_utilization: number
  }>
}

interface Metrics {
  fps: number
  fps_history: number[]
  is_running: boolean
  backend: string
  input_size: number
  conf_threshold: number
  iou_threshold: number
}

function StatCard({
  icon: Icon,
  label,
  value,
  unit,
  color = 'text-primary-500',
}: {
  icon: React.ElementType
  label: string
  value: string | number
  unit?: string
  color?: string
}) {
  return (
    <div className="bg-gray-800 rounded-lg p-4">
      <div className="flex items-center gap-2 mb-2">
        <Icon size={18} className={color} />
        <span className="text-sm text-gray-400">{label}</span>
      </div>
      <p className="text-2xl font-bold">
        {value}
        {unit && <span className="text-sm text-gray-400 ml-1">{unit}</span>}
      </p>
    </div>
  )
}

export default function Dashboard() {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [fpsHistory, setFpsHistory] = useState<Array<{ time: string; fps: number }>>([])

  // Fetch metrics
  useEffect(() => {
    const fetchData = async () => {
      try {
        const [metricsRes, systemRes] = await Promise.all([
          fetch('/api/metrics'),
          fetch('/api/metrics/system'),
        ])

        if (metricsRes.ok) {
          const data = await metricsRes.json()
          setMetrics(data)

          // Update FPS history
          setFpsHistory((prev) => {
            const newEntry = {
              time: new Date().toLocaleTimeString(),
              fps: data.fps,
            }
            return [...prev.slice(-29), newEntry]
          })
        }

        if (systemRes.ok) {
          const data = await systemRes.json()
          setSystemInfo(data)
        }
      } catch (error) {
        console.error('Failed to fetch metrics:', error)
      }
    }

    fetchData()
    const interval = setInterval(fetchData, 1000)
    return () => clearInterval(interval)
  }, [])

  const gpu = systemInfo?.gpus?.[0]

  return (
    <div className="space-y-6">
      <h2 className="text-2xl font-bold">Performance Dashboard</h2>

      {/* Stats grid */}
      <div className="grid grid-cols-4 gap-4">
        <StatCard
          icon={Activity}
          label="Current FPS"
          value={metrics?.fps.toFixed(1) || '0'}
          color="text-green-500"
        />
        <StatCard
          icon={Cpu}
          label="CPU Usage"
          value={systemInfo?.cpu_percent.toFixed(0) || '0'}
          unit="%"
          color="text-blue-500"
        />
        <StatCard
          icon={Gauge}
          label="GPU Usage"
          value={gpu?.gpu_utilization || 0}
          unit="%"
          color="text-purple-500"
        />
        <StatCard
          icon={Thermometer}
          label="GPU Temp"
          value={gpu?.temperature_c || 0}
          unit="°C"
          color={gpu && gpu.temperature_c > 70 ? 'text-red-500' : 'text-orange-500'}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-2 gap-4">
        {/* FPS Chart */}
        <div className="bg-gray-800 rounded-lg p-4">
          <h3 className="text-lg font-semibold mb-4">FPS Over Time</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={fpsHistory}>
                <XAxis
                  dataKey="time"
                  stroke="#6b7280"
                  tick={{ fill: '#9ca3af', fontSize: 12 }}
                />
                <YAxis
                  stroke="#6b7280"
                  tick={{ fill: '#9ca3af', fontSize: 12 }}
                  domain={[0, 'auto']}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#1f2937',
                    border: 'none',
                    borderRadius: '0.5rem',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="fps"
                  stroke="#22c55e"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* System Info */}
        <div className="bg-gray-800 rounded-lg p-4">
          <h3 className="text-lg font-semibold mb-4">System Information</h3>
          <div className="space-y-4">
            <div>
              <p className="text-sm text-gray-400">Platform</p>
              <p className="font-medium">{systemInfo?.platform || 'Unknown'}</p>
            </div>
            <div>
              <p className="text-sm text-gray-400">GPU</p>
              <p className="font-medium">{gpu?.name || 'Not available'}</p>
            </div>
            <div>
              <p className="text-sm text-gray-400">Backend</p>
              <p className="font-medium">{metrics?.backend || 'Unknown'}</p>
            </div>
            <div>
              <p className="text-sm text-gray-400">Model Input Size</p>
              <p className="font-medium">{metrics?.input_size || 0}x{metrics?.input_size || 0}</p>
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <p className="text-sm text-gray-400">Confidence</p>
                <p className="font-medium">{(metrics?.conf_threshold || 0).toFixed(2)}</p>
              </div>
              <div>
                <p className="text-sm text-gray-400">IoU Threshold</p>
                <p className="font-medium">{(metrics?.iou_threshold || 0).toFixed(2)}</p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Memory usage */}
      <div className="bg-gray-800 rounded-lg p-4">
        <h3 className="text-lg font-semibold mb-4">Memory Usage</h3>
        <div className="grid grid-cols-2 gap-8">
          {/* System memory */}
          <div>
            <div className="flex justify-between mb-2">
              <span className="text-sm text-gray-400">System Memory</span>
              <span className="text-sm">{systemInfo?.memory_used_percent.toFixed(0) || 0}%</span>
            </div>
            <div className="h-4 bg-gray-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-500 transition-all"
                style={{ width: `${systemInfo?.memory_used_percent || 0}%` }}
              />
            </div>
          </div>

          {/* GPU memory */}
          <div>
            <div className="flex justify-between mb-2">
              <span className="text-sm text-gray-400">GPU Memory</span>
              <span className="text-sm">{gpu?.memory_used_percent.toFixed(0) || 0}%</span>
            </div>
            <div className="h-4 bg-gray-700 rounded-full overflow-hidden">
              <div
                className="h-full bg-purple-500 transition-all"
                style={{ width: `${gpu?.memory_used_percent || 0}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Status */}
      <div className="bg-gray-800 rounded-lg p-4">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div
              className={`w-3 h-3 rounded-full ${
                metrics?.is_running ? 'bg-green-500 animate-pulse' : 'bg-gray-500'
              }`}
            />
            <span>Stream Status:</span>
            <span className={metrics?.is_running ? 'text-green-500' : 'text-gray-500'}>
              {metrics?.is_running ? 'Running' : 'Stopped'}
            </span>
          </div>
        </div>
      </div>
    </div>
  )
}
