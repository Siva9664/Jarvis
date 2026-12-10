// Human labels for task states. "Stopped" is shown only after the device confirmed
// that execution ended (the hub sets CANCELLED only then).
export const TASK_STATUS_LABEL: Record<string, string> = {
  CREATED: 'Created',
  PLANNING: 'Planning',
  WAITING_FOR_DEVICE: 'Waiting for device',
  WAITING_FOR_APPROVAL: 'Waiting for approval',
  EXECUTING: 'Running',
  VERIFYING: 'Verifying',
  CANCELLING: 'Stopping…',
  CANCEL_UNCONFIRMED: 'Stop unconfirmed',
  COMPLETED: 'Completed',
  FAILED: 'Failed',
  CANCELLED: 'Stopped',
}

export const TASK_STATUS_STYLE: Record<string, string> = {
  COMPLETED: 'bg-emerald-600/30 text-emerald-400',
  FAILED: 'bg-red-600/30 text-red-400',
  EXECUTING: 'bg-cyan-600/30 text-cyan-400',
  WAITING_FOR_APPROVAL: 'bg-violet-600/30 text-violet-300',
  CANCELLING: 'bg-amber-600/30 text-amber-300',
  CANCEL_UNCONFIRMED: 'bg-orange-600/40 text-orange-300',
  CANCELLED: 'bg-gray-600/40 text-gray-200',
}

const TERMINAL = new Set(['COMPLETED', 'FAILED', 'CANCELLED'])

export const isTerminal = (status: string) => TERMINAL.has(status)

/** Stop can be pressed (again, for "Stop unconfirmed") unless the task ended or a stop is in flight. */
export const canStop = (status: string) => !TERMINAL.has(status) && status !== 'CANCELLING'

export const statusLabel = (status: string) => TASK_STATUS_LABEL[status] ?? status
export const statusStyle = (status: string) => TASK_STATUS_STYLE[status] ?? 'bg-gray-700/30 text-gray-400'
