// ExtendTaskModal -- "Extend training" from a queue task's menu.
//
// Continues the same task from its recovery point for N more epochs or steps at
// a constant learning rate. The optimizer state, samples, outputs, log and loss
// curve all carry on in this task; only the LR (constant) and the stopping point
// change. Can be used again on the same task as many times as needed.
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { api, type ExtendInfo, type Task } from '../api/client'
import { useToast } from './Toast'

export interface ExtendTaskModalProps {
  task: Task
  onClose: () => void
  onDone: () => void
}

type Mode = 'epochs' | 'steps'

export function ExtendTaskModal({ task, onClose, onDone }: ExtendTaskModalProps) {
  const { t } = useTranslation()
  const { toast } = useToast()
  const [info, setInfo] = useState<ExtendInfo | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [mode, setMode] = useState<Mode>('epochs')
  const [amount, setAmount] = useState('5')
  const [lr, setLr] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let alive = true
    api.getExtendInfo(task.id)
      .then((r) => {
        if (!alive) return
        setInfo(r)
        if (r.learning_rate != null) setLr(String(r.learning_rate))
      })
      .catch((e) => { if (alive) setLoadError(String(e)) })
    return () => { alive = false }
  }, [task.id])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])

  const amountNum = Number(amount)
  const lrNum = Number(lr)
  const amountErr = !Number.isInteger(amountNum) || amountNum < 1 ? t('queue.extend.badAmount') : null
  const lrErr = !lr.trim() || !Number.isFinite(lrNum) || lrNum <= 0 ? t('queue.extend.badLr') : null

  const submit = async () => {
    if (!info || amountErr || lrErr) return
    setBusy(true)
    try {
      await api.extendTask(task.id, { mode, amount: amountNum, learning_rate: lrNum })
      toast(t('queue.extend.sent', { id: task.id }), 'success')
      onDone()
    } catch (e) {
      toast(t('queue.extend.failed', { reason: String(e) }), 'error')
      setBusy(false)
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="extend-task-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/40 backdrop-blur-[2px] ds-backdrop-anim"
      onMouseDown={(e) => { if (e.target === e.currentTarget && !busy) onClose() }}
      data-testid="extend-task-modal"
    >
      <div className="w-[90%] max-w-[460px] flex flex-col gap-4 p-6 bg-elevated border border-subtle rounded-2xl shadow-xl ds-dialog-anim">
        <h2 id="extend-task-title" className="m-0 text-lg font-semibold text-fg-primary">
          {t('queue.extend.title', { id: task.id })}
        </h2>

        {loadError && <div className="ds-note ds-warn font-mono">{loadError}</div>}

        {info && (
          <>
            <p className="m-0 text-sm text-fg-secondary leading-relaxed">
              {t('queue.extend.from', { step: info.step, epoch: info.epoch })}
            </p>

            <div className="flex flex-col gap-1.5">
              <span className="text-sm text-fg-secondary">{t('queue.extend.amount')}</span>
              <div className="flex items-center gap-2">
                <div className="ds-seg" role="tablist">
                  {(['epochs', 'steps'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      role="tab"
                      aria-selected={mode === m}
                      className={`ds-seg-item${mode === m ? ' ds-is-active' : ''}`}
                      onClick={() => setMode(m)}
                    >
                      {t(`queue.extend.${m}`)}
                    </button>
                  ))}
                </div>
                <input
                  className="ds-inp ds-mono"
                  style={{ width: 120 }}
                  inputMode="numeric"
                  value={amount}
                  onChange={(e) => setAmount(e.target.value.trim())}
                  aria-label={t('queue.extend.amount')}
                  data-testid="extend-amount"
                />
              </div>
              {amountErr && <span className="text-xs text-err">{amountErr}</span>}
            </div>

            <label className="flex flex-col gap-1.5">
              <span className="text-sm text-fg-secondary">{t('queue.extend.lr')}</span>
              <input
                className="ds-inp ds-mono"
                value={lr}
                onChange={(e) => setLr(e.target.value.trim())}
                placeholder="5e-5"
                data-testid="extend-lr"
              />
              <span className="text-xs text-fg-tertiary">
                {t('queue.extend.lrNow', { lr: info.learning_rate ?? '—', sched: info.lr_scheduler === 'none' ? 'constant' : info.lr_scheduler })}
              </span>
              {lrErr && <span className="text-xs text-err">{lrErr}</span>}
            </label>

            {task.status === 'done' && info.output_name && (
              <p className="m-0 text-xs text-fg-tertiary leading-relaxed">
                {t('queue.extend.keepFinal', { name: info.output_name, step: info.step })}
              </p>
            )}
          </>
        )}

        <div className="flex justify-end gap-3 mt-1">
          <button type="button" className="btn btn-secondary" onClick={onClose} disabled={busy}>
            {t('common.cancel')}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => void submit()}
            disabled={!info || busy || !!amountErr || !!lrErr}
            data-testid="extend-ok"
          >
            {t('queue.extend.ok')}
          </button>
        </div>
      </div>
    </div>
  )
}
