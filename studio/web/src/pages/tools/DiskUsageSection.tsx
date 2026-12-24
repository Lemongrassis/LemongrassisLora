import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { api, type DiskCleanupKey, type DiskUsage } from '../../api/client'
import { useDialog } from '../../components/Dialog'
import { useToast } from '../../components/Toast'
import { formatBytes } from '../../lib/useUploadProgress'

/** Groups ticked by default: nothing of theirs is needed by a paused or future run. */
const SAFE_GROUPS: DiskCleanupKey[] = ['old_states', 'thumbs', 'pip']

/** Settings -> "Disk space": one bar with what takes the space, and a list of what can be
 *  deleted without losing results. The body of a settings card, the caller renders the frame. */
export default function DiskUsageSection() {
  const { t } = useTranslation()
  const { confirm } = useDialog()
  const { toast } = useToast()
  const [usage, setUsage] = useState<DiskUsage | null>(null)
  const [failed, setFailed] = useState(false)
  const [picked, setPicked] = useState<Set<DiskCleanupKey>>(new Set(SAFE_GROUPS))
  const [busy, setBusy] = useState(false)

  const load = useCallback(async () => {
    try {
      const next = await api.getDiskUsage()
      // A server from before this section answers with something else: say so here
      // instead of taking the whole settings page down.
      if (!Array.isArray(next?.groups)) throw new Error('unexpected disk usage answer')
      setUsage(next)
      setFailed(false)
    } catch {
      setFailed(true)
    }
  }, [])
  useEffect(() => { void load() }, [load])

  if (!usage) {
    return (
      <div className="ds-set-pad">
        {failed ? <div className="ds-set-empty">{t('settings.disk.loadFailed')}</div> : <div className="ds-skel" style={{ height: 74 }} />}
      </div>
    )
  }

  const groups = usage.groups.filter((g) => g.bytes > 0)
  const chosen = groups.filter((g) => picked.has(g.key))
  const frees = chosen.reduce((sum, g) => sum + g.bytes, 0)

  const toggle = (key: DiskCleanupKey) => setPicked((prev) => {
    const next = new Set(prev)
    if (!next.delete(key)) next.add(key)
    return next
  })

  const clean = async () => {
    const list = chosen.map((g) => t(`settings.disk.group.${g.key}.name`)).join(', ')
    const ok = await confirm(t('settings.disk.confirm', { list, size: formatBytes(frees) }), {
      title: t('settings.disk.confirmTitle'), tone: 'danger', okText: t('settings.disk.clean'),
    })
    if (!ok) return
    setBusy(true)
    try {
      const res = await api.cleanDisk(chosen.map((g) => g.key))
      toast(t(res.failed ? 'settings.disk.donePartly' : 'settings.disk.done', {
        size: formatBytes(res.freed_bytes), count: res.failed,
      }), res.failed ? 'info' : 'success')
      await load()
    } catch (e) {
      toast(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="ds-set-pad">
      <div className="ds-disk-total">
        <b>{formatBytes(usage.total_bytes)}</b>
        <span>{t('settings.disk.free', { free: formatBytes(usage.disk_free), total: formatBytes(usage.disk_total) })}</span>
      </div>
      <div className="ds-disk-bar" aria-hidden="true">
        {usage.kinds.filter((k) => k.bytes > 0).map((k) => (
          <i key={k.key} className={`ds-disk-${k.key}`} style={{ flexGrow: k.bytes }} />
        ))}
      </div>
      <div className="ds-disk-legend">
        {usage.kinds.filter((k) => k.bytes > 0).map((k) => (
          <span key={k.key}>
            <i className={`ds-disk-${k.key}`} />
            {t(`settings.disk.kind.${k.key}`)}
            <b>{formatBytes(k.bytes)}</b>
          </span>
        ))}
      </div>

      {groups.length === 0 ? (
        <div className="ds-set-empty">{t('settings.disk.nothing')}</div>
      ) : (
        <>
          <div className="ds-disk-groups">
            {groups.map((g) => (
              <label key={g.key} className="ds-disk-group">
                <input
                  type="checkbox"
                  checked={picked.has(g.key)}
                  disabled={busy}
                  onChange={() => toggle(g.key)}
                />
                <span className="ds-disk-group-txt">
                  <b>{t(`settings.disk.group.${g.key}.name`)}</b>
                  <small>{t(`settings.disk.group.${g.key}.hint`)}</small>
                </span>
                <span className="ds-disk-group-size">{formatBytes(g.bytes)}</span>
              </label>
            ))}
          </div>
          <div className="ds-set-inline">
            <button type="button" className="ds-ctl" disabled={busy || chosen.length === 0} onClick={() => void clean()}>
              {busy ? t('settings.disk.cleaning') : t('settings.disk.cleanSize', { size: formatBytes(frees) })}
            </button>
            <span className="ds-set-empty">{t('settings.disk.never')}</span>
          </div>
        </>
      )}
    </div>
  )
}
