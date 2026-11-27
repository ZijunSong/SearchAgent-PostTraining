#!/usr/bin/env bash
# shard_lock.sh —— 教师分片/收尾的跨任务互斥与认领协议（CPU 数据任务与 GPU 任务共用）。
#
# 语义：
#   - 每个分片 i 有 lock 目录（mkdir 原子创建 = O_EXCL 锁）与 done 哨兵；
#   - 持锁者跑分片 -> 产物原子写 -> touch done -> 释放锁；
#   - 他人遇锁则等待 done（超时后若锁陈旧可接管，防持锁者崩溃死锁）；
#   - 收尾（merge/select/export/audit）同理单锁单做。
#
# 依赖：STAMPS 已定义；log() 已定义。
# 用法（name 为单元名，如 teacher_shard0 / data_finalize）：
#   try_claim name        -> rc=0 认领成功；rc=2 已完成；rc=3 被他人持有（调用方应 wait）
#   finish_shard name     -> 写 done 哨兵并释放锁
#   wait_unit_done name [sec] -> 等待他人完成
#   refresh_lock name     -> 持锁者心跳（长任务周期调用）

_shard_lock_dir() { echo "${STAMPS}/lock_$1"; }
_shard_done_file() { echo "${STAMPS}/done_$1"; }

_stale_lock() {
  # 锁超过 STALE_LOCK_SEC 且无 done -> 判定持锁者已死，可接管。
  # 默认 24h：单 shard 教师 rollout 实测可达 10h+，旧默认 3h 会让后启动的任务
  # （如提前排队的 GPU 任务）误接管正在跑的分片 -> 两进程并发 append 同一 jsonl。
  # 持锁者请周期 refresh_lock 心跳；有心跳时可把 STALE_LOCK_SEC 调低（如 2h）。
  local lockdir="$1"
  local stale="${STALE_LOCK_SEC:-86400}"
  local now mtime
  now=$(date +%s)
  mtime=$(stat -c %Y "${lockdir}" 2>/dev/null || echo 0)
  [ $((now - mtime)) -gt "${stale}" ]
}

refresh_lock() {
  # 持锁者心跳：长任务周期调用（如每 10min），更新锁 mtime 防被误判陈旧
  local name="$1" lockdir
  lockdir="$(_shard_lock_dir "${name}")"
  if [ -d "${lockdir}" ]; then
    touch "${lockdir}" 2>/dev/null || true
  fi
}

try_claim() {
  local name="$1"
  local donef lockdir
  donef="$(_shard_done_file "${name}")"
  lockdir="$(_shard_lock_dir "${name}")"
  if [ -f "${donef}" ]; then
    return 2
  fi
  if mkdir "${lockdir}" 2>/dev/null; then
    echo "[shard_lock] claimed ${name} on $(hostname) at $(date -Is)" > "${lockdir}/owner"
    return 0
  fi
  # 被他人持有：若陈旧则接管
  if _stale_lock "${lockdir}" && [ ! -f "${donef}" ]; then
    log "WARN: 接管陈旧锁 ${lockdir}（持锁者疑似崩溃）"
    rm -rf "${lockdir}"
    if mkdir "${lockdir}" 2>/dev/null; then
      echo "[shard_lock] re-claimed stale ${name} on $(hostname) at $(date -Is)" > "${lockdir}/owner"
      return 0
    fi
  fi
  return 3
}

finish_shard() {
  local name="$1"
  touch "$(_shard_done_file "${name}")"
  rm -rf "$(_shard_lock_dir "${name}")"
  log "shard/finalize unit '${name}' done"
}

wait_unit_done() {
  local name="$1" timeout="${2:-14400}" waited=0
  local donef
  donef="$(_shard_done_file "${name}")"
  while [ ! -f "${donef}" ]; do
    sleep 20; waited=$((waited + 20))
    if [ "${waited}" -ge "${timeout}" ]; then
      echo "FATAL: timeout waiting for unit '${name}' (${timeout}s)" >&2
      return 1
    fi
  done
  return 0
}
