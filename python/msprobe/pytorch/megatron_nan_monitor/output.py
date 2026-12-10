# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""NaN/Inf 监控输出层：meta.json、每 step 原始 JSONL 滚动、.prom 原子发布。

全部方法仅在本 rank 的后台回收线程调用（文件唯一拥有者）；训练线程不做
任何磁盘 IO。指标文本由状态快照直接渲染（不回读 JSONL 重算）。
"""

import json
import os

from msprobe.pytorch.megatron_nan_monitor.state import (
    INPUT_METRIC,
    NAN_METRIC,
    POINT_GNORM,
    POINT_LOSS,
    POINT_PP_OUTPUT,
)

_ERR_PREFIX = "[msprobe-nan] ERROR:"


def _err(msg):
    print("%s %s" % (_ERR_PREFIX, msg), flush=True)


def _esc(value):
    """Prometheus text 格式 label 值转义（反斜杠/引号/换行）。"""
    return str(value).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")


class RankOutput:
    """一个 rank 的全部文件输出（runs/<run_id>/rank_<R>/ + textfile/）。"""

    def __init__(self, out_root, run_id, rank, identity, retain_steps, textfile_dir):
        """
        :param identity: 指标 label 身份 dict（node_id/dp/pp/tp/cp/world_size，
            由适配层采集；rank/run_id 单独传入）。
        """
        self.run_id = run_id
        self.rank = rank
        self.identity = identity
        self.retain_steps = max(1, int(retain_steps))
        self.rank_dir = os.path.join(out_root, "runs", run_id, "rank_%d" % rank)
        self.steps_dir = os.path.join(self.rank_dir, "steps")
        self.textfile_dir = textfile_dir
        for directory in (self.steps_dir, self.textfile_dir):
            try:
                os.makedirs(directory, exist_ok=True)
            except OSError as exc:
                # N4：目录创建失败至少打印一次诊断信息（否则问题定位困难）
                _err("目录创建失败 %s: %r（后续写入将重试并计数）" % (directory, exc))
        self.prom_path = os.path.join(textfile_dir, "msprobe_nan_rank_%d.prom" % rank)
        self._prom_tmp = os.path.join(textfile_dir, ".msprobe_nan_rank_%d.prom.tmp" % rank)
        self._max_observed_step = None
        self._jsonl_error_logged = 0

    # ── meta 与目录 ──────────────────────────────────────────────────
    def write_meta(self, meta):
        try:
            os.makedirs(self.steps_dir, exist_ok=True)
            os.makedirs(self.textfile_dir, exist_ok=True)
            path = os.path.join(self.rank_dir, "meta.json")
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, indent=1, sort_keys=True)
                handle.write("\n")
            os.replace(tmp, path)
        except OSError as exc:
            _err("meta.json 写入失败（监控继续，身份不完整）: %r" % (exc,))

    # ── 原始 JSONL ───────────────────────────────────────────────────
    def _step_path(self, step):
        return os.path.join(self.steps_dir, "step_%d.jsonl" % step)

    def append_rows(self, step, rows):
        """一批检查行落盘（同 step 同 pass 追加同一文件；后台批量写）。

        含 found 的批次追加后显式 flush+fsync（异常证据的断电级持久性，
        检视意见 #3；正常行依赖缓冲）。返回 False 表示写入失败（调用方
        计入 output_errors，行不伪造）。
        """
        if not rows:
            return True
        try:
            with open(self._step_path(step), "a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                if any(row.get("nan") == "found" or row.get("inf") == "found" for row in rows):
                    handle.flush()
                    os.fsync(handle.fileno())
            return True
        except OSError as exc:
            if self._jsonl_error_logged < 3:
                self._jsonl_error_logged += 1
                _err("JSONL 写入失败（行丢失，计数继续）: %r" % (exc,))
            return False

    def append_step_end(self, step, pass_id, missing):
        try:
            with open(self._step_path(step), "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"type": "step_end", "step": step, "pass_id": pass_id, "missing": missing},
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            return True
        except OSError as exc:
            _err("step_end 写入失败: %r" % (exc,))
            return False

    def observe_step(self, step):
        """滚动窗口推进（S=已观察最大 step；删除 ≤ S-X 的已完成文件）。

        N1（performance）：仅在出现新最大 step 时执行清理（同 step 的
        on_rows/on_step_end 重复调用直接短路）；scandir 替代 listdir
        减少系统调用；无法解析的文件名告警而非静默跳过。
        """
        if self._max_observed_step is not None and step <= self._max_observed_step:
            return
        self._max_observed_step = step
        floor = step - self.retain_steps
        if floor < 0:
            return
        try:
            with os.scandir(self.steps_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if not (name.startswith("step_") and name.endswith(".jsonl")):
                        continue
                    try:
                        file_step = int(name[5:-6])
                    except ValueError:
                        _err("无法解析的 step 文件名，跳过清理: %s" % name)
                        continue
                    if file_step <= floor:
                        os.remove(entry.path)
        except OSError as exc:
            _err("滚动清理失败（窗口可能超 X，排空后收敛）: %r" % (exc,))

    # ── 指标发布 ─────────────────────────────────────────────────────
    def publish_prom(self, state, extra_missing=0):
        """状态快照 → .prom 文本 → 临时文件 + 原子替换。

        :param extra_missing: 管线层面连 gap 行都未能入队的丢弃数（并入
            missing 计数，避免状态双算——行级 missing 由 state 拥有）。
        """
        text = self._render(state, extra_missing)
        try:
            os.makedirs(self.textfile_dir, exist_ok=True)
            with open(self._prom_tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(self._prom_tmp, self.prom_path)
        except OSError as exc:
            state.bump_output_error("prom")
            _err(".prom 发布失败: %r" % (exc,))

    def _label_pairs(self, extra):
        pairs = {
            "run_id": self.run_id,
            "node_id": self.identity.get("node_id"),
            "rank": self.rank,
        }
        pairs.update(extra)
        return ",".join("%s=\"%s\"" % (key, _esc(value)) for key, value in pairs.items() if value is not None)

    def _render(self, state, extra_missing):
        ident = self.identity
        out = []
        base = {"run_id": self.run_id, "node_id": ident.get("node_id"), "rank": self.rank}

        def _family(name, help_text, metric_type, rows):
            """一个指标族只声明一次 HELP/TYPE（文本格式契约），多序列分行。"""
            if not rows:
                return
            out.append("# HELP %s %s\n# TYPE %s %s\n" % (name, help_text, name, metric_type))
            for labels, value in rows:
                out.append("%s{%s} %s\n" % (name, self._label_pairs(labels), value))

        # 完整性族（恒在）
        _family(
            "msprobe_nan_missing_checks_total",
            "Check rows recorded as missing (plus pipeline-dropped rows).",
            "counter",
            [(base, state.missing_checks + extra_missing)],
        )
        _family(
            "msprobe_nan_output_errors_total",
            "Raw/metric output errors by sink.",
            "counter",
            [(dict(base, sink=sink), count) for sink, count in sorted(state.output_errors.items())],
        )
        _family(
            "msprobe_nan_last_completed_step",
            "Last step whose pass completed on this rank (not a global coverage proof).",
            "gauge",
            [(base, -1 if state.last_completed_step is None else state.last_completed_step)],
        )
        _family(
            "msprobe_nan_last_update_seconds",
            "Last background state update (unix seconds).",
            "gauge",
            [(base, -1 if state.last_update is None else "%.3f" % state.last_update)],
        )
        _family(
            "msprobe_nan_run_finished",
            "1 if the bounded local shutdown completed.",
            "gauge",
            [(base, 1 if state.run_finished else 0)],
        )

        geo = {
            "dp": ident.get("dp_rank"),
            "pp": ident.get("pp_rank"),
            "tp": ident.get("tp_rank"),
            "cp": ident.get("cp_rank"),
        }

        # 首次异常观察族（有限独立 gauge；gnorm 无 stage label）
        anomalies = sorted(state.first_anomaly.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1]))

        def _anom_labels(point, stage):
            labels = dict(base, point=point, **geo)
            if point != POINT_GNORM and stage is not None:
                labels["stage"] = stage
            return labels

        _family(
            "msprobe_nan_first_anomaly_step",
            "First observed anomaly step at this point.",
            "gauge",
            [(_anom_labels(point, stage), snap.step) for (point, stage), snap in anomalies],
        )
        _family(
            "msprobe_nan_first_anomaly_microbatch",
            "First observed anomaly microbatch (-1 = n/a).",
            "gauge",
            [
                (_anom_labels(point, stage), -1 if snap.microbatch is None else snap.microbatch)
                for (point, stage), snap in anomalies
            ],
        )
        _family(
            "msprobe_nan_first_anomaly_pass",
            "First observed anomaly pass (-1 = unknown).",
            "gauge",
            [
                (_anom_labels(point, stage), -1 if snap.pass_id is None else snap.pass_id)
                for (point, stage), snap in anomalies
            ],
        )
        _family(
            "msprobe_nan_first_anomaly_nan",
            "NaN state of first observed anomaly (0 ok 1 found 2 unknown).",
            "gauge",
            [(_anom_labels(point, stage), NAN_METRIC[snap.nan]) for (point, stage), snap in anomalies],
        )
        _family(
            "msprobe_nan_first_anomaly_inf",
            "Inf state of first observed anomaly (0 ok 1 found 2 unknown).",
            "gauge",
            [(_anom_labels(point, stage), NAN_METRIC[snap.inf]) for (point, stage), snap in anomalies],
        )
        _family(
            "msprobe_nan_first_anomaly_input_state",
            "Paired input group state (0 finite 1 nonfinite 2 missing 3 n/a).",
            "gauge",
            [
                (_anom_labels(point, stage), INPUT_METRIC[snap.input_state])
                for (point, stage), snap in anomalies
                if point in (POINT_PP_OUTPUT, POINT_LOSS)
            ],
        )
        _family(
            "msprobe_nan_first_anomaly_observed_at_seconds",
            "Host recovery time of the first observed anomaly.",
            "gauge",
            [(_anom_labels(point, stage), "%.3f" % snap.observed_at) for (point, stage), snap in anomalies],
        )

        # 点位检查状态族（区别“查过且正常”与“未检查”：最后检查 step ≥ 首异
        # step 才算查过——反向未跑（异常 step 的 gnorm）只有更早 step 的记录）
        _family(
            "msprobe_nan_point_last_checked_step",
            "Latest step with at least one complete check row at this point (absent = never checked on this rank).",
            "gauge",
            [
                (_anom_labels(point, stage), step)
                for (point, stage), step in sorted(
                    state.last_checked_step.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])
                )
            ],
        )

        # 首次本地区间候选族
        cand_labels = [dict(base, stage=stage, **geo) for stage in sorted(state.first_candidate)]
        snaps = [state.first_candidate[stage] for stage in sorted(state.first_candidate)]
        _family(
            "msprobe_nan_candidate_step",
            "First local interval candidate step.",
            "gauge",
            [(labels, snap.step) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_microbatch",
            "First local interval candidate microbatch (-1 = n/a).",
            "gauge",
            [(labels, -1 if snap.microbatch is None else snap.microbatch) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_pass",
            "First local interval candidate pass (-1 = unknown).",
            "gauge",
            [(labels, -1 if snap.pass_id is None else snap.pass_id) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_reason",
            "1 produced-in-interval, 2 first-stage-input source.",
            "gauge",
            [(labels, snap.reason) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_input_state",
            "Input evidence of the candidate interval.",
            "gauge",
            [(labels, INPUT_METRIC[snap.input_state]) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_output_nan",
            "Output NaN state of the candidate interval.",
            "gauge",
            [(labels, NAN_METRIC[snap.nan]) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_output_inf",
            "Output Inf state of the candidate interval.",
            "gauge",
            [(labels, NAN_METRIC[snap.inf]) for labels, snap in zip(cand_labels, snaps)],
        )
        _family(
            "msprobe_nan_candidate_observed_at_seconds",
            "Host recovery time of the candidate.",
            "gauge",
            [(labels, "%.3f" % snap.observed_at) for labels, snap in zip(cand_labels, snaps)],
        )
        return "".join(out)

    def publish_expected_ranks(self, run_id, node_id, world_size):
        """节点本地 rank0 的任务规模 gauge（避免同 scrape 内重复序列）。"""
        text = (
            "# HELP msprobe_nan_expected_ranks World size of the run.\n"
            "# TYPE msprobe_nan_expected_ranks gauge\n"
            "msprobe_nan_expected_ranks{run_id=\"%s\",node_id=\"%s\"} %d\n" % (_esc(run_id), _esc(node_id), world_size)
        )
        path = os.path.join(self.textfile_dir, "msprobe_nan_world_size.prom")
        tmp = os.path.join(self.textfile_dir, ".msprobe_nan_world_size.prom.tmp")
        try:
            os.makedirs(self.textfile_dir, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp, path)
        except OSError as exc:
            _err("expected_ranks 发布失败: %r" % (exc,))

    def step_files(self):
        try:
            return sorted(
                int(name[5:-6])
                for name in os.listdir(self.steps_dir)
                if name.startswith("step_") and name.endswith(".jsonl")
            )
        except OSError:
            return []

    def read_rows(self, step):
        """离线/测试辅助：读一个 step 文件的全部行（尾行不完整即止）。"""
        path = self._step_path(step)
        rows = []
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        rows.append({"__incomplete__": line})
                        break
        except OSError:
            pass
        return rows
