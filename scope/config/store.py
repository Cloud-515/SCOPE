"""配置仓库：读写工位 / 配方 / 标定三套 JSON，并支持热重载。

目录约定::

    config/
    ├── app.json                     界面与系统设置
    ├── stations/<id>.json           工位
    ├── recipes/<id>.json            配方（工步可自由调配）
    └── calib/<id>.json              标定（ROI 组）

首次运行时会用现有的 ``config/roi.json`` 自动生成一份标定 + 工位 + 配方，
因此老用户不用手工迁移，打开界面即可跑。
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .schema import (SCHEMA_VERSION, Calibration, CompleteRule, GateRule, Recipe,
                     Station, Issue, ToleranceRule, calibration_from_dict,
                     calibration_to_dict, default_params, recipe_from_dict,
                     read_json, station_from_dict, validate_recipe,
                     validate_station, write_json)
from .roster import (Roster, roster_from_dict, roster_to_dict,
                     validate_roster)


class RecipeConflict(RuntimeError):
    """配方在外部被改过（revision 不一致），保存前需要用户确认覆盖。"""


class ConfigStore:
    """配置读写 + 热重载检测。"""

    def __init__(self, root: str | Path = "config") -> None:
        self.root = Path(root)
        self.stations_dir = self.root / "stations"
        self.recipes_dir = self.root / "recipes"
        self.calib_dir = self.root / "calib"
        self.app_path = self.root / "app.json"
        self.roster_path = self.root / "roster.json"
        self._mtimes: dict[str, float] = {}
        self.load_errors: list[tuple[str, str]] = []

    # ------------------------------------------------------------ 初始化
    def ensure_defaults(self, legacy_roi: str | Path = "config/roi.json") -> list[str]:
        """保证三层配置都存在；缺失时由旧 roi.json 生成。返回新建的文件列表。"""
        created: list[str] = []
        for d in (self.stations_dir, self.recipes_dir, self.calib_dir):
            d.mkdir(parents=True, exist_ok=True)

        if not list(self.calib_dir.glob("*.json")):
            calib = self._bootstrap_calibration(legacy_roi)
            self.save_calibration(calib)
            created.append(str(self.calib_dir / f"{calib.id}.json"))

        if not list(self.recipes_dir.glob("*.json")):
            recipe = bootstrap_recipe()
            self.save_recipe(recipe)
            created.append(str(self.recipes_dir / f"{recipe.id}.json"))

        if not list(self.stations_dir.glob("*.json")):
            calibs = self.list_calibrations()
            recipes = self.list_recipes()
            if calibs and recipes:
                station = bootstrap_station(calibs[0], recipes[0])
                self.save_station(station)
                created.append(str(self.stations_dir / f"{station.id}.json"))
        if not self.app_path.exists():
            write_json(self.app_path, DEFAULT_APP)
            created.append(str(self.app_path))
        if not self.roster_path.exists():
            self.save_roster(self._bootstrap_roster())
            created.append(str(self.roster_path))
        return created

    def _bootstrap_roster(self) -> Roster:
        """首次建 roster.json：优先继承 app.json 里的旧名单。"""
        rec: dict = {}
        if self.app_path.exists():
            try:
                rec = (read_json(self.app_path) or {}).get("records") or {}
            except Exception as exc:                       # noqa: BLE001
                self.load_errors.append(
                    (str(self.app_path), f"{type(exc).__name__}: {exc}"))
        return roster_from_dict({
            "operators": rec.get("operators") or [],
            "shifts": rec.get("shifts") or [],
            "manual_reasons": rec.get("manual_reasons") or [],
        })

    def _bootstrap_calibration(self, legacy_roi: str | Path) -> Calibration:
        p = Path(legacy_roi)
        if p.exists():
            try:
                data = read_json(p)
            except Exception as exc:
                self.load_errors.append(
                    (str(p), f"{type(exc).__name__}: {exc}"))
                return Calibration()
            return Calibration.from_roi_dict(data, "CL01", "默认标定（来自 roi.json）")
        return Calibration()          # 空标定，等用户在标定工作台里画

    # ------------------------------------------------------------ 标定
    def _path(self, kind: str, cid: str) -> Path:
        d = {"station": self.stations_dir, "recipe": self.recipes_dir,
             "calib": self.calib_dir}[kind]
        return d / f"{cid}.json"

    def list_ids(self, kind: str) -> list[str]:
        d = {"station": self.stations_dir, "recipe": self.recipes_dir,
             "calib": self.calib_dir}[kind]
        return sorted(p.stem for p in d.glob("*.json"))

    def _read(self, path: Path, loader):
        """读一个配置；坏文件只记错误并返回 None，不让整页/启动崩掉。"""
        try:
            return loader(read_json(path))
        except Exception as exc:                       # JSON/类型/编码错误
            self.load_errors.append(
                (str(path), f"{type(exc).__name__}: {exc}"))
            return None

    def load_calibration(self, cid: str) -> Calibration | None:
        p = self._path("calib", cid)
        if not p.exists():
            return None
        return self._read(p, calibration_from_dict)

    def save_calibration(self, c: Calibration) -> Path:
        p = self._path("calib", c.id)
        write_json(p, calibration_to_dict(c))
        return p

    def list_calibrations(self) -> list[Calibration]:
        out = []
        for cid in self.list_ids("calib"):
            c = self.load_calibration(cid)
            if c is not None:
                out.append(c)
        return out

    # ------------------------------------------------------------ 配方
    def load_recipe(self, rid: str) -> Recipe | None:
        p = self._path("recipe", rid)
        if not p.exists():
            return None
        return self._read(p, recipe_from_dict)

    def save_recipe(self, r: Recipe, expected_revision: int | None = None) -> Path:
        """保存配方工作副本，并在内容变化时追加一份历史快照。

        - ``expected_revision`` 用于乐观锁：外部编辑器改过时抛 ``RecipeConflict``。
        - 历史快照放在 ``recipes/_history/<id>/``，不会被 ``list_ids`` 当成配方。
        """
        p = self._path("recipe", r.id)
        existing = self.load_recipe(r.id) if p.exists() else None
        if expected_revision is not None and existing is not None:
            if int(existing.revision) != int(expected_revision):
                raise RecipeConflict(
                    f"配方 {r.id} 已被其他窗口修改"
                    f"（磁盘 r{existing.revision} / 当前 r{expected_revision}）")
        changed = existing is None or _recipe_signature(existing) != _recipe_signature(r)
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        r.updated_at = now
        if changed:
            r.revision = (int(existing.revision) if existing is not None else 0) + 1
        else:
            r.revision = int(existing.revision) if existing is not None else 1
        if existing is not None:
            try:
                shutil.copy2(p, p.with_suffix(".json.bak"))
            except OSError:
                pass
        write_json(p, {**asdict(r), "schema": SCHEMA_VERSION})
        if changed:
            self._archive_recipe(r)
        return p

    def _archive_recipe(self, r: Recipe) -> None:
        hist = self.recipes_dir / "_history" / r.id
        hist.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = hist / f"{stamp}_r{r.revision}.json"
        try:
            write_json(path, {**asdict(r), "schema": SCHEMA_VERSION})
        except OSError:
            return
        # 只保留最近 50 份
        files = sorted(hist.glob("*.json"), key=lambda x: x.stat().st_mtime)
        for old in files[:-50]:
            try:
                old.unlink()
            except OSError:
                pass

    def recipe_history(self, rid: str) -> list[Path]:
        hist = self.recipes_dir / "_history" / rid
        if not hist.exists():
            return []
        return sorted(hist.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)

    def delete_recipe(self, rid: str) -> bool:
        p = self._path("recipe", rid)
        if not p.exists():
            return False
        try:
            p.unlink()
        except OSError:
            return False
        return True

    def list_recipes(self, include_archived: bool = True) -> list[Recipe]:
        out = []
        for rid in self.list_ids("recipe"):
            r = self.load_recipe(rid)
            if r is None:
                continue
            if not include_archived and str(r.status) == "archived":
                continue
            out.append(r)
        return out

    # ------------------------------------------------------------ 工位
    def load_station(self, sid: str) -> Station | None:
        p = self._path("station", sid)
        if not p.exists():
            return None
        return self._read(p, station_from_dict)

    def save_station(self, s: Station) -> Path:
        p = self._path("station", s.id)
        if p.exists():
            try:
                shutil.copy2(p, p.with_suffix(".json.bak"))
            except OSError:
                pass
        write_json(p, {**asdict(s), "schema": SCHEMA_VERSION})
        return p

    def list_stations(self) -> list[Station]:
        out = []
        for sid in self.list_ids("station"):
            s = self.load_station(sid)
            if s is not None:
                out.append(s)
        return out

    def duplicate_station(self, source_id: str, new_id: str,
                          name: str = "") -> Station | None:
        """以现有工位为模板复制一份（ID 必须未被占用）。"""
        source = self.load_station(source_id)
        if source is None or not new_id or self._path("station", new_id).exists():
            return None
        station = station_from_dict(asdict(source))
        station.id = new_id
        station.name = name or f"{source.name} 副本"
        self.save_station(station)
        return station

    def delete_station(self, sid: str) -> bool:
        p = self._path("station", sid)
        if not p.exists():
            return False
        try:
            p.unlink()
        except OSError:
            return False
        return True

    def delete_calibration(self, cid: str) -> bool:
        p = self._path("calib", cid)
        if not p.exists():
            return False
        try:
            p.unlink()
        except OSError:
            return False
        return True

    # ---------------------------------------------------- 引用检查（删除前）
    def recipes_using_station(self, sid: str) -> list[str]:
        out = []
        for recipe in self.list_recipes(include_archived=True):
            if str(sid) in {str(x) for x in (recipe.station_ids or [])}:
                out.append(recipe.id)
        return out

    def stations_using_calibration(self, cid: str) -> list[str]:
        return [st.id for st in self.list_stations()
                if str(st.calibration_id) == str(cid)]

    def stations_using_recipe(self, rid: str) -> list[str]:
        return [st.id for st in self.list_stations()
                if str(st.recipe_id) == str(rid)]

    # ------------------------------------------------------------ 应用设置
    def load_app(self) -> dict:
        if not self.app_path.exists():
            return dict(DEFAULT_APP)
        try:
            data = read_json(self.app_path)
        except (OSError, json.JSONDecodeError):
            return dict(DEFAULT_APP)
        merged = dict(DEFAULT_APP)
        merged.update(data or {})
        return merged

    def save_app(self, data: dict) -> Path:
        cleaned = dict(data or {})
        rec = cleaned.get("records")
        if isinstance(rec, dict):
            rec = dict(rec)
            for key in ("operators", "shifts", "manual_reasons"):
                rec.pop(key, None)          # 已迁到 roster.json
            cleaned["records"] = rec
        write_json(self.app_path, cleaned)
        return self.app_path

    # ------------------------------------------------------------ 主数据
    def load_roster(self) -> Roster:
        if self.roster_path.exists():
            try:
                return roster_from_dict(read_json(self.roster_path))
            except Exception as exc:                       # noqa: BLE001
                self.load_errors.append(
                    (str(self.roster_path), f"{type(exc).__name__}: {exc}"))
        return self._bootstrap_roster()

    def save_roster(self, roster: Roster) -> Path:
        errors = validate_roster(roster)
        if errors:
            raise ValueError("；".join(errors))
        write_json(self.roster_path, roster_to_dict(roster))
        return self.roster_path

    # ------------------------------------------------------------ 校验
    def validate(self, station: Station, recipe: Recipe | None,
                 calib: Calibration | None) -> list[Issue]:
        issues = validate_station(station, calib, recipe)
        if recipe is not None:
            primary = ""
            try:
                primary = str(station.primary_camera().id)
            except Exception:
                primary = ""
            issues.extend(validate_recipe(recipe, calib,
                                          primary_view_id=primary))
        return issues

    # ------------------------------------------------------------ 热重载
    def snapshot_mtimes(self) -> dict[str, float]:
        """计算当前所有配置文件的修改时间（不推进基准）。"""
        out: dict[str, float] = {}
        for kind in ("station", "recipe", "calib"):
            for cid in self.list_ids(kind):
                p = self._path(kind, cid)
                try:
                    out[str(p)] = p.stat().st_mtime
                except OSError:
                    continue
        if self.app_path.exists():
            try:
                out[str(self.app_path)] = self.app_path.stat().st_mtime
            except OSError:
                pass
        if self.roster_path.exists():
            try:
                out[str(self.roster_path)] = self.roster_path.stat().st_mtime
            except OSError:
                pass
        return out

    def mark_clean(self) -> dict[str, float]:
        """把当前状态记为“已读”，之后的改动才会被 changed_files 报出来。"""
        self._mtimes = self.snapshot_mtimes()
        return dict(self._mtimes)

    def changed_files(self) -> list[str]:
        """与上次基准相比被改动过的文件（外部编辑器改了配置 -> 界面提示重载）。

        注意：只在检查后推进基准，否则第一次比较就会把新时间戳写进基准，
        永远检测不到变化。
        """
        current = self.snapshot_mtimes()
        changed = [path for path, mtime in current.items()
                   if path not in self._mtimes or abs(self._mtimes[path] - mtime) > 1e-6]
        self._mtimes = current
        return changed


def _recipe_signature(r: Recipe) -> str:
    """用于判断内容是否真的变了；revision/updated_at 不参与比较。"""
    data = asdict(r)
    for key in ("revision", "updated_at"):
        data.pop(key, None)
    return json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)


# --------------------------------------------------------------------- 默认配置
DEFAULT_APP = {
    "schema": SCHEMA_VERSION,
    "theme": "dark",
    "language": "zh-CN",
    "window": {"width": 1600, "height": 950, "maximized": False},
    "live": {
        "view": "raw",                       # raw | stable | both
        "overlay": {"zones": True, "rings": True, "labels": True,
                    "panel": True, "heat": True},
        # 打开界面后不自动检测：由使用者选好视频源、再点“开始检测”
        # （无人值守场景可在设置里打开，或用 --autostart 启动参数）
        "auto_start": False,
        "default_station": "",               # 空 = 用第一个
    },
    "cycle": {
        "mode": "manual",                    # manual | http | auto_empty | flow
        "pre_roll_s": 3.0,
        "pre_roll_fps": 5.0,
        "http_host": "127.0.0.1",
        "http_port": 8765,
        "http_token": "",
        "auto_next": True,
        "empty_ref": "",
        "empty_diff": 12.0,
        "present_frames": 4,
        "absent_frames": 10,
        "flow": {
            "direction": "ltr",
            "dir_check": "strict",
            "angle_tol_deg": 35.0,
            "min_travel_px": 30.0,
            "arrive_mode": "inside",
            "arrive_hold_s": 1.0,
            "settle_px": 6.0,
            "settle_size_px": 10.0,
            "arrive_area_ratio": 0.45,
            "min_area_ratio": 0.06,
            "max_area_ratio": 1.5,
            "contain_margin_px": 8.0,
            "window_pad_pct": 15.0,
            "window": [],
            "ref": "",
            "diff_threshold": 12.0,
            "proc_scale": 0.5,
            "arrive_timeout_s": 30.0,
            "exit_timeout_s": 60.0,
            "gate_view": "",
            "double_feed_ratio": 0.25,
            "show_overlay": True,
        },
    },
    "output": {
        "record": False, "dir": "out", "out_scale": 1.0, "log_csv": "",
        "clip": {
            "enabled": True, "policy": "all", "sample_every": 10,
            "scale": 0.667, "fps": 15.0, "codec": "auto", "crf": 26,
            "preset": "veryfast", "threads": 2, "post_roll_s": 3.0,
            "max_clip_s": 600.0, "max_clip_mb": 500, "queue_size": 12,
            "view": "canvas", "min_free_gb": 2.0,
        },
    },
    "records": {
        "operator": "", "shift": "", "retention_days": 0,
        "retention_ok_days": 0, "retention_ng_days": 0,
        "max_total_gb": 0,
    },
    "alarm": {"cycle_over": True, "step_over": True, "track_lost": True,
              "clip_failed": True, "disk_low": True, "toast_seconds": 6},
    "multi_view": {
        "stale_after_s": 1.0,
        "start_wait_alarm_s": 5.0,
        "view_lost_abort_s": 5.0,
    },
    "hot_reload": True,
}


def bootstrap_recipe() -> Recipe:
    """默认配方：与现有 Demo 的四个工序一致，参数取检测器默认值。"""
    from .schema import StepDef
    steps = [
        StepDef(id="s1", name="四角螺丝垫片拆装", action="四角螺丝垫片拆装",
                phase="装配", detector="corner_shim",
                roi_refs=["corners"], params=default_params("corner_shim"),
                gate=GateRule(mode="at_start"),
                complete=CompleteRule(mode="count_changed", need=4),
                tolerance=ToleranceRule(enabled=False), timeout_s=60),
        StepDef(id="s2", name="两长边清理", action="两长边清理",
                phase="装配", detector="edge_sweep",
                roi_refs=["long_edges"], params=default_params("edge_sweep"),
                gate=GateRule(mode="after_step", after="s1"),
                complete=CompleteRule(mode="coverage", need=0.5),
                tolerance=ToleranceRule(enabled=False), timeout_s=90),
        StepDef(id="s3", name="焊环画线检验", action="焊环画线检验",
                phase="检验", detector="weld_mark",
                roi_refs=["weld_rings"], params=default_params("weld_mark"),
                gate=GateRule(mode="after_step", after="s2"),
                complete=CompleteRule(mode="ratio", need=0.9),
                tolerance=ToleranceRule(enabled=False), timeout_s=180),
        StepDef(id="s4", name="全局吸尘清扫", action="全局吸尘清扫",
                phase="清洁", detector="dust_coverage",
                roi_refs=["main_board"], params=default_params("dust_coverage"),
                gate=GateRule(mode="after_progress", after="s3", need=0.6),
                complete=CompleteRule(mode="coverage", need=0.85),
                tolerance=ToleranceRule(enabled=False), timeout_s=120),
    ]
    return Recipe(id="RP01", name="电池包装配标准工序", version="1.0", revision=1,
                  status="active", tags=["一线", "装配段"], station_ids=["ST01"],
                  steps=steps)


def bootstrap_station(calib: Calibration, recipe: Recipe) -> Station:
    st = Station(id="ST01", name="电池包装配工位", line="一线", segment="装配段")
    st.calibration_id = calib.id
    st.recipe_id = recipe.id
    st.camera.fallback_file = calib.source_video or "参考视频.mp4"
    st.camera.source = "file"
    st.camera.id = "CAM1"
    st.camera.name = "主视角"
    st.cameras = [st.camera]
    return st
