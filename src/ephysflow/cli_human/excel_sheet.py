"""Excel Experiment Sheet Wizard (`experiment_sheet.xlsx`) with zero-dependency OpenXML fallback.

Eliminates repeating 20+ CLI flags on every invocation by organizing cohort metadata
into one clean multi-sheet Excel workbook + `project.yaml`:
- `Recordings`: recording_id, file_path, group, animal_id, wb_input_reference, lfp_input_reference, ...
- `Hardware`: electrode_type, sorting_mode, sorter_name, spike_reference, spike_reference_scope,
  tetrode_groups / sorting_groups / reference_groups (explicit — never guessed!)
- `Events`: recording_id, event_id, event_name, event_time_s (supports `5m`, `05:00`, `300`)
- `Epochs` (optional): recording_id, epoch_id, phase, start_time, stop_time (`END` auto-snaps to recording duration)
- `Regions` (optional): recording_id, stream_id, channel_id, region
- `Geometry` (optional): channel_id, x_um, y_um
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import sys
import tempfile
import datetime as _dt
import json
import multiprocessing
import os
from pathlib import Path
import re
from typing import Any, Sequence
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import zipfile

import numpy as np
import pandas as pd
import yaml

from ..plx_inventory import scan_plx
from ..config import bundled_config_path
from ..contracts import validate_analysis_contracts, validate_hardware_sorting_contract
from ..io import detect_file_format, inspect_plexon_streams_and_events, inspect_recording

_UNIT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(ms|s|sec|secs|m|min|mins|h|hr|hrs)?$", re.IGNORECASE)
_EXCEL_DATETIME_TAG = "__EXCEL_DATETIME_CELL__:"
_EXCEL_BUILTIN_DATETIME_FMT_IDS: frozenset[int] = frozenset({14, 15, 16, 17, 18, 19, 20, 21, 22, 45, 46, 47})


def parse_flexible_time_spec(value: object, *, duration_s: float | None = None, allow_end: bool = True) -> float:
    """Convert seconds, `'20m'`, `'20:00'`, or `'END'` into exact seconds.

    Rejects Excel auto-formatted Time/Date cells (`datetime.time` / `datetime.datetime` or
    OpenXML date/time serial styles) so typing `05:00` in Excel never silently corrupts
    5 minutes (300 s) into 5 hours (18,000 s) or 0.20833 s!
    """
    if isinstance(value, (_dt.time, _dt.datetime, _dt.date, _dt.timedelta)):
        raise ValueError(
            f"Excel date/time-formatted cell detected ({value!r}); Excel auto-parses '05:00' as "
            "05:00:00 (5 hours = 18000 s). Format the cell as Text (e.g. '05:00' or '5m') or enter numeric seconds (300)."
        )
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Boolean value {value!r} is not a valid time specification")
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        raise ValueError("Time value is missing")
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"Invalid time value: {value!r}")
        return v
    text = str(value).strip()
    if text.startswith(_EXCEL_DATETIME_TAG):
        raw_desc = text[len(_EXCEL_DATETIME_TAG):]
        raise ValueError(
            f"Excel date/time-formatted cell detected ({raw_desc}); Excel auto-parses '05:00' as "
            "05:00:00 (5 hours = 18000 s) or day-fraction serial (~0.2083). Format the cell as Text "
            "(e.g. '05:00' or '5m') or enter numeric seconds (300)."
        )
    if not text:
        raise ValueError("Empty time string")
    if text.upper() in {"END", "AUTO", "EOF"}:
        if not allow_end:
            raise ValueError(f"{text!r} is valid only for stop times")
        if duration_s is None or not np.isfinite(duration_s):
            raise ValueError(f"Cannot resolve {text!r} without measured duration_s")
        return float(duration_s)
    if ":" in text:
        raw_parts = [p.strip() for p in text.split(":")]
        if (
            len(raw_parts) not in {2, 3}
            or not all(re.fullmatch(r"\d+", p) for p in raw_parts[:-1])
            or not re.fullmatch(r"\d+(?:\.\d+)?", raw_parts[-1])
        ):
            raise ValueError(f"Invalid MM:SS / HH:MM:SS time: {text!r}")
        parts = [float(p) for p in raw_parts]
        if not all(np.isfinite(p) for p in parts) or not all(p < 60.0 for p in parts[1:]):
            raise ValueError(f"Invalid MM:SS / HH:MM:SS time: {text!r}")
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    m = _UNIT_RE.match(text)
    if not m:
        raise ValueError(f"Cannot parse time {text!r}")
    num = float(m.group(1))
    if num < 0:
        raise ValueError(f"Negative time {text!r} not allowed")
    unit = (m.group(2) or "s").lower()
    mult = {"ms": 0.001, "s": 1.0, "sec": 1.0, "secs": 1.0, "m": 60.0, "min": 60.0, "mins": 60.0, "h": 3600.0, "hr": 3600.0, "hrs": 3600.0}[unit]
    return num * mult


def _col_letter(idx0: int) -> str:
    out = ""
    n = idx0 + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _col_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return max(0, idx - 1)


def write_excel_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    """Write multi-sheet `.xlsx` using openpyxl if available, else zero-dependency stdlib OpenXML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import openpyxl  # noqa: F401

        text_cols = {
            "recording_id",
            "animal_id",
            "event_id",
            "epoch_id",
            "channel_id",
            "event_time_s",
            "start_time",
            "stop_time",
        }
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
                ws = writer.sheets[name]
                for ci, col in enumerate(df.columns):
                    if str(col) in text_cols:
                        col_let = _col_letter(ci)
                        ws.column_dimensions[col_let].number_format = "@"
                        for ri in range(2, len(df) + 2):
                            ws.cell(row=ri, column=ci + 1).number_format = "@"
        return
    except ImportError:
        pass

    names = list(sheets.keys())
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(names) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        wb_sheets = "".join(
            f'<sheet name="{xml_escape(n)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, n in enumerate(names, start=1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets></workbook>",
        )
        wb_rels = "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(names) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{wb_rels}</Relationships>",
        )
        force_str = {"recording_id", "animal_id", "event_id", "epoch_id", "channel_id"}
        for i, name in enumerate(names, start=1):
            df = sheets[name]
            rows_xml = [
                '<row r="1">'
                + "".join(
                    f'<c r="{_col_letter(ci)}1" t="inlineStr"><is><t>{xml_escape(str(col))}</t></is></c>'
                    for ci, col in enumerate(df.columns)
                )
                + "</row>"
            ]
            for ri, row in enumerate(df.itertuples(index=False), start=2):
                cells = []
                for ci, (col, val) in enumerate(zip(df.columns, row)):
                    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                        continue
                    ref = f"{_col_letter(ci)}{ri}"
                    if (
                        col not in force_str
                        and isinstance(val, (int, float, np.integer, np.floating))
                        and not isinstance(val, bool)
                        and np.isfinite(float(val))
                    ):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(val))}</t></is></c>')
                rows_xml.append(f'<row r="{ri}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(rows_xml)}</sheetData></worksheet>',
            )


def _is_excel_datetime_format_code(code: str) -> bool:
    s = re.sub(r'"[^"]*"', "", str(code or "")).lower()
    if re.search(r"\[(?:h+|m+|s+)\]", s):
        return True
    s = re.sub(r"\[[^\]]*\]", "", s)
    return bool(re.search(r"(h+:\s*m+|m+:\s*s+|yy+|mm/dd|dd/mm|am/pm)", s))


def read_excel_workbook(path: Path) -> dict[str, pd.DataFrame]:
    """Read all sheets of `.xlsx` preserving string IDs and flagging Excel date/time-formatted cells."""
    path = Path(path)
    try:
        import openpyxl

        raw = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False, engine="openpyxl")
        # Inspect native cell types via openpyxl so Excel Time/Date cells (e.g. datetime.time(5, 0)
        # which pandas dtype=str silently stringifies to "05:00:00" = 18000 s!) are flagged explicitly.
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            for sname, df in raw.items():
                if sname not in wb.sheetnames or df.empty:
                    continue
                ws = wb[sname]
                for r_idx, row_cells in enumerate(ws.iter_rows(min_row=2, values_only=False)):
                    if r_idx >= len(df):
                        break
                    for c_idx, cell in enumerate(row_cells):
                        if c_idx >= len(df.columns):
                            break
                        v_raw = cell.value
                        if isinstance(v_raw, (_dt.time, _dt.datetime, _dt.date, _dt.timedelta)) or (
                            getattr(cell, "is_date", False) and isinstance(v_raw, (int, float))
                        ):
                            df.iat[r_idx, c_idx] = f"{_EXCEL_DATETIME_TAG}{v_raw!r}"
        finally:
            wb.close()
        return {k: v.astype(object).replace("", pd.NA).dropna(how="all").reset_index(drop=True) for k, v in raw.items()}
    except ImportError:
        pass

    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    out: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path, "r") as zf:
        date_style_idxs: set[int] = set()
        if "xl/styles.xml" in zf.namelist():
            try:
                st_root = ET.fromstring(zf.read("xl/styles.xml"))
                custom_dt_ids: set[int] = set()
                for nf in st_root.findall(".//main:numFmts/main:numFmt", ns):
                    nf_id = int(nf.attrib.get("numFmtId", -1))
                    if _is_excel_datetime_format_code(nf.attrib.get("formatCode", "")):
                        custom_dt_ids.add(nf_id)
                for xf_i, xf in enumerate(st_root.findall(".//main:cellXfs/main:xf", ns)):
                    nf_id = int(xf.attrib.get("numFmtId", 0))
                    if nf_id in _EXCEL_BUILTIN_DATETIME_FMT_IDS or nf_id in custom_dt_ids:
                        date_style_idxs.add(xf_i)
            except Exception:
                pass
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//main:t", ns)))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        for sh in wb.findall(".//main:sheet", ns):
            sname = sh.attrib["name"]
            tgt = rmap[sh.attrib[rel_ns]].lstrip("/")
            if not tgt.startswith("xl/"):
                tgt = f"xl/{tgt}"
            ws = ET.fromstring(zf.read(tgt))
            parsed: list[dict[int, str]] = []
            max_c = -1
            for r_el in ws.findall(".//main:sheetData/main:row", ns):
                rd: dict[int, str] = {}
                for c_el in r_el.findall("main:c", ns):
                    ci = _col_index(c_el.attrib.get("r", "A1"))
                    max_c = max(max_c, ci)
                    ct = c_el.attrib.get("t", "")
                    if ct == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.findall(".//main:t", ns))
                    elif ct == "s":
                        v_el = c_el.find("main:v", ns)
                        val = shared[int(v_el.text)] if (v_el is not None and v_el.text is not None) else ""
                    elif ct == "b":
                        v_el = c_el.find("main:v", ns)
                        raw_b = (v_el.text or "").strip().lower() if v_el is not None else ""
                        val = "True" if raw_b in {"1", "true"} else ("False" if raw_b in {"0", "false"} else raw_b)
                    else:
                        v_el = c_el.find("main:v", ns)
                        val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                        s_attr = c_el.attrib.get("s")
                        if val and ct in {"", "n"} and s_attr is not None:
                            try:
                                if int(s_attr) in date_style_idxs:
                                    val = f"{_EXCEL_DATETIME_TAG}serial={val}"
                            except ValueError:
                                pass
                    rd[ci] = val
                parsed.append(rd)
            if not parsed or max_c < 0:
                out[sname] = pd.DataFrame()
                continue
            headers = [parsed[0].get(i, f"col_{i}") for i in range(max_c + 1)]
            recs = []
            for rd in parsed[1:]:
                vals = [rd.get(i) if rd.get(i, "") != "" else pd.NA for i in range(max_c + 1)]
                if any(pd.notna(v) for v in vals):
                    recs.append(vals)
            out[sname] = pd.DataFrame(recs, columns=headers, dtype=object)
    return out


def _cell_str(val: Any) -> str:
    """NA-safe Excel cell-to-string helper (never raises on pd.NA or stringifies it to '<NA>')."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _first_pos_float(row_s: pd.Series, *cols: str) -> float:
    """Return the first finite positive float across candidate columns in a row (NA-safe)."""
    for col in cols:
        if col in row_s.index:
            raw = row_s[col]
            if raw is None:
                continue
            try:
                if pd.isna(raw):
                    continue
            except (TypeError, ValueError):
                pass
            v = pd.to_numeric(raw, errors="coerce")
            if pd.notna(v) and np.isfinite(float(v)) and float(v) > 0.0:
                return float(v)
    return float("nan")


def _parse_group_spec_string(spec: str | None) -> dict[str, list[str]]:
    """Parse `'TT1=WB01,WB03,WB05,WB07; TT2=WB02,WB04,WB06,WB08'` into a dict."""
    s_clean = _cell_str(spec)
    if not s_clean:
        return {}
    out: dict[str, list[str]] = {}
    for item in s_clean.split(";"):
        chunk = item.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"Expected GROUP=CH1,CH2,... syntax, got {chunk!r}")
        gid, members = chunk.split("=", 1)
        out[gid.strip()] = [m.strip() for m in members.split(",") if m.strip()]
    return out


def _extract_spikeglx_geometry_from_meta(meta_path: Path, *, keep_shank_id: bool = False) -> pd.DataFrame:
    """Parse SpikeGLX `.meta` (`~snsGeomMap` + optional `~snsChanMap`) into a `Geometry` DataFrame."""
    try:
        kv: dict[str, str] = {}
        for line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        geom_str = kv.get("~snsGeomMap", "")
        if geom_str:
            tokens = re.findall(r"\(([^)]*)\)", geom_str)
            if not tokens:
                return pd.DataFrame(columns=["channel_id", "x_um", "y_um"])
            # Token 0 is probe header e.g. "(NP2013,4,250,70)" -> (part, n_shanks, shank_pitch_um, shank_width_um)
            hdr_parts = [p.strip() for p in tokens[0].split(",")]
            shank_pitch_um = 0.0
            if len(hdr_parts) >= 3:
                try:
                    shank_pitch_um = float(hdr_parts[2])
                except ValueError:
                    shank_pitch_um = 0.0
            # Infer SpikeInterface SpikeGLX stream prefix from filename (e.g., "...imec1.ap.meta" -> "imec1.ap#")
            m_st = re.search(r"(imec\d+)\.(ap|lf)", meta_path.name, flags=re.IGNORECASE)
            if m_st:
                stream_prefix = f"{m_st.group(1).lower()}.{m_st.group(2).lower()}"
                chan_tag = "LF" if m_st.group(2).lower() == "lf" else "AP"
            else:
                stream_prefix = "imec0.ap"
                chan_tag = "AP"
            # Optional `~snsChanMap` lists exact saved channel labels like "(AP0;0:0)" (token 0 is header)
            saved_names: list[str] = []
            chan_str = kv.get("~snsChanMap", "")
            if chan_str:
                c_tokens = re.findall(r"\(([^)]*)\)", chan_str)
                for c_tok in c_tokens[1:]:
                    cname = c_tok.split(";", 1)[0].strip()
                    if cname:
                        saved_names.append(cname)
            rows: list[dict[str, Any]] = []
            # Remaining tokens are "(shank:x_local:y:used)"
            for ch_idx, tok in enumerate(tokens[1:]):
                parts = [p.strip() for p in tok.split(":")]
                if len(parts) < 3:
                    continue
                try:
                    sh_id = int(float(parts[0]))
                    x_local = float(parts[1])
                    y_um = float(parts[2])
                    used = int(float(parts[3])) if len(parts) >= 4 else 1
                except ValueError:
                    continue
                if used == 0:
                    continue
                x_global = sh_id * shank_pitch_um + x_local
                ch_label = saved_names[ch_idx] if ch_idx < len(saved_names) else f"{chan_tag}{ch_idx}"
                rows.append(
                    {
                        "channel_id": f"{stream_prefix}#{ch_label}",
                        "x_um": round(x_global, 3),
                        "y_um": round(y_um, 3),
                        "shank_id": sh_id,
                    }
                )
            if rows:
                df_g = pd.DataFrame(rows)
                if not keep_shank_id and df_g["shank_id"].nunique() <= 1:
                    df_g = df_g[["channel_id", "x_um", "y_um"]]
                return df_g
    except Exception:
        pass
    return pd.DataFrame(columns=["channel_id", "x_um", "y_um"])


def _load_optional_sheet_table(path: str | Path | None, default_cols: list[str]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=default_cols)
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Optional metadata table not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def _inspect_init_recording_task(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for `init_ephys_project` (enables parallel multi-.plx header scans)."""
    fpath = Path(task["fpath_str"])
    rid = str(task["rid"])
    fmt = str(task["fmt"])
    sampling_rate_hz = task.get("sampling_rate_hz")
    extract_events = bool(task.get("extract_events", True))
    paired_lf_str = task.get("paired_lf_str")

    dur_s = np.nan
    sf = sampling_rate_hz if sampling_rate_hz is not None else np.nan
    n_ch = np.nan
    cache_gib = 0.0
    wbc_stream_id_val = ""
    lfp_stream_id_val = ""
    ev_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    is_plx = fmt == "plexon" and fpath.suffix.lower() == ".plx"
    if fmt == "plexon" and fpath.suffix.lower() in {".plx", ".pl2"}:
        try:
            plx_meta = scan_plx(fpath, extract_events=extract_events) if is_plx else inspect_plexon_streams_and_events(fpath)
            if is_plx:
                sf = plx_meta["sampling_rate_hz"]
                n_ch = plx_meta["n_channels"]
                dur_s = plx_meta["n_frames"] / sf
                cache_gib = round(n_ch * plx_meta["n_frames"] * 4 / 1024**3, 4)
            wbc_stream_id_val = str(plx_meta.get("wbc_stream_id") or "")
            lfp_stream_id_val = str(plx_meta.get("lfp_stream_id") or "")
            if extract_events:
                for ev_i, ev_item in enumerate(plx_meta.get("events") or [], start=1):
                    ev_rows.append(
                        {
                            "recording_id": rid,
                            "event_id": f"{rid}_ev{ev_i:03d}",
                            "event_name": str(ev_item["event_name"]),
                            "event_time_s": float(ev_item["event_time_s"]),
                        }
                    )
        except Exception as exc:
            errors.append(f"PLX inventory ({type(exc).__name__}): {exc}")
    inspect_meta_row: dict[str, Any] = {}
    if sampling_rate_hz:
        inspect_meta_row["sampling_rate_hz"] = sampling_rate_hz
    if wbc_stream_id_val:
        inspect_meta_row["wbc_stream_id"] = wbc_stream_id_val
    if not is_plx:
        try:
            info = inspect_recording(fpath, recording_id=rid, metadata_row=inspect_meta_row or None)
            dur_s = info.duration_s
            sf = info.sampling_rate_hz
            n_ch = info.n_channels
            cache_gib = info.estimated_cache_gib
        except Exception as exc:
            errors.append(f"recording inspection ({type(exc).__name__}): {exc}")

    # Leave group & animal_id explicitly UNCONFIRMED/blank so precheck refuses
    # until the researcher enters the real biological mapping (never guesses!).
    rec_row_entry: dict[str, Any] = {
        "recording_id": rid,
        "file_path": str(fpath),
        "file_format": fmt,
        "sampling_rate_hz": sf,
        "duration_s": dur_s,
        "n_channels": n_ch,
        "group": "UNCONFIRMED_GROUP",
        "animal_id": "",
        "wb_input_reference": "unknown",
        "lfp_input_reference": "unknown",
        "wbc_stream_id": wbc_stream_id_val,
        "lfp_stream_id": lfp_stream_id_val,
        "estimated_cache_gib": cache_gib,
        "event_timebase": "plx" if is_plx else "recording",
        "epoch_timebase": "recording",
        "inspection_error": " | ".join(errors),
        "group_index": "",
    }
    if paired_lf_str:
        rec_row_entry["lfp_file_path"] = str(paired_lf_str)
        rec_row_entry["lfp_file_format"] = "spikeglx"
    return {
        "idx": int(task["idx"]),
        "rec_row_entry": rec_row_entry,
        "ev_rows": ev_rows,
        "cache_gib": float(cache_gib),
    }


def init_ephys_project(
    raw_dir: str | Path | Sequence[str | Path],
    project_dir: str | Path,
    *,
    template: str = "evoked-psth",
    file_glob: str = "*.plx,*.pl2,*.npy,*.bin,*.dat,*.raw,*.nwb,*.rhd,*.rhs,*.edf,*.bdf,*.rec,*.ncs,*.h5,*.hdf5,*.ns1,*.ns2,*.ns3,*.ns4,*.ns5,*.ns6",
    sampling_rate_hz: float | None = None,
    events_csv: str | Path | None = None,
    epochs_csv: str | Path | None = None,
    regions_csv: str | Path | None = None,
    geometry_csv: str | Path | None = None,
    overwrite: bool = False,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Scan raw recordings (single or multiple paths/folders) and scaffold `experiment_sheet.xlsx` + `project.yaml`."""
    if isinstance(raw_dir, (str, Path)):
        raw_items = [raw_dir]
    else:
        raw_items = list(raw_dir)
    if not raw_items:
        raise ValueError("At least one raw_dir path is required.")

    srcs: list[Path] = []
    seen_srcs: set[Path] = set()
    for item in raw_items:
        s_res = Path(item).expanduser().resolve()
        if not s_res.exists():
            raise FileNotFoundError(f"Raw data path not found: {s_res}")
        if s_res not in seen_srcs:
            seen_srcs.add(s_res)
            srcs.append(s_res)

    proj = Path(project_dir).expanduser().resolve()
    patterns = [p.strip() for p in file_glob.split(",") if p.strip()]

    src_for_entry: dict[Path, Path] = {}
    all_oe_dirs: set[Path] = set()
    all_nlx_dirs: set[Path] = set()
    all_files: list[Path] = []

    for src in srcs:
        if src.is_file():
            all_files.append(src)
            src_for_entry.setdefault(src, src)
            continue

        # Discover Open Ephys dataset folders FIRST (both binary `structure.oebin` and legacy
        # `*.continuous` folders) so auxiliary files like continuous.dat, sample_numbers.npy, and
        # timestamps.npy inside an Open Ephys folder are NEVER registered as standalone recordings!
        oe_candidates: set[Path] = set()
        for oebin_p in sorted(src.rglob("structure.oebin")):
            if not oebin_p.is_file():
                continue
            # NEVER walk upward above the user-specified `src` directory!
            cur = oebin_p.parent.resolve()
            if (
                cur != src
                and cur.name.lower().startswith("recording")
                and cur.parent != cur
                and cur.parent.name.lower().startswith("experiment")
                and (cur.parent == src or src in cur.parent.parents)
            ):
                cur = cur.parent
            if (
                cur != src
                and cur.name.lower().startswith("experiment")
                and cur.parent != cur
                and cur.parent.name.lower().startswith("record node")
                and (cur.parent == src or src in cur.parent.parents)
            ):
                cur = cur.parent
            if cur != src and cur.name.lower().startswith("record node") and cur.parent != cur:
                cand = cur.parent
                if cand == src or src in cand.parents:
                    cur = cand
            oe_candidates.add(cur)

        # Legacy Open Ephys folders containing `*.continuous` files
        for cont_p in sorted(src.rglob("*.continuous")):
            if cont_p.is_file():
                c_dir = cont_p.parent.resolve()
                if not any(c_dir == oe_r or oe_r in c_dir.parents for oe_r in oe_candidates):
                    oe_candidates.add(c_dir)

        # Deduplicate nested Open Ephys roots (keep outermost root within this src)
        oe_dirs_src = sorted(
            d for d in oe_candidates if not any(other != d and other in d.parents for other in oe_candidates)
        )
        oe_dir_set = set(oe_dirs_src)
        for d in oe_dirs_src:
            all_oe_dirs.add(d)
            src_for_entry.setdefault(d, src)

        for pat in patterns:
            for cand_f in sorted(src.rglob(pat)):
                if not cand_f.is_file():
                    continue
                res_f = cand_f.resolve()
                if any(oe_r in res_f.parents for oe_r in oe_dir_set):
                    continue
                if res_f.suffix.lower() == ".ncs":
                    nlx_d = res_f.parent.resolve()
                    all_nlx_dirs.add(nlx_d)
                    src_for_entry.setdefault(nlx_d, src)
                    continue
                all_files.append(res_f)
                src_for_entry.setdefault(res_f, src)

    discovered = sorted(
        {*all_oe_dirs, *all_nlx_dirs, *(p.resolve() for p in all_files if p.is_file())}
    )
    if not discovered:
        raise ValueError(f"No recordings matching {patterns} or Open Ephys datasets found under {srcs}")

    # Auto-pair SpikeGLX `<base>.ap.bin` + `<base>.lf.bin` (with sibling `.meta`) into a single recording row!
    sglx_lfp_by_ap: dict[Path, Path] = {}
    paired_lf_paths: set[Path] = set()
    disc_set = set(discovered)
    for fp_c in discovered:
        if fp_c.is_file() and fp_c.name.lower().endswith(".ap.bin") and fp_c.with_suffix(".meta").is_file():
            lf_cand = fp_c.with_name(fp_c.name[:-7] + ".lf.bin").resolve()
            if lf_cand in disc_set and lf_cand.with_suffix(".meta").is_file():
                sglx_lfp_by_ap[fp_c] = lf_cand
                paired_lf_paths.add(lf_cand)
    files = [fp_c for fp_c in discovered if fp_c not in paired_lf_paths]

    sheet_path = proj / "experiment_sheet.xlsx"
    proj_yaml = proj / "project.yaml"
    if (sheet_path.exists() or proj_yaml.exists()) and not overwrite:
        raise FileExistsError(f"Project already initialized at {proj}; pass overwrite=True to replace.")
    proj.mkdir(parents=True, exist_ok=True)

    rec_rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []
    total_cache_gib = 0.0

    stem_counts: dict[str, int] = {}
    for fp_c in files:
        stem_counts[fp_c.stem] = stem_counts.get(fp_c.stem, 0) + 1
    used_rids: set[str] = set()

    tasks: list[dict[str, Any]] = []
    n_heavy = 0
    for idx, fpath in enumerate(files, start=1):
        matched_src = src_for_entry.get(fpath, srcs[0])
        if stem_counts.get(fpath.stem, 0) > 1:
            if len(srcs) == 1 and not matched_src.is_file():
                try:
                    rel_no_ext = fpath.relative_to(matched_src).with_suffix("")
                    base_rid = "__".join(p for p in rel_no_ext.parts if p)
                except ValueError:
                    base_rid = f"{fpath.parent.name}__{fpath.stem}"
            elif not matched_src.is_file() and fpath != matched_src:
                try:
                    rel_no_ext = fpath.relative_to(matched_src).with_suffix("")
                    rel_parts = [p for p in rel_no_ext.parts if p]
                    base_rid = "__".join([matched_src.name, *rel_parts]) if matched_src.name else "__".join(rel_parts)
                except ValueError:
                    base_rid = f"{fpath.parent.name}__{fpath.stem}"
            else:
                base_rid = f"{fpath.parent.name}__{fpath.stem}"
        else:
            base_rid = fpath.stem
        rid = base_rid or f"rec_{idx:03d}"
        if rid in used_rids:
            suffix = 2
            while f"{rid}_{suffix}" in used_rids:
                suffix += 1
            rid = f"{rid}_{suffix}"
        used_rids.add(rid)
        fmt = detect_file_format(fpath)
        if fmt == "plexon":
            n_heavy += 1
        elif fpath.is_file():
            try:
                if fpath.stat().st_size >= 64 * 1024 * 1024:
                    n_heavy += 1
            except OSError:
                pass
        paired_lf = sglx_lfp_by_ap.get(fpath)
        tasks.append(
            {
                "idx": idx,
                "fpath_str": str(fpath),
                "rid": rid,
                "fmt": fmt,
                "sampling_rate_hz": sampling_rate_hz,
                "extract_events": events_csv is None,
                "paired_lf_str": str(paired_lf) if paired_lf is not None else None,
            }
        )

    if n_jobs is not None:
        eff_jobs = max(1, min(len(tasks), int(n_jobs))) if (int(n_jobs) > 1 and len(tasks) >= 2) else 1
    else:
        eff_jobs = min(len(tasks), max(1, min(16, os.cpu_count() or 1))) if (n_heavy >= 2 and len(tasks) >= 2) else 1

    # Keep only successful per-file inspections. A cancelled init can resume even
    # before a workbook exists. The finished workbook is never overwritten implicitly.
    checkpoints = proj / ".init-progress"
    checkpoints.mkdir(exist_ok=True)
    task_results = []
    pending = []
    paths = {}
    for task in tasks:
        source = Path(task["fpath_str"])
        if source.suffix.lower() == ".plx" and source.is_file():
            st = source.stat()
            key = json.dumps([1, task, st.st_size, st.st_mtime_ns, st.st_ctime_ns], sort_keys=True)
            target = checkpoints / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            paths[task["idx"]] = target
            if target.is_file():
                try:
                    entry = json.loads(target.read_text(encoding="utf-8"))
                    if entry["rec_row_entry"]["file_path"] == str(source) and entry["idx"] == task["idx"]:
                        task_results.append(entry)
                        print(f"Resumed PLX inventory for {source.name}", file=sys.stderr, flush=True)
                        continue
                except (ValueError, KeyError, TypeError, OSError):
                    pass
        pending.append(task)

    def finished(result: dict[str, Any]) -> None:
        task_results.append(result)
        entry = result["rec_row_entry"]
        error = entry["inspection_error"]
        msg = f"WARNING {error}" if error else "inspected"
        print(f"[{len(task_results)}/{len(tasks)}] {entry['file_path']}  {msg}", file=sys.stderr, flush=True)
        target = paths.get(result["idx"])
        if target and not error:
            with tempfile.NamedTemporaryFile("w", dir=checkpoints, encoding="utf-8", delete=False) as tmp:
                json.dump(result, tmp)
            Path(tmp.name).replace(target)

    if pending:
        print(f"Inspecting {len(pending)} file(s) with up to {eff_jobs} worker(s)", file=sys.stderr, flush=True)
    if eff_jobs > 1 and len(pending) > 1 and not multiprocessing.current_process().daemon:
        try:
            with ProcessPoolExecutor(max_workers=eff_jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
                futures = [ex.submit(_inspect_init_recording_task, t) for t in pending]
                for future in as_completed(futures):
                    finished(future.result())
        except (OSError, RuntimeError):
            done = {result["idx"] for result in task_results}
            for task in pending:
                if task["idx"] not in done:
                    finished(_inspect_init_recording_task(task))
    else:
        for task in pending:
            finished(_inspect_init_recording_task(task))

    task_results.sort(key=lambda r: int(r["idx"]))
    for res_t in task_results:
        rec_rows.append(res_t["rec_row_entry"])
        ev_rows.extend(res_t["ev_rows"])
        total_cache_gib += float(res_t["cache_gib"])

    unresolved = [row for row in rec_rows if row["inspection_error"]]
    if unresolved and len(unresolved) == len(rec_rows) and all(
        Path(row["file_path"]).suffix.lower() == ".plx" for row in unresolved
    ):
        raise ValueError("No readable PLX recordings. " + " | ".join(
            f"{row['file_path']}: {row['inspection_error']}" for row in unresolved
        ))

    # Hardware sheet intentionally leaves electrode_type & sorting_mode UNCONFIRMED so Gate 1 is mandatory!
    hw_df = pd.DataFrame(
        [
            {"key": "experimental_design", "value": "UNCONFIRMED_CHOOSE_independent_OR_paired"},
            {"key": "recording_is_animal", "value": "false"},
            {"key": "electrode_type", "value": "UNCONFIRMED_CHOOSE_single_microwire_tetrode_silicon_probe_other"},
            {"key": "sorting_mode", "value": "UNCONFIRMED_CHOOSE_per_channel_tetrode_grouped"},
            {"key": "sorter_name", "value": "mountainsort5"},
            {"key": "spike_reference", "value": "none"},
            {"key": "spike_reference_scope", "value": "sorting_group"},
            {"key": "spike_reference_local_radius_um", "value": ""},
            {"key": "lfp_rereference_mode", "value": ""},
            {"key": "enable_channel_mua", "value": ""},
            {"key": "tetrode_groups", "value": ""},
            {"key": "sorting_groups", "value": ""},
            {"key": "reference_groups", "value": ""},
            {"key": "sorting_reference_map", "value": ""},
            {"key": "allow_rereference_nonnative_input", "value": "false"},
            {"key": "allow_cross_region_reference", "value": "false"},
        ]
    )

    ev_sheet_df = (
        _load_optional_sheet_table(events_csv, ["recording_id", "event_id", "event_name", "event_time_s"])
        if events_csv is not None
        else pd.DataFrame(ev_rows, columns=["recording_id", "event_id", "event_name", "event_time_s"])
    )
    ep_sheet_df = (
        _load_optional_sheet_table(epochs_csv, ["recording_id", "epoch_id", "phase", "start_time", "stop_time"])
        if epochs_csv is not None
        else pd.DataFrame(ep_rows, columns=["recording_id", "epoch_id", "phase", "start_time", "stop_time"])
    )
    reg_sheet_df = _load_optional_sheet_table(regions_csv, ["recording_id", "stream_id", "channel_id", "region"])
    if geometry_csv is not None:
        geom_sheet_df = _load_optional_sheet_table(geometry_csv, ["channel_id", "x_um", "y_um"])
    else:
        geom_parts: list[pd.DataFrame] = []
        geom_scan_files = [*files, *sglx_lfp_by_ap.values()]
        for fp_g in geom_scan_files:
            if fp_g.is_file() and fp_g.with_suffix(".meta").is_file():
                cand_geom = _extract_spikeglx_geometry_from_meta(fp_g.with_suffix(".meta"), keep_shank_id=True)
                if not cand_geom.empty:
                    geom_parts.append(cand_geom)
        if geom_parts:
            geom_cat = pd.concat(geom_parts, ignore_index=True)
            geom_cat = geom_cat.drop_duplicates(subset=["channel_id"], keep="first").reset_index(drop=True)
            if "shank_id" in geom_cat.columns and geom_cat["shank_id"].dropna().nunique() <= 1:
                geom_cat = geom_cat[["channel_id", "x_um", "y_um"]]
            geom_sheet_df = geom_cat
        else:
            geom_sheet_df = pd.DataFrame(columns=["channel_id", "x_um", "y_um"])

    sheets = {
        "Recordings": pd.DataFrame(rec_rows),
        "Hardware": hw_df,
        "Events": ev_sheet_df,
        "Epochs": ep_sheet_df,
        "Regions": reg_sheet_df,
        "Geometry": geom_sheet_df,
    }
    write_excel_workbook(sheet_path, sheets)

    # Store project-relative locations so copying/moving the project folder keeps every
    # command scoped to the copy (never silently reading/writing the original project).
    project_meta = {
        "project_version": 2,
        "default_recipe": template,
        "sheet_path": "experiment_sheet.xlsx",
        "derivatives_dir": "derivatives",
        "config_path": "default.yaml",
        "n_recordings_discovered": len(rec_rows),
        "n_unresolved": len(unresolved),
        "total_estimated_cache_gib": round(total_cache_gib, 3),
    }
    proj_yaml.write_text(yaml.safe_dump(project_meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {
        "project_dir": str(proj),
        "raw_dir": str(srcs[0]) if len(srcs) == 1 else [str(s) for s in srcs],
        "raw_dirs": [str(s) for s in srcs],
        **project_meta,
        "sheet_path": str(sheet_path),
        "derivatives_dir": str((proj / "derivatives").resolve()),
    }


def _parse_local_radius_annulus_um(raw: Any) -> list[float]:
    """Parse Hardware `spike_reference_local_radius_um` into a validated `[inner_um, outer_um]` pair."""
    vals: list[float] = []
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        txt = str(raw or "").strip()
        if txt.startswith("[") and txt.endswith("]"):
            try:
                parsed = json.loads(txt)
                items = list(parsed) if isinstance(parsed, (list, tuple)) else [txt]
            except Exception:
                items = [p.strip() for p in re.split(r"[,;:\s]+", txt.strip("[]()")) if p.strip()]
        else:
            # Accept "30, 100", "30:100", "30-100", "30;100"
            items = [p.strip() for p in re.split(r"[,;:]+|(?<=\d)\s*-\s*(?=\d)", txt.strip("()")) if p.strip()]
    for it in items:
        try:
            v = float(it)
        except Exception as exc:
            raise ValueError(
                f"Hardware 'spike_reference_local_radius_um' must be an annulus pair 'inner_um, outer_um' "
                f"(e.g. '30, 100'); could not parse {raw!r}."
            ) from exc
        if not np.isfinite(v):
            raise ValueError(f"Hardware 'spike_reference_local_radius_um' contains non-finite value in {raw!r}.")
        vals.append(v)
    if len(vals) != 2 or vals[0] < 0.0 or not (vals[0] < vals[1]):
        raise ValueError(
            f"Hardware 'spike_reference_local_radius_um' must be a 2-number annulus 'inner_um, outer_um' "
            f"with 0 <= inner < outer (e.g. '30, 100'); got {raw!r}."
        )
    return vals


def compile_experiment_sheet(sheet_path: str | Path, metadata_dir: str | Path) -> dict[str, Any]:
    """Parse & validate `experiment_sheet.xlsx`, emitting canonical CSVs + `hardware_topology.json`."""
    sp = Path(sheet_path).expanduser().resolve()
    mdir = Path(metadata_dir).expanduser().resolve()
    mdir.mkdir(parents=True, exist_ok=True)
    sheets = read_excel_workbook(sp)

    rec_df = sheets.get("Recordings", pd.DataFrame()).copy()
    hw_raw = sheets.get("Hardware", pd.DataFrame()).copy()
    ev_df = sheets.get("Events", pd.DataFrame()).copy()
    ep_df = sheets.get("Epochs", pd.DataFrame()).copy()
    reg_df = sheets.get("Regions", pd.DataFrame()).copy()
    geom_df = sheets.get("Geometry", pd.DataFrame()).copy()

    hw_map = (
        dict(zip(hw_raw["key"].astype(str).str.strip(), hw_raw["value"].fillna("").astype(str).str.strip()))
        if not hw_raw.empty and {"key", "value"} <= set(hw_raw.columns)
        else {}
    )
    design = hw_map.get("experimental_design", "").lower()
    rec_is_animal = hw_map.get("recording_is_animal", "false").lower() in {"true", "1", "yes"}
    hardware_cfg: dict[str, Any] = {
        "experimental_design": design,
        "recording_is_animal": rec_is_animal,
        "electrode_type": hw_map.get("electrode_type", "").lower(),
        "sorting_mode": hw_map.get("sorting_mode", "").lower(),
        "sorter_name": hw_map.get("sorter_name", "mountainsort5").lower(),
        "spike_reference": hw_map.get("spike_reference", "none").lower(),
        "spike_reference_scope": hw_map.get("spike_reference_scope", "sorting_group").lower(),
        "tetrode_groups": _parse_group_spec_string(hw_map.get("tetrode_groups")),
        "sorting_groups": _parse_group_spec_string(hw_map.get("sorting_groups")),
        "reference_groups": _parse_group_spec_string(hw_map.get("reference_groups")),
        "sorting_reference_map": {
            k: v[0] for k, v in _parse_group_spec_string(hw_map.get("sorting_reference_map")).items() if v
        },
        "allow_rereference_nonnative_input": hw_map.get("allow_rereference_nonnative_input", "false").lower() in {"true", "1", "yes"},
        "allow_cross_region_reference": hw_map.get("allow_cross_region_reference", "false").lower() in {"true", "1", "yes"},
        "allow_irregular_tetrode_groups": hw_map.get("allow_irregular_tetrode_groups", "false").lower() in {"true", "1", "yes"},
        "allow_overlapping_reference_groups": hw_map.get("allow_overlapping_reference_groups", "false").lower() in {"true", "1", "yes"},
    }
    if hw_map.get("spike_reference_local_radius_um"):
        hardware_cfg["spike_reference_local_radius_um"] = _parse_local_radius_annulus_um(
            hw_map["spike_reference_local_radius_um"]
        )
    if hw_map.get("spike_reference_insufficient_neighbor_policy"):
        hardware_cfg["spike_reference_insufficient_neighbor_policy"] = hw_map["spike_reference_insufficient_neighbor_policy"].lower()
    if hw_map.get("lfp_rereference_mode"):
        hardware_cfg["lfp_rereference_mode"] = hw_map["lfp_rereference_mode"].lower()
    if hw_map.get("enable_channel_mua"):
        hardware_cfg["enable_channel_mua"] = hw_map["enable_channel_mua"].lower() in {"true", "1", "yes"}

    has_geom = not geom_df.empty and {"channel_id", "x_um", "y_um"} <= set(geom_df.columns)
    hw_errors = validate_hardware_sorting_contract(
        electrode_type=hardware_cfg["electrode_type"],
        sorting_mode=hardware_cfg["sorting_mode"],
        sorter_name=hardware_cfg["sorter_name"],
        tetrode_groups=hardware_cfg["tetrode_groups"],
        sorting_groups=hardware_cfg["sorting_groups"],
        spike_reference=hardware_cfg["spike_reference"],
        spike_reference_scope=hardware_cfg["spike_reference_scope"],
        spike_reference_local_radius_um=hardware_cfg.get("spike_reference_local_radius_um"),
        reference_groups=hardware_cfg["reference_groups"],
        sorting_reference_map=hardware_cfg["sorting_reference_map"],
        has_real_geometry=has_geom,
        allow_irregular_tetrode_groups=hardware_cfg["allow_irregular_tetrode_groups"],
        allow_overlapping_reference_groups=hardware_cfg["allow_overlapping_reference_groups"],
    )
    if hw_errors:
        raise ValueError("Hardware contract errors in experiment_sheet.xlsx: " + "; ".join(e["message"] for e in hw_errors))

    # Resolve relative raw-file paths first so headerless .bin/.dat/.npy duration_s can be computed before Epochs END!
    for pcol in ("file_path", "wbc_file_path", "lfp_file_path"):
        if pcol in rec_df.columns:
            resolved_paths: list[str] = []
            for v in rec_df[pcol].tolist():
                if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) or not str(v).strip():
                    resolved_paths.append("")
                else:
                    cand_p = Path(str(v).strip()).expanduser()
                    if not cand_p.is_absolute():
                        cand_p = (sp.parent / cand_p).resolve()
                    else:
                        cand_p = cand_p.resolve()
                    resolved_paths.append(str(cand_p))
            rec_df[pcol] = resolved_paths

    # Resolve flexible time strings in Events and Epochs (auto-computing exact duration_s for
    # headerless .bin/.dat/.npy so rounded 4-decimal workbook entries never overshoot END by 25-50 us!)
    dur_by_rec: dict[str, float] = {}
    if not rec_df.empty and "recording_id" in rec_df.columns:
        for idx_r, row_s in rec_df.iterrows():
            rid_s = _cell_str(row_s.get("recording_id"))
            d = _first_pos_float(row_s, "duration_s")
            fp_raw = _cell_str(row_s.get("wbc_file_path")) or _cell_str(row_s.get("file_path"))
            fs_v = _first_pos_float(row_s, "wbc_sampling_rate_hz", "sampling_rate_hz")
            inferred_dur: float | None = None
            if fp_raw and np.isfinite(fs_v) and fs_v > 0.0:
                fp_obj = Path(fp_raw)
                if fp_obj.is_file():
                    suf = fp_obj.suffix.lower()
                    if suf == ".npy":
                        try:
                            arr_mm = np.load(fp_obj, mmap_mode="r")
                            inferred_dur = float(arr_mm.shape[0]) / fs_v
                        except Exception:
                            inferred_dur = None
                    elif suf in {".bin", ".dat", ".raw"}:
                        nch_v = _first_pos_float(row_s, "wbc_num_channels", "wbc_n_channels", "num_channels", "n_channels")
                        dt_s = _cell_str(row_s.get("wbc_dtype")) or _cell_str(row_s.get("dtype"))
                        if np.isfinite(nch_v) and int(nch_v) > 0 and dt_s:
                            try:
                                itemsize = int(np.dtype(dt_s).itemsize)
                                frame_b = int(nch_v) * itemsize
                                fsize = int(fp_obj.stat().st_size)
                                if frame_b > 0 and fsize > 0 and (fsize % frame_b) == 0:
                                    inferred_dur = float(fsize // frame_b) / fs_v
                            except Exception:
                                inferred_dur = None
            if np.isfinite(d) and d > 0.0:
                if inferred_dur is not None and np.isfinite(inferred_dur) and inferred_dur > 0.0 and abs(d - inferred_dur) <= 1e-3:
                    dur_by_rec[rid_s] = inferred_dur
                else:
                    dur_by_rec[rid_s] = d
            elif inferred_dur is not None and np.isfinite(inferred_dur) and inferred_dur > 0.0:
                dur_by_rec[rid_s] = inferred_dur
                if "duration_s" in rec_df.columns:
                    if rec_df["duration_s"].dtype != object and not pd.api.types.is_float_dtype(rec_df["duration_s"]):
                        rec_df["duration_s"] = rec_df["duration_s"].astype(object)
                    rec_df.at[idx_r, "duration_s"] = round(inferred_dur, 6)

    # All downstream clocks, including spike times and artifact masks, use WB frame zero.
    # Legacy PLX event sheets contain hardware timestamps. Epochs historically use WB time.
    for key in ("event_timebase", "epoch_timebase"):
        if key in rec_df:
            rec_df[key] = rec_df[key].astype(object)
    if "wb_first_tick_s" in rec_df:
        rec_df["wb_first_tick_s"] = pd.to_numeric(rec_df["wb_first_tick_s"], errors="coerce").astype(float)
    origins: dict[str, float] = {}
    epoch_origins: dict[str, float] = {}
    for idx, row in rec_df.iterrows():
        rid = _cell_str(row.get("recording_id"))
        raw = Path(_cell_str(row.get("wbc_file_path")) or _cell_str(row.get("file_path")))
        plx = raw.suffix.lower() == ".plx"
        event_basis = _cell_str(row.get("event_timebase")).lower() or ("plx" if plx else "recording")
        epoch_basis = _cell_str(row.get("epoch_timebase")).lower() or "recording"
        allowed = {"recording", "plx"} if plx else {"recording"}
        if event_basis not in allowed or epoch_basis not in allowed:
            raise ValueError(f"{rid}: invalid event_timebase or epoch_timebase (allowed {sorted(allowed)})")
        if plx and _cell_str(row.get("inspection_error")):
            raise ValueError(f"{rid}: unresolved PLX inspection. Repair the source and repeat init before precheck.")
        if plx and raw.is_file():
            sid = _cell_str(row.get("wbc_stream_id")) or _cell_str(row.get("stream_id"))
            origin = scan_plx(raw, origin_stream=sid or None, extract_events=False)["origin_s"]
            rec_df.at[idx, "wb_first_tick_s"] = origin
            rec_df.at[idx, "event_timebase"] = "recording"
            rec_df.at[idx, "epoch_timebase"] = "recording"
            origins[rid] = origin if event_basis == "plx" else 0.0
            epoch_origins[rid] = origin if epoch_basis == "plx" else 0.0

    if not ev_df.empty and "event_time_s" in ev_df.columns:
        ev_df["event_time_s"] = [
            parse_flexible_time_spec(v, allow_end=False) for v in ev_df["event_time_s"].tolist()
        ]

        if origins:
            shifts = ev_df["recording_id"].map(lambda rid: origins.get(_cell_str(rid), 0.0))
            ev_df["event_time_s"] -= shifts

    ep_compiled = pd.DataFrame()
    if not ep_df.empty:
        s_col = "start_time" if "start_time" in ep_df.columns else "start_s"
        e_col = "stop_time" if "stop_time" in ep_df.columns else "stop_s"
        ep_rows = []
        for row in ep_df.itertuples(index=False):
            rid = _cell_str(getattr(row, "recording_id", ""))
            dur = dur_by_rec.get(rid)
            offset = epoch_origins.get(rid, 0.0)
            end = dur + offset if dur is not None else None
            ep_rows.append(
                {
                    "recording_id": rid,
                    "epoch_id": _cell_str(getattr(row, "epoch_id", "")) or f"ep_{len(ep_rows) + 1:03d}",
                    "phase": _cell_str(getattr(row, "phase", "")),
                    "start_s": parse_flexible_time_spec(getattr(row, s_col), duration_s=end, allow_end=False) - offset,
                    "stop_s": parse_flexible_time_spec(getattr(row, e_col), duration_s=end, allow_end=True) - offset,
                }
            )
        ep_compiled = pd.DataFrame(ep_rows)

    # Normalize stream ID / name columns so Excel numeric cells (0, 1) mixed with blanks
    # are written as clean strings ("0", "1", ""), never float-coerced ("0.0", "1.0").
    for col in ("wbc_stream_id", "lfp_stream_id", "stream_id", "wbc_stream_name", "lfp_stream_name", "stream_name"):
        if col in rec_df.columns:
            norm_vals = []
            for v in rec_df[col].tolist():
                if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
                    norm_vals.append("")
                elif isinstance(v, (int, np.integer)):
                    norm_vals.append(str(int(v)))
                elif isinstance(v, (float, np.floating)) and float(v).is_integer():
                    norm_vals.append(str(int(v)))
                else:
                    s = str(v).strip()
                    if col.endswith("_stream_id") and s.endswith(".0") and s[:-2].lstrip("-").isdigit():
                        s = s[:-2]
                    norm_vals.append(s)
            rec_df[col] = norm_vals

    rec_val, ev_val, issues_df, report = validate_analysis_contracts(
        rec_df,
        ev_df if not ev_df.empty else None,
        experimental_design=design,
        recording_is_animal=rec_is_animal,
        epochs=ep_compiled if not ep_compiled.empty else None,
        regions=reg_df if not reg_df.empty else None,
        geometry=geom_df if not geom_df.empty else None,
        require_source_files=True,
        base_dir=sp.parent,
    )
    if not report["valid"]:
        raise ValueError("Metadata contract errors in experiment_sheet.xlsx: " + "; ".join(issues_df["message"].tolist()))

    if "group_index" in rec_val:
        from ..downstream.inference import _cohort_order
        _cohort_order(rec_val)
    rec_val.to_csv(mdir / "recordings.csv", index=False)
    # Remove stale optional metadata CSVs whenever their corresponding Excel sheet is cleared!
    for df_opt, fname in (
        (ev_val, "events.csv"),
        (ep_compiled, "epochs.csv"),
        (reg_df, "regions.csv"),
        (geom_df if has_geom else pd.DataFrame(), "geometry.csv"),
    ):
        target_p = mdir / fname
        if not df_opt.empty:
            df_opt.to_csv(target_p, index=False)
        elif target_p.exists():
            target_p.unlink()
    (mdir / "hardware_topology.json").write_text(json.dumps(hardware_cfg, indent=2) + "\n", encoding="utf-8")

    return {
        "n_recordings": len(rec_val),
        "n_animals": report["n_animals"],
        "n_events": len(ev_val),
        "n_epochs": len(ep_compiled),
        "hardware": hardware_cfg,
    }
